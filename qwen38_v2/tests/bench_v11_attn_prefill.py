# SPDX-License-Identifier: Apache-2.0
"""Standalone idle-card 310P3 prefill probe; no model, graph or hooks.

bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attention_prefill.cpp /tmp/v11fa.so
python3 -Bu qwen38_v2/tests/bench_v11_attn_prefill.py --device 0 --library /tmp/v11fa.so
python3 -Bu qwen38_v2/tests/bench_v11_attn_prefill.py --device 0 --candidate pfa --chunk 4096 8192

Compare with stock v3 on chunk 1 and SplitFuse v2 on subsequent chunks.
PFA is ONLY an optimistic bound with preassembled K/V and mask: it still pays
for BNSD Q/output conversion. The installed torch_npu binding has no
inner_precise parameter. Support, arithmetic and quality are NOT assumed.
"""
from __future__ import annotations

import argparse
import ctypes
import statistics

import torch

H, D, PAGE, TILE, MAX_LEN = 6, 256, 64, 256, 204800
CHUNKS = [(4096, n * 4096) for n in range(1, 5)] + [(3584, 19968)]


def valid_chunk(rows, length):
    return 0 < rows <= 4096 and rows <= length <= MAX_LEN


def causal_mask(rows, length):
    # PFA sparse_mode=0: true means masked. Q is aligned to the RIGHT of KV.
    return torch.arange(length) > (length - rows + torch.arange(rows)[:, None])


def inputs(rows, length, probe):
    q = torch.randn(rows, H, D).half()
    k, v = [torch.randn(length, D).half() for _ in range(2)]
    if probe:
        # Mark up to the last min(rows, TILE) columns so every diagonal/tail boundary is probed.
        mark = min(rows, TILE)
        q[:, :, 0] = 16
        k[:, 0] = 0
        k[-mark:, 0] = 14
        v.zero_()
        v[-mark:, :mark] = torch.eye(mark)
    return q, k, v


def reference(q, k, v):
    """All rows and heads against dense CPU FP32; bound the score workspace."""
    length, prefix = len(k), len(k) - len(q)
    keys, vals = k.float().T, v.float()
    out = torch.empty_like(q, dtype=torch.float32)
    for start in range(0, len(q), 32):
        x = q[start:start+32].float()
        logits = (x.flatten(0, 1) @ keys).view(len(x), H, length) / 16
        blocked = torch.arange(length) > (prefix + start + torch.arange(len(x))[:, None])
        logits.masked_fill_(blocked[:, None], -torch.inf)
        out[start:start+32] = logits.softmax(-1) @ vals
    return out


def check(actual, ref, probe, *, max_err=0.003, max_rel=0.003):
    if probe:
        rows = len(actual)
        mark = min(rows, TILE)
        # Future columns within the last `mark` columns of KV must have exact 0.
        # Since V[-mark:, :mark] = I, lane `c` corresponds to global key `length - mark + c`.
        # Query row `q_idx` has global position `length - rows + q_idx`, so lane `c`
        # is future iff `length - mark + c > length - rows + q_idx` <-> `c + rows - mark > q_idx`.
        future = (torch.arange(mark) + rows - mark) > torch.arange(rows)[:, None]
        if actual[:, :, :mark].masked_select(future[:, None]).count_nonzero():
            raise AssertionError('future KV leak')
    diff = actual.float() - ref
    err = diff.abs().max().item()
    rel = (diff.norm() / ref.norm().clamp_min(1e-12)).item()
    if not (err <= max_err and rel <= max_rel):
        raise AssertionError(f'FP32 max_abs={err:.6g}, relative_L2={rel:.6g}')
    return err, rel


def online_oracle(q, k, v):
    """CPU emulation of causal tile visits and Cube rounding, not device timing."""
    rows, length = len(q), len(k)
    if not valid_chunk(rows, length) or k.shape != v.shape:
        raise ValueError('requires 0 < rows <= 4096 and rows <= length <= MAX_LEN')
    out = torch.empty_like(q)
    # Pad K/V to whole 256-token tiles with huge finite sentinels to verify masking
    # never lets pos_k >= length leak into outputs.
    pad_len = ((length + TILE - 1) // TILE) * TILE
    if pad_len > length:
        k_pad = torch.cat([k, torch.full((pad_len - length, D), 14.0, dtype=k.dtype)], dim=0)
        v_pad = torch.cat([v, torch.full((pad_len - length, D), 64.0, dtype=v.dtype)], dim=0)
    else:
        k_pad, v_pad = k, v
    for start in range(0, rows, PAGE):
        valid = min(PAGE, rows - start)
        pos = length - rows + start
        last_pos = pos + valid - 1
        x = q[start:start+valid].float().flatten(0, 1)
        m = torch.full((len(x), 1), -torch.inf)
        l = torch.zeros_like(m)
        acc = torch.zeros_like(x)
        tiles = last_pos // TILE + 1
        for t in range(tiles):
            j = t * TILE
            score = x @ k_pad[j:j+TILE].float().T / 16
            if j + TILE - 1 > pos:
                cols = j + torch.arange(TILE)
                mask = (cols >= length) | (cols > pos + torch.arange(valid)[:, None])
                score.masked_fill_(mask.repeat_interleave(H, 0), -torch.inf)
            new_m = torch.maximum(m, score.amax(-1, keepdim=True))
            alpha = (m - new_m).exp()
            prob = (score - new_m).exp() * 32768
            l = l * alpha + prob.sum(-1, keepdim=True)
            acc = acc * alpha + prob.half().float() @ v_pad[j:j+TILE].float()
            m = new_m
        out[start:start+valid] = (acc/l).view(valid, H, D)
    return out


def load(library):
    fn = ctypes.CDLL(library).launch_full_attn_v11_prefill
    fn.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_uint32]*3
    fn.restype = ctypes.c_int
    return fn


class Case:
    def __init__(self, npu, device, rows, length, launch, control=None):
        self.control = control
        self.npu, self.device, self.launch = npu, device, launch
        self.rows, self.length = rows, length
        self.q_len = torch.tensor([rows], dtype=torch.int32, pin_memory=True)
        self.ctx = torch.tensor([length], dtype=torch.int32, device=device)
        self.capacity = 4096  # as in rank-0 P
        shape = (self.capacity, D//16, PAGE, 16)
        self.cache = [npu.empty_with_format(shape, dtype=torch.float16, device=device, acl_format=29)
                      for _ in range(2)]
        if any(npu.get_npu_format(x) != 29 for x in self.cache):
            raise RuntimeError('requires physical NZ64 pages')
        self.stock = torch.empty(rows, H, D, device=device, dtype=torch.float16)
        self.out = torch.empty_like(self.stock)
        upper = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
        if rows == length:
            mask = torch.zeros_like(upper, dtype=torch.float16).masked_fill_(upper, -torch.inf)
            packed = mask.view(1, 2048, 128, 16).transpose(1, 2).contiguous()
            self.mask = npu.npu_format_cast(packed.to(device), 29)
        else:
            self.mask = (upper.half() * -10000).to(device)
        if not launch:
            self.pfa_mask = causal_mask(rows, length)[None, None].to(device)

    def stage(self, q, k, v):
        device = self.device
        self.q = q.to(device)
        self.k, self.v = (x[:, None].to(device) for x in (k, v))
        table = torch.randperm(self.capacity, dtype=torch.int32)[:MAX_LEN//PAGE]
        self.table = table.view(1, -1).to(device)
        num_pages = (self.length + PAGE - 1) // PAGE
        all_slots = (table[:num_pages, None]*PAGE + torch.arange(PAGE, dtype=torch.int32)).flatten()
        # Poison tail slots beyond self.length with huge finite sentinels to verify zero OOB leak.
        tail_count = num_pages * PAGE - self.length
        if tail_count > 0:
            poison_k = torch.full((tail_count, 1, D), 14.0, dtype=torch.float16, device=device)
            poison_v = torch.full((tail_count, 1, D), 64.0, dtype=torch.float16, device=device)
            self.npu._npu_reshape_and_cache(key=poison_k, value=poison_v, key_cache=self.cache[0],
                                            value_cache=self.cache[1],
                                            slot_indices=all_slots[self.length:].to(device))
        slots = all_slots[:self.length]
        for offset in range(0, self.length, 4096):
            sl = slice(offset, min(offset+4096, self.length))
            self.npu._npu_reshape_and_cache(key=self.k[sl], value=self.v[sl], key_cache=self.cache[0],
                                            value_cache=self.cache[1], slot_indices=slots[sl].to(device))
        tensors = (self.q, *self.cache, self.table, self.out)
        if any(not t.is_contiguous() or t.data_ptr() % 32 for t in tensors):
            raise RuntimeError('unexpected alignment or strides')
        if any(self.npu.get_npu_format(t) not in (0, 2) for t in (self.q, self.table, self.out)):
            raise RuntimeError('Q, table and output must be ND')
        self.ptrs = [t.data_ptr() for t in tensors]
        torch.npu.synchronize()

    def baseline(self):
        if self.control:
            rc = self.control(int(torch.npu.current_stream().npu_stream), *self.ptrs[:-1],
                              self.stock.data_ptr(), self.capacity, self.rows, self.length)
            if rc:
                raise RuntimeError(f'control launch failed: {rc}')
            return self.stock
        args = dict(query=self.q, mask=self.mask, scale_value=0.0625, num_heads=H,
                    num_kv_heads=1, out=self.stock)
        if self.rows == self.length:
            self.npu._npu_flash_attention_v3(**args, key=self.k, value=self.v, seq_len=self.q_len, mask_type=3)
        else:
            self.npu._npu_paged_attention_splitfuse_v2(**args, key_cache=self.cache[0], value_cache=self.cache[1],
                                                       seq_len=self.q_len, block_table=self.table,
                                                       context_lens=self.ctx, mask_type=5)
        return self.stock

    def candidate(self):
        if self.launch:
            rc = self.launch(int(torch.npu.current_stream().npu_stream), *self.ptrs,
                             self.capacity, self.rows, self.length)
            if rc:
                raise RuntimeError(f'launch_full_attn_v11_prefill failed: {rc}')
            return self.out
        # Never reinterpret BSND as BNSD. K,V have one head and are already contiguous.
        out = self.npu.npu_prompt_flash_attention(
            self.q.transpose(0, 1).contiguous()[None], self.k.view(1, 1, -1, D), self.v.view(1, 1, -1, D),
            atten_mask=self.pfa_mask, actual_seq_lengths=[self.rows], actual_seq_lengths_kv=[self.length],
            num_heads=H, scale_value=0.0625, pre_tokens=MAX_LEN, next_tokens=self.length-self.rows,
            input_layout='BNSD', num_key_value_heads=1, sparse_mode=0)
        return out[0].transpose(0, 1).contiguous()

    def validate(self):
        for probe in (True, False):
            data = inputs(self.rows, self.length, probe)
            self.stage(*data)
            self.stock.fill_(float('nan'))
            baseline = self.baseline().cpu()
            self.out.fill_(float('nan'))
            actual = self.candidate().cpu()
            self.out.fill_(float('nan'))
            if not torch.equal(actual.view(torch.int16), self.candidate().cpu().view(torch.int16)):
                raise AssertionError('nonrepeatable candidate')
            ref = reference(*data)
            err, rel = check(actual, ref, probe)
            bits = (actual.view(torch.int16) != baseline.view(torch.int16)).sum().item()
            if self.control and bits:
                raise AssertionError(f'{bits} different FP16 bit patterns vs prior custom DSO')
            print(f'probe={int(probe)} max_err_fp32={err:.6g} rel_l2={rel:.6g} different_fp16={bits} '
                  f'max_diff_stock={(actual.float()-baseline.float()).abs().max().item():.6g} '
                  f'stock_max_err={(baseline.float()-ref).abs().max().item():.6g}', flush=True)

    def measure(self, rounds, iters):
        ops = (self.baseline, self.candidate)
        for op in ops:
            for _ in range(3):
                op()
        torch.npu.synchronize()
        a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        samples = [[], []]
        for i in [0, 1, 1, 0] * rounds:
            a.record()
            for _ in range(iters):
                ops[i]()
            b.record()
            torch.npu.synchronize()
            samples[i].append(a.elapsed_time(b)/iters)
        times = [statistics.median(x) for x in samples]
        pairs = self.rows * (self.length - (self.rows - 1)/2)
        print(f'stock_ms={times[0]:.4f} candidate_ms={times[1]:.4f} '
              f'effective_TF={pairs*4*H*D/times[1]/1e9:.3f} samples_ms={samples}', flush=True)
        return times[0] - times[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=('custom', 'pfa'), default='custom')
    parser.add_argument('--library')
    parser.add_argument('--control', help='replace stock with previous custom DSO and require bitwise equality')
    parser.add_argument('--device', required=True, type=int)
    parser.add_argument('--chunk', nargs=2, type=int, action='append', metavar=('Q', 'KV'))
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--iters', type=int, default=5)
    args = parser.parse_args()
    chunks = args.chunk or CHUNKS
    if (min(args.rounds, args.iters) <= 0 or args.device < 0 or not all(valid_chunk(*c) for c in chunks)
            or bool(args.library) != (args.candidate == 'custom')):
        parser.error('positive rounds/iters; 0<Q<=4096; Q<=KV<=204800; custom needs --library')
    import torch_npu
    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(2711)
    launch = load(args.library) if args.library else None
    control = load(args.control) if args.control else None
    if control:
        if not launch:
            parser.error('--control requires the custom candidate')
        print(f'stock fields refer to control DSO {args.control}; bitwise required')
    if not launch:
        print('PFA optimistic bound: excludes gathering K/V and constructing explicit bool mask')
    delta = 0
    with torch.inference_mode():
        for rows, length in chunks:
            print(f'candidate={args.candidate} Q={rows} KV={length}', flush=True)
            case = Case(torch_npu, device, rows, length, launch, control)
            case.validate()
            delta += case.measure(args.rounds, args.iters)
            del case
    print(f'16_layer_micro_delta_ms={16*delta:.3f} (selected chunks only; not TTFT)')


if __name__ == '__main__':
    main()
