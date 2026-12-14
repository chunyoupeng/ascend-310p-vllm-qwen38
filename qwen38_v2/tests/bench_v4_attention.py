# SPDX-License-Identifier: Apache-2.0
"""310P3 native ATB single-layer B1 verify probe (idle card only, no model).

python3 bench_v4_attention.py --device 0 --lengths 1024 20000 50000 100003

A: 310P MRv2 SplitFuse v2, host qLens=8, device context, compressed mask.
B: PA as eight logical requests with identical pages and increasing lengths,
   or SplitFuse v1 folding F adjacent query heads into the token dimension.
   The latter needs an explicit causal mask, *not* the usual triangular one.
Times cover graph replay of the attention op only, not cache writes, candidate
metadata/mask construction, projections, or a full decoding step. A non-bitwise
result is reported separately even when within the numerical tolerance.
"""
from __future__ import annotations

import argparse
import statistics

import torch

Q, H, D = 8, 6, 256
BLOCK, MAX_LEN = 64, 204800  # 310P MRv2 limits block * head_size <= 128 * 128.


def ends(length, fold=1):
    return torch.arange(length - Q + 1, length + 1, dtype=torch.int32).repeat_interleave(fold)


def reference(query, key, value):
    logits = query.flatten(0, 1).float() @ key[:, 0].float().T / (D ** 0.5)
    logits.masked_fill_(torch.arange(len(key)) >= ends(len(key), H)[:, None], -torch.inf)
    return (logits.softmax(-1) @ value[:, 0].float()).view_as(query)


def inputs(length, probe):
    q = torch.randn(Q, H, D).half()
    k, v = (torch.randn(length, 1, D).half() for _ in range(2))
    if probe:
        # Amplify the final eight logits even for a long prefix. The first
        # eight output lanes identify each of those keys and expose leaks.
        q[:, :, 0] = 16
        k[:, :, 0] = 0
        k[-Q:, :, 0] = 12
        v[:, :, :Q] = 0
        v[-Q:, 0, :Q] = torch.eye(Q)
    return q, k, v


def check(name, actual, ref, probe):
    if probe:
        leak = actual[:, :, :Q].permute(1, 0, 2).triu(1)
        if torch.count_nonzero(leak):
            raise AssertionError(f'{name} future KV leak {leak.abs().max().item():.6g}')
    # The synthetic spike produces logits ~12. Even the original PA v2 has
    # FP16 rounding differences around 6e-3 here. This sanity test against
    # FP32 does not substitute for the separate bit-difference count vs v2.
    error = (actual.float() - ref).abs().max().item()
    if not torch.allclose(actual.float(), ref, rtol=0.02, atol=0.01 if probe else 0.003):
        raise AssertionError(f'{name}: max FP32 error={error:.6g}')
    return error


def explicit_mask(length, fold, width):
    # 310P AttentionMaskBuilder310: nd_to_nz_spec before format cast.
    rows = Q * fold
    padded = (rows + 15) // 16 * 16
    mask = torch.zeros(padded, width, dtype=torch.float16)
    mask[:rows].masked_fill_(torch.arange(width) >= ends(length, fold)[:, None], -torch.inf)
    return mask.view(1, padded, width // 16, 16).transpose(1, 2).contiguous()


class Case:
    def __init__(self, npu, device, width, names):
        self.npu, self.device, self.width = npu, device, width
        shape = (width // BLOCK, D // 16, BLOCK, 16)
        self.cache = [npu.empty_with_format(shape, dtype=torch.float16, device=device, acl_format=29)
                      for _ in range(2)]
        if any(npu.get_npu_format(t) != 29 for t in self.cache):
            raise RuntimeError('FRACTAL_NZ required')
        self.q = torch.empty(Q, H, D, dtype=torch.float16, device=device)
        self.out = {name: torch.empty_like(self.q) for name in names}
        self.tables = torch.zeros(Q, MAX_LEN // BLOCK, device=device, dtype=torch.int32)
        self.lens = torch.zeros(Q, device=device, dtype=torch.int32)
        self.length = torch.zeros(1, device=device, dtype=torch.int32)
        self.qlens = {f: torch.tensor([Q*f], dtype=torch.int32, pin_memory=True) for f in (1, 2, 3, 6)}
        self.mask = (torch.ones(2048, 2048, dtype=torch.float16).triu(1) * -10000).to(device)
        self.full = {}

    def load(self, length, probe):
        q, k, v = inputs(length, probe)
        ref = reference(q, k, v)
        self.stage(q, k, v)
        return ref

    def stage(self, q, k, v):
        length = len(k)
        self.q.copy_(q)
        pages = torch.randperm(self.width // BLOCK, dtype=torch.int32)
        table = torch.zeros(Q, MAX_LEN // BLOCK, dtype=torch.int32)
        table[:, :len(pages)] = pages
        self.tables.copy_(table)
        self.lens.copy_(ends(length))
        self.length.copy_(ends(length)[-1:])
        slots = (pages[:, None] * BLOCK + torch.arange(BLOCK, dtype=torch.int32)).flatten()[:length]
        # Populate the same physical NZ cache as vllm_ascend.device.DeviceOperator310.
        for start in range(0, length, 4096):
            chunk = slice(start, start + 4096)
            self.npu._npu_reshape_and_cache(key=k[chunk].to(self.device), value=v[chunk].to(self.device),
                                           key_cache=self.cache[0], value_cache=self.cache[1],
                                           slot_indices=slots[chunk].to(self.device))
        for name in self.out:
            if name.startswith('fold'):
                fold = int(name[-1])
                src = explicit_mask(length, fold, MAX_LEN).to(self.device)
                nz = self.npu.npu_format_cast(src, 29)
                if fold in self.full:
                    self.full[fold].copy_(nz)
                else:
                    self.full[fold] = nz
        torch.npu.synchronize()

    def run(self, name):
        pa = name == 'pa'
        fold = int(name[-1]) if name.startswith('fold') else 1
        shape = (Q * fold, H // fold, D)
        args = dict(query=self.q.view(shape), key_cache=self.cache[0], value_cache=self.cache[1],
                    block_table=self.tables if pa else self.tables[:1],
                    context_lens=self.lens if pa else self.length,
                    num_kv_heads=1, num_heads=H // fold, scale_value=D ** -0.5,
                    out=self.out[name].view(shape))
        if pa:
            self.npu._npu_paged_attention(**args)
        elif name == 'v2':
            self.npu._npu_paged_attention_splitfuse_v2(**args, seq_len=self.qlens[1], mask=self.mask, mask_type=5)
        else:
            self.npu._npu_paged_attention_splitfuse(**args, seq_len=self.qlens[fold], mask=self.full[fold])

    def capture(self):
        graphs = {}
        for name in self.out:
            for _ in range(3):
                self.run(name)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                self.run(name)
            graphs[name] = graph
            torch.npu.synchronize()
        return graphs


def compare(case, graphs, length, probe, ref):
    for name, graph in graphs.items():
        out = case.out[name]
        out.fill_(float('nan'))
        case.run(name)
        eager = out.cpu()
        out.fill_(float('nan'))
        graph.replay()
        actual = out.cpu()
        if not torch.equal(actual, eager):
            raise AssertionError(f'{name} stale/mismatched graph at length={length}')
        error = check(name, actual, ref, probe)
        if name == 'v2':
            baseline = actual
        bits = (actual.view(torch.int16) != baseline.view(torch.int16)).sum().item()
        delta = (actual - baseline).abs().max().item()
        print(f'length={length} probe={int(probe)} {name} max_err_fp32={error:.6g} '
              f'max_diff_v2={delta:.6g} different_fp16={bits}', flush=True)


def measure(graphs, length, args):
    samples = {name: [] for name in graphs}
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for graph in graphs.values():
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    for name in (list(graphs) + list(reversed(graphs))) * args.rounds:
        a.record()
        for _ in range(args.iters):
            graphs[name].replay()
        b.record()
        torch.npu.synchronize()
        samples[name].append(a.elapsed_time(b) * 1000 / args.iters)
    for name, times in samples.items():
        us = statistics.median(times)
        print(f'length={length} {name} median_us={us:.2f} one_read_GBps={length*D*4/us/1000:.1f} '
              f'samples_us={[round(t, 2) for t in times]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, required=True, help='idle logical NPU index')
    parser.add_argument('--lengths', type=int, nargs='+', default=[1024, 20000, 50000, 100003])
    parser.add_argument('--candidates', nargs='*', choices=('pa', 'fold1', 'fold2', 'fold3', 'fold6'),
                        default=['pa', 'fold2'])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()
    if (args.device < 0 or min(args.lengths) < 64 or max(args.lengths) > MAX_LEN
            or min(args.iters, args.rounds) <= 0):
        parser.error('expected device >= 0, lengths 64..204800, iters/rounds > 0')
    import torch_npu

    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(27)
    width = (max(args.lengths) + BLOCK - 1) // BLOCK * BLOCK
    with torch.inference_mode():
        case = Case(torch_npu, device, width, ['v2', *args.candidates])
        case.load(min(args.lengths) - 3, False)
        graphs = case.capture()
        for length in args.lengths:
            for probe in (True, False):
                ref = case.load(length, probe)
                compare(case, graphs, length, probe, ref)
            measure(graphs, length, args)


if __name__ == '__main__':
    main()
