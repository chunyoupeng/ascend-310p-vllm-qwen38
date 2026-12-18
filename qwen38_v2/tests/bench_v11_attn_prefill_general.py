# SPDX-License-Identifier: Apache-2.0
"""Standalone 310P3 NPU microbench for generalized v11fa2 incremental prefill.

Tests arbitrary non-64/256-aligned single-sequence shapes against CPU FP32 ref:
  - (2387, 30571)
  - (148, 99988)
  - (3616, 20000)

Verifies:
  1. Zero future-token leak (causal marker probe)
  2. Zero tail-page OOB leak (unused slots pos_k >= kv_len poisoned in NZ64 cache)
  3. Exact last Q-tile writeback truncation (guard rows past `rows` untouched)
  4. Bitwise repeatability across repeated launches
  5. Max absolute error vs CPU FP32 reference <= 0.0012
  6. ABBA NPU event timing vs stock SplitFuse v2

Usage (authorized idle 310P3 card inside vllm-ascend container):
  bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attention_prefill.cpp /tmp/v11fa2_gen.so
  TASK_QUEUE_ENABLE=1 python3 -Bu qwen38_v2/tests/bench_v11_attn_prefill_general.py --device 0 --library /tmp/v11fa2_gen.so
"""
from __future__ import annotations

import argparse
import ctypes
import statistics

import torch

try:
    from qwen38_v2.tests import bench_v11_attn_prefill as base
except ImportError:
    import bench_v11_attn_prefill as base

H, D, PAGE, MAX_LEN = base.H, base.D, base.PAGE, base.MAX_LEN
DEFAULT_SHAPES = [
    (2387, 30571),
    (148, 99988),
    (3616, 20000),
]
MAX_ABS_TOL = 0.0012


def run_shape(torch_npu, device, launch, rows: int, kv_len: int, *, rounds: int, iters: int,
              max_err: float = MAX_ABS_TOL) -> tuple[float, float]:
    print(f'=== v11fa2 generalized: Q={rows} KV={kv_len} ===', flush=True)
    capacity = max(4096, (kv_len + PAGE - 1) // PAGE + 64)
    shape = (capacity, D // 16, PAGE, 16)
    cache = [torch_npu.empty_with_format(shape, dtype=torch.float16, device=device, acl_format=29)
             for _ in range(2)]
    if any(torch_npu.get_npu_format(c) != 29 for c in cache):
        raise RuntimeError('requires physical NZ64 pages')

    # Allocate +16 guard rows after `out` to verify truncated Q-tile writeback never overflows.
    guard_rows = 16
    sentinel_bits = 0x5A3C
    out_backing = torch.empty((rows + guard_rows, H, D), dtype=torch.float16, device=device)
    out = out_backing[:rows]
    stock = torch.empty((rows, H, D), dtype=torch.float16, device=device)

    upper = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
    if rows == kv_len:
        mask = torch.zeros_like(upper, dtype=torch.float16).masked_fill_(upper, -torch.inf)
        packed = mask.view(1, 2048, 128, 16).transpose(1, 2).contiguous()
        stock_mask = torch_npu.npu_format_cast(packed.to(device), 29)
    else:
        stock_mask = (upper.half() * -10000).to(device)
    q_len_cpu = torch.tensor([rows], dtype=torch.int32, pin_memory=True)
    ctx_dev = torch.tensor([kv_len], dtype=torch.int32, device=device)

    for probe in (True, False):
        q, k, v = base.inputs(rows, kv_len, probe)
        q_dev = q.to(device)
        k_dev, v_dev = k[:, None].to(device), v[:, None].to(device)
        table_cpu = torch.randperm(capacity, dtype=torch.int32)[:MAX_LEN // PAGE]
        table_dev = table_cpu.view(1, -1).to(device)
        num_pages = (kv_len + PAGE - 1) // PAGE
        all_slots = (table_cpu[:num_pages, None] * PAGE + torch.arange(PAGE, dtype=torch.int32)).flatten()

        # Poison unused tail slots pos_k >= kv_len with huge finite sentinels.
        tail_count = num_pages * PAGE - kv_len
        if tail_count > 0:
            poison_k = torch.full((tail_count, 1, D), 14.0, dtype=torch.float16, device=device)
            poison_v = torch.full((tail_count, 1, D), 64.0, dtype=torch.float16, device=device)
            torch_npu._npu_reshape_and_cache(
                key=poison_k, value=poison_v, key_cache=cache[0], value_cache=cache[1],
                slot_indices=all_slots[kv_len:].to(device))
        valid_slots = all_slots[:kv_len]
        for off in range(0, kv_len, 4096):
            sl = slice(off, min(off + 4096, kv_len))
            torch_npu._npu_reshape_and_cache(
                key=k_dev[sl], value=v_dev[sl], key_cache=cache[0], value_cache=cache[1],
                slot_indices=valid_slots[sl].to(device))

        ptrs = (q_dev.data_ptr(), cache[0].data_ptr(), cache[1].data_ptr(),
                table_dev.data_ptr(), out.data_ptr())
        if any(p % 32 for p in ptrs):
            raise RuntimeError('32B alignment required')

        def run_cand():
            # TASK_QUEUE_ENABLE=1: always re-fetch current_stream before ctypes launch.
            rc = launch(int(torch.npu.current_stream().npu_stream), *ptrs, capacity, rows, kv_len)
            if rc:
                raise RuntimeError(f'launch_full_attn_v11_prefill failed: {rc}')
            return out

        def run_stock():
            args = dict(query=q_dev, mask=stock_mask, scale_value=0.0625, num_heads=H,
                        num_kv_heads=1, out=stock)
            if rows == kv_len:
                torch_npu._npu_flash_attention_v3(**args, key=k_dev, value=v_dev,
                                                  seq_len=q_len_cpu, mask_type=3)
            else:
                torch_npu._npu_paged_attention_splitfuse_v2(
                    **args, key_cache=cache[0], value_cache=cache[1], seq_len=q_len_cpu,
                    block_table=table_dev, context_lens=ctx_dev, mask_type=5)
            return stock

        out_backing.view(torch.int16).fill_(sentinel_bits)
        actual = run_cand().cpu()
        guard_after = out_backing[rows:].view(torch.int16).cpu()
        if not torch.all(guard_after == sentinel_bits):
            raise AssertionError(f'Q-tile writeback overflow past rows={rows}')

        out.fill_(float('nan'))
        actual2 = run_cand().cpu()
        if not torch.equal(actual.view(torch.int16), actual2.view(torch.int16)):
            raise AssertionError('nonrepeatable candidate output')

        ref = base.reference(q, k, v)
        err, rel = base.check(actual, ref, probe, max_err=max_err, max_rel=0.003)

        stock.fill_(float('nan'))
        stock_out = run_stock().cpu()
        stock_err = (stock_out.float() - ref).abs().max().item()
        print(f'  probe={int(probe)} max_abs_err={err:.6f} (tol={max_err}) rel_l2={rel:.6g} '
              f'stock_max_err={stock_err:.6f} tail_poison_slots={tail_count} guard_ok=1', flush=True)

    # ABBA timing on the last (non-probe random) staged input
    ops = (run_stock, run_cand)
    for op in ops:
        for _ in range(3):
            op()
    torch.npu.synchronize()
    ev0, ev1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    samples = [[], []]
    for idx in [0, 1, 1, 0] * rounds:
        ev0.record()
        for _ in range(iters):
            ops[idx]()
        ev1.record()
        torch.npu.synchronize()
        samples[idx].append(ev0.elapsed_time(ev1) / iters)
    stock_ms = statistics.median(samples[0])
    cand_ms = statistics.median(samples[1])
    speedup = stock_ms / cand_ms if cand_ms > 0 else 0.0
    print(f'  ABBA timing: stock={stock_ms:.4f} ms  v11fa2={cand_ms:.4f} ms  '
          f'speedup={speedup:.2f}x  delta_16L={(stock_ms - cand_ms) * 16:.2f} ms', flush=True)
    return stock_ms, cand_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--library', required=True)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--iters', type=int, default=5)
    parser.add_argument('--max-err', type=float, default=MAX_ABS_TOL)
    parser.add_argument('--chunk', nargs=2, type=int, action='append', metavar=('Q', 'KV'))
    parser.add_argument('--include-aligned', action='store_true')
    args = parser.parse_args()

    shapes = args.chunk or list(DEFAULT_SHAPES)
    if args.include_aligned:
        shapes = shapes + [(4096, 16384), (3584, 19968)]
    import torch_npu
    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(2712)
    launch = base.load(args.library)
    with torch.inference_mode():
        for rows, kv_len in shapes:
            run_shape(torch_npu, device, launch, rows, kv_len,
                      rounds=args.rounds, iters=args.iters, max_err=args.max_err)
    print('ALL GENERALIZED V11FA2 CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
