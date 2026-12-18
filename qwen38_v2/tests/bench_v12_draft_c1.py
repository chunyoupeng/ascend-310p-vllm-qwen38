#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone NPU0 / CPU(--simulate) microbenchmark for Track C1 (Chapter 6.1):
1. 64-slot pinned host DRAM (640 MiB/rank) async D2H save & H2D restore (<1 ms target).
2. Draft lm_head W8A8 FRACTAL_NZ pruning (62,080 -> 12,000 static + 256 dynamic context) ACLGraph ABBA.
3. CPU SuffixDecoding latency at 30K & 100K context (L1 2-gram hash filter + LCS continuation).
"""
from __future__ import annotations

import argparse
from statistics import median
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen38_v2.patches.suffix_decoding_27b import SuffixDrafter310P


def bench_suffix_cpu() -> dict[str, float]:
    rng = np.random.default_rng(42)
    arr = rng.integers(50, 40000, size=100200, dtype=np.int32)
    schema = np.arange(150000, 150048, dtype=np.int32)
    arr[512:560] = schema
    drafter = SuffixDrafter310P(max_slots=4, num_spec_tokens=7)
    # Warm L1 hash filter up to 99,900
    assert not drafter.has_potential_match(0, arr, 99900)
    t0 = time.perf_counter()
    for step in range(200):
        drafter.has_potential_match(0, arr, 99901 + step)
    prose_us = (time.perf_counter() - t0) / 200.0 * 1e6

    arr[99950:99958] = schema[:8]
    t1 = time.perf_counter()
    prop = None
    for _ in range(200):
        drafter._cooldown[0] = 0
        prop = drafter.propose_slot(0, arr, 99958)
    hit_us = (time.perf_counter() - t1) / 200.0 * 1e6
    if prop is None or not prop.skip_dflash2 or prop.tokens.tolist() != schema[8:15].tolist():
        raise AssertionError(f"Unexpected suffix proposal: {prop}")
    return {"prose_filter_100k_us": prose_us, "schema_match_100k_us": hit_us}


def bench_npu_or_sim(device_str: str, simulate: bool, iters: int = 80, rounds: int = 4) -> None:
    cpu_stats = bench_suffix_cpu()
    print(
        f"[1/3] SuffixDecoding 100K CPU: stage1_filter={cpu_stats['prose_filter_100k_us']:.2f} us | "
        f"stage2_lcs_match={cpu_stats['schema_match_100k_us']:.2f} us (PASS)"
    )
    if simulate:
        print("[2/3] Simulate mode: skipping NPU pinned DMA & ACLGraph timing (OK)")
        return

    import torch_npu

    dev = torch.device(device_str)
    torch.npu.set_device(dev)
    if hasattr(torch.npu, "set_compile_mode"):
        torch.npu.set_compile_mode(jit_compile=False)

    # [2/3] 64-slot pinned host DRAM pool (640 MiB) async H2D restore & D2H save
    k_dev = torch.randn((5, 2, 2048, 256), dtype=torch.float16, device=dev)
    v_dev = torch.randn((5, 2, 2048, 256), dtype=torch.float16, device=dev)
    p_dev = torch.arange(2048, dtype=torch.int32, device=dev)
    pool = [
        (
            torch.empty_like(k_dev, device="cpu", pin_memory=True),
            torch.empty_like(v_dev, device="cpu", pin_memory=True),
            torch.empty_like(p_dev, device="cpu", pin_memory=True),
        )
        for _ in range(64)
    ]
    for kh, vh, ph in pool[:4]:
        kh.copy_(k_dev, non_blocking=True)
        vh.copy_(v_dev, non_blocking=True)
        ph.copy_(p_dev, non_blocking=True)
    torch.npu.synchronize()

    k_out = torch.empty_like(k_dev)
    v_out = torch.empty_like(v_dev)
    p_out = torch.empty_like(p_dev)
    ev0 = torch.npu.Event(enable_timing=True)
    ev1 = torch.npu.Event(enable_timing=True)
    ev0.record()
    for i in range(32):
        kh, vh, ph = pool[i % 4]
        k_out.copy_(kh, non_blocking=True)
        v_out.copy_(vh, non_blocking=True)
        p_out.copy_(ph, non_blocking=True)
    ev1.record()
    torch.npu.synchronize()
    h2d_ms = ev0.elapsed_time(ev1) / 32.0
    if not (torch.equal(k_out, k_dev) and torch.equal(v_out, v_dev) and torch.equal(p_out, p_dev)):
        raise AssertionError("Pinned H2D restore mismatch")
    print(f"[2/3] 64-slot (640 MiB) pinned H2D 10 MiB restore: {h2d_ms:.3f} ms (bitwise PASS)")

    # [3/3] Draft lm_head W8A8 FRACTAL_NZ full [62080, 5120] vs pruned [12000, 5120] + 256 dynamic context
    rows, h_dim, n_full, n_static, n_dyn, k = 7, 5120, 62080, 12000, 256, 16
    x = torch.randn((1, rows, h_dim), dtype=torch.float16, device=dev)
    w_full_nd = torch.randint(-64, 64, (n_full, h_dim), dtype=torch.int8, device=dev)
    ws_full = (torch.rand(n_full, dtype=torch.float32, device=dev) * 0.01 + 0.001).contiguous()
    w_full_nz = torch_npu.npu_format_cast(w_full_nd, 29).transpose(0, 1)

    keep = torch.arange(n_static, dtype=torch.int64, device=dev)
    w_sub_nz = torch_npu.npu_format_cast(w_full_nd.index_select(0, keep), 29).transpose(0, 1)
    ws_sub = ws_full.index_select(0, keep).contiguous()
    del w_full_nd

    dyn_w = torch.randn((1, n_dyn, h_dim), dtype=torch.float16, device=dev) * 0.02
    dyn_b = torch.zeros((1, n_dyn), dtype=torch.float32, device=dev)
    dyn_ids = torch.arange(n_static, n_static + n_dyn, dtype=torch.int64, device=dev).unsqueeze(0)

    def run_full():
        qx, ps = torch_npu.npu_dynamic_quant(x.view(rows, h_dim))
        logits = torch_npu.npu_quant_matmul(qx, w_full_nz, ws_full, pertoken_scale=ps, output_dtype=torch.float16)
        return torch.topk(logits, k=k, dim=-1)

    def run_pruned():
        qx, ps = torch_npu.npu_dynamic_quant(x.view(rows, h_dim))
        s_logits = torch_npu.npu_quant_matmul(qx, w_sub_nz, ws_sub, pertoken_scale=ps, output_dtype=torch.float16)
        sv, si = torch.topk(s_logits, k=k, dim=-1)
        s_ids = keep.index_select(0, si.reshape(-1)).view(rows, k)
        d_logits = torch.bmm(x, dyn_w.transpose(1, 2)).to(torch.float32) + dyn_b.unsqueeze(1)
        dv, di = torch.topk(d_logits, k=k, dim=-1)
        d_ids = dyn_ids.reshape(-1).index_select(0, di.reshape(-1)).view(rows, k)
        mv = torch.cat((sv.to(torch.float32), dv.view(rows, k)), dim=-1)
        mi = torch.cat((s_ids, d_ids), dim=-1)
        lv, tm = torch.topk(mv, k=k, dim=-1)
        return lv, mi.gather(-1, tm)

    graphs = []
    for fn in (run_full, run_pruned):
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            fn()
        torch.npu.synchronize()
        graphs.append(g)

    times: list[list[float]] = [[], []]
    for idx in (0, 1, 1, 0) * rounds:
        ev0.record()
        for _ in range(iters):
            graphs[idx].replay()
        ev1.record()
        torch.npu.synchronize()
        times[idx].append(ev0.elapsed_time(ev1) / float(iters))

    t_full, t_pruned = median(times[0]), median(times[1])
    print(
        f"[3/3] Draft lm_head + Top-16 ACLGraph ABBA (rows=7): full_62080={t_full:.3f} ms -> "
        f"pruned_12000+256dyn={t_pruned:.3f} ms (delta={t_pruned - t_full:+.3f} ms, {t_full / max(t_pruned, 1e-6):.2f}x)"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--iters", type=int, default=80)
    args = p.parse_args()
    bench_npu_or_sim(args.device, args.simulate, iters=args.iters)


if __name__ == "__main__":
    main()
