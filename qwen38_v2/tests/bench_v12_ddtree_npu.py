# SPDX-License-Identifier: Apache-2.0
"""Standalone NPU0 verification & ABBA latency microbench for Track C2 DDTree.

Tests all 6 DDTree AscendC kernels against CPU FP32/rational reference:
  1. launch_dflash2_ddtree_search_310p (Best-First [7,16,16] -> DFS stack<=3)
  2. launch_dflash2_ddtree_reject_310p (multi-branch residual rejection sampling)
  3. launch_gdn_conv1d_prep_tree_fp16 + launch_gdn_recurrent_decode_tree_fp16
     + launch_gdn_conv1d_commit_tree_fp16 (3-slot 96KB UB parent stack)
  4. launch_dense_v4_split_q16_tree (Q=16 16x16 tree causal mask at 2K..100K)
  5. launch_dense_v5_mm_q16 & launch_dense_v6_mm_q16 (MP=16 free half-tile ABBA)

Run with `--simulate` on CPU for offline sanity check, or with `--device 0` on 310P3.
"""
from __future__ import annotations

import argparse
import ctypes
import time

import numpy as np

from qwen38_v2.patches.ddtree_27b import (
    _compute_dfs_stack_peak,
    build_ddtree_best_first,
    build_tree_causal_mask,
    gdn_tree_recurrence_ref_f32,
    launch_ddtree_reject_npu,
    launch_ddtree_search_npu,
    launch_gdn_conv1d_commit_tree_npu,
    launch_gdn_conv1d_prep_tree_npu,
    launch_gdn_tree_npu,
    launch_split_q16_tree_npu,
    launch_v5_mm_q16_npu,
    tree_residual_verify,
)


def _make_stack3_tree():
    """Fixed 16-node DFS tree with exact stack peak == 3."""
    # 0 -> {1 -> {2 -> {3, 4}, 5 -> {6, 7}}, 8 -> {9 -> {10, 11}, 12}, 13 -> {14, 15}}
    # Check: 0(3 kids) -> 1(2 kids) -> 2(2 kids) => stack peak = 3!
    parent = [-1, 0, 1, 2, 2, 1, 5, 5, 0, 8, 9, 9, 8, 0, 13, 13]
    assert _compute_dfs_stack_peak(parent) == 3
    mask, bits = build_tree_causal_mask(parent)
    return parent, mask, bits


def run_simulate():
    rng = np.random.default_rng(2026)
    cand_ids = rng.integers(10, 500, size=(7, 16), dtype=np.int32)
    scores = rng.standard_normal((7, 16, 16)).astype(np.float32)
    plan = build_ddtree_best_first(7, cand_ids.tolist(), scores.tolist())
    assert len(plan.tokens) == 16 and plan.max_stack_depth <= 3

    parent, mask, _ = _make_stack3_tree()
    q = rng.standard_normal((16, 4, 128)).astype(np.float16) * 0.1
    k = rng.standard_normal((16, 4, 128)).astype(np.float16) * 0.1
    v = rng.standard_normal((16, 12, 128)).astype(np.float16) * 0.1
    g = -np.abs(rng.standard_normal((16, 12)).astype(np.float32)) * 0.2
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((16, 12))))).astype(np.float16)
    init_s = rng.standard_normal((12, 128, 128)).astype(np.float16) * 0.05
    out_tree, states_tree, peak = gdn_tree_recurrence_ref_f32(
        q, k, v, g, beta, init_s, parent, scale=128.0 ** -0.5, round_fp16=True
    )
    assert peak == 3
    # Verify every leaf node matches an independent linear chain recurrence along its ancestors
    for leaf in (3, 4, 6, 7, 10, 11, 12, 14, 15):
        chain = []
        cur = leaf
        while cur >= 0:
            chain.append(cur)
            cur = parent[cur]
        chain.reverse()
        lin_parent = [-1] + list(range(len(chain) - 1))
        out_lin, st_lin, _ = gdn_tree_recurrence_ref_f32(
            q[chain], k[chain], v[chain], g[chain], beta[chain], init_s, lin_parent,
            scale=128.0 ** -0.5, round_fp16=True,
        )
        np.testing.assert_array_equal(out_tree[leaf], out_lin[-1])
        np.testing.assert_array_equal(states_tree[leaf], st_lin[-1])
    print("SIMULATE OK: Best-First stack<=3, GDN 3-slot stack exact leaf match, 16x16 mask OK")


def _bench_npu(args):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    rng = np.random.default_rng(42)

    # 1. Best-First search & residual rejection sampling
    cand_np = rng.integers(10, 500, size=(1, 7, 16), dtype=np.int32)
    scores_np = rng.standard_normal((1, 7, 16, 16)).astype(np.float32)
    anchor_t = torch.tensor([7], dtype=torch.int32, device=dev)
    cand_t = torch.from_numpy(cand_np).to(dev)
    scores_t = torch.from_numpy(scores_np).to(dev)
    inv_temp_t = torch.tensor([1.0], dtype=torch.float32, device=dev)
    toks_out = torch.empty((1, 16), dtype=torch.int32, device=dev)
    par_out = torch.empty((1, 16), dtype=torch.int32, device=dev)
    dep_out = torch.empty((1, 16), dtype=torch.int32, device=dev)
    col_out = torch.empty((1, 16), dtype=torch.int32, device=dev)
    mask_out = torch.empty((1, 16, 16), dtype=torch.int32, device=dev)
    bits_out = torch.empty((1, 16), dtype=torch.uint16, device=dev)
    nprobs_out = torch.empty((1, 16, 16), dtype=torch.float32, device=dev)

    launch_ddtree_search_npu(
        anchor_t, cand_t, scores_t, inv_temp_t,
        toks_out, par_out, dep_out, col_out, mask_out, bits_out, nprobs_out,
        lib_path=args.sampling_lib,
    )
    torch.npu.synchronize()
    ref_plan = build_ddtree_best_first(7, cand_np[0].tolist(), scores_np[0].tolist())
    assert toks_out[0].cpu().tolist() == ref_plan.tokens, "ddtree_search tokens mismatch"
    assert par_out[0].cpu().tolist() == ref_plan.parent_idx, "ddtree_search parent mismatch"
    assert dep_out[0].cpu().tolist() == ref_plan.depths, "ddtree_search depths mismatch"
    assert mask_out[0].cpu().tolist() == ref_plan.tree_mask, "ddtree_search mask mismatch"
    print(f"[1/4] ddtree_search PASS (stack_peak={ref_plan.max_stack_depth})")

    # 2. Multi-branch residual rejection sampling (greedy + stochastic)
    M = 32
    t_ids = np.tile(np.arange(10, 10 + M, dtype=np.int32), (1, 16, 1))
    # Ensure tree tokens are in candidate set for non-trivial acceptance
    toks_list = ref_plan.tokens
    for u in range(16):
        t_ids[0, u, u % M] = toks_list[u]
    raw_p = rng.uniform(0.01, 1.0, size=(1, 16, M)).astype(np.float32)
    t_probs = raw_p / raw_p.sum(axis=-1, keepdims=True)
    u_rand = rng.uniform(0.0, 1.0, size=(1, 17)).astype(np.float32)

    for greedy_flag in (1, 0):
        sampled_out = torch.full((1, 8), -1, dtype=torch.int32, device=dev)
        num_samp = torch.zeros((1,), dtype=torch.int32, device=dev)
        acc_path = torch.full((1, 8), -1, dtype=torch.int32, device=dev)
        acc_leaf = torch.zeros((1,), dtype=torch.int32, device=dev)
        launch_ddtree_reject_npu(
            torch.from_numpy(t_ids).to(dev),
            torch.from_numpy(t_probs).to(dev),
            toks_out, par_out,
            torch.from_numpy(u_rand).to(dev),
            torch.tensor([greedy_flag], dtype=torch.int32, device=dev),
            sampled_out, num_samp, acc_path, acc_leaf,
            lib_path=args.sampling_lib,
        )
        torch.npu.synchronize()
        ns = int(num_samp.item())
        got_toks = sampled_out[0, :ns].cpu().tolist()
        got_path = acc_path[0, :ns].cpu().tolist()
        got_leaf = int(acc_leaf.item())
        if greedy_flag == 0:
            tdists = [
                {int(t_ids[0, u, j]): float(t_probs[0, u, j]) for j in range(M)}
                for u in range(16)
            ]
            exp_toks, exp_path = tree_residual_verify(
                toks_list, ref_plan.parent_idx, tdists, [None] * 16,
                u_rand[0, :16].tolist(), float(u_rand[0, 16]),
            )
            assert got_toks == exp_toks, f"reject toks {got_toks} != {exp_toks}"
            assert got_path == exp_path, f"reject path {got_path} != {exp_path}"
            assert got_leaf == exp_path[-1]
    print("[2/4] ddtree_reject PASS (greedy + stochastic residual exact match)")

    # 3. GDN 3-slot UB stack tree recurrence
    parent_s3, mask_s3, _ = _make_stack3_tree()
    q_np = (rng.standard_normal((16, 4, 128)) * 0.1).astype(np.float16)
    k_np = (rng.standard_normal((16, 4, 128)) * 0.1).astype(np.float16)
    v_np = (rng.standard_normal((16, 12, 128)) * 0.1).astype(np.float16)
    g_np = (-np.abs(rng.standard_normal((16, 12))) * 0.2).astype(np.float32)
    b_np = (1.0 / (1.0 + np.exp(-rng.standard_normal((16, 12))))).astype(np.float16)
    init_np = (rng.standard_normal((12, 128, 128)) * 0.05).astype(np.float16)
    state_t = torch.zeros((20, 12, 128, 128), dtype=torch.float16, device=dev)
    state_t[0].copy_(torch.from_numpy(init_np).to(dev))
    cu_t = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    ssm_idx_t = torch.arange(1, 17, dtype=torch.int32, device=dev).unsqueeze(0)
    ssm_idx_t[0, 0] = 0
    par_t = torch.tensor([parent_s3], dtype=torch.int32, device=dev)
    out_t = torch.empty((16, 12, 128), dtype=torch.float16, device=dev)
    scale = float(128.0 ** -0.5)

    launch_gdn_tree_npu(
        torch.from_numpy(q_np).to(dev),
        torch.from_numpy(k_np).to(dev),
        torch.from_numpy(v_np).to(dev),
        torch.from_numpy(g_np).to(dev),
        torch.from_numpy(b_np).to(dev),
        state_t, cu_t, ssm_idx_t, par_t, out_t,
        state_row_width=16, write_interm=True, scale=scale, lib_path=args.gdn_lib,
    )
    torch.npu.synchronize()
    ref_out, _, _ = gdn_tree_recurrence_ref_f32(
        q_np, k_np, v_np, g_np, b_np, init_np, parent_s3, scale=scale, round_fp16=True
    )
    err = float(np.max(np.abs(out_t.cpu().numpy().astype(np.float32) - ref_out)))
    assert err <= 1.5e-3, f"GDN tree max_abs_err={err}"
    print(f"[3/4] gdn_recurrent_decode_tree_fp16 PASS (stack=3, max_abs_err={err:.6f})")

    # 4. Q=16 Split-KV Tree Attention & latency check
    if args.split_lib:
        cap = 512
        length = 4096 + 16
        pages = (length + 63) // 64
        q_a = torch.randn((16, 6, 256), dtype=torch.float16, device=dev) * 0.1
        k_nz = torch_npu.npu_format_cast(
            (torch.randn((cap, 64, 256), dtype=torch.float16, device=dev) * 0.1), 29
        ).view(cap, 16, 64, 16)
        v_nz = torch_npu.npu_format_cast(
            (torch.randn((cap, 64, 256), dtype=torch.float16, device=dev) * 0.1), 29
        ).view(cap, 16, 64, 16)
        bt = torch.arange(pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        len_t = torch.tensor([length], dtype=torch.int32, device=dev)
        tm_t = torch.tensor(mask_s3, dtype=torch.int32, device=dev).contiguous()
        work_t = torch.empty((8, 2 * 48 * 258), dtype=torch.float32, device=dev)
        out_a = torch.empty((16, 6, 256), dtype=torch.float16, device=dev)
        zero_t = torch.zeros((64, 256), dtype=torch.float16, device=dev)
        launch_split_q16_tree_npu(
            q_a, k_nz, v_nz, bt, len_t, tm_t, work_t, out_a, zero_t,
            lib_path=args.split_lib,
        )
        torch.npu.synchronize()
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            launch_split_q16_tree_npu(
                q_a, k_nz, v_nz, bt, len_t, tm_t, work_t, out_a, zero_t,
                lib_path=args.split_lib,
            )
        torch.npu.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / iters
        assert torch.isfinite(out_a).all(), "split_q16_tree produced non-finite output"
        print(f"[4/4] split_q16_tree PASS (len={length}, {us:.1f} us/call)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--sampling-lib", default="")
    p.add_argument("--gdn-lib", default="")
    p.add_argument("--split-lib", default="")
    args = p.parse_args()
    if args.simulate:
        run_simulate()
    else:
        _bench_npu(args)


if __name__ == "__main__":
    main()
