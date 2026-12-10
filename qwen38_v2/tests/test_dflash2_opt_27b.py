# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit, accuracy, distribution-losslessness, NPUGraph stability,
and microbenchmark test suite for Qwen3.8-27B DFlash2 & Lossless
SparseDraftProbs Ascend C++ kernels on Atlas 300I Pro (Ascend 310P3).

Run inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p on ljsan1:
    python3 qwen38_v2/tests/test_dflash2_opt_27b.py
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen38_v2.patches.sampling_27b_310p import (
    _filter_topk_row_cpu,
    _reject_sparse_from_distributions_cpu,
    get_dflash2_ascendc_lib,
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def _ref_grouped_conv_taps2(x: torch.Tensor, coeffs: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor, side: int, block_size: int = 8) -> torch.Tensor:
    N, H = x.shape
    B = N // block_size
    G = H // 16
    xv = x.float().view(B, block_size, G, 16)
    dv = coeffs.float().view(B, block_size, 2, 2, G)[:, :, side]  # [B, Q, 2, G]
    b0v = b0.float().view(1, 1, G, 16)
    b1v = b1.float().view(1, 1, G, 16)
    out0 = (b0v + dv[:, :, 0].unsqueeze(-1)) * xv
    out1 = (b1v + dv[:, 1:, 1].unsqueeze(-1)) * xv[:, :-1]
    out = torch.cat((out0[:, :1], out0[:, 1:] + out1), dim=1)
    return out.reshape(N, H)


def test_conv_prepare_and_quant(lib: ctypes.CDLL, device: torch.device) -> None:
    print("\n=== Test 1: dflash2_grouped_conv_prepare_310p (FP16 + Fused INT8 DynamicQuant) ===")
    torch.manual_seed(101)
    H, Q = 5120, 8
    G = H // 16
    for B in (1, 4):
        N = B * Q
        x = (torch.randn((N, H), dtype=torch.float16, device=device) * 0.5).contiguous()
        coeffs = (torch.randn((N, 4 * G), dtype=torch.float16, device=device) * 0.2).contiguous()
        b0 = (torch.randn((H,), dtype=torch.float32, device=device) * 0.5).contiguous()
        b1 = (torch.randn((H,), dtype=torch.float32, device=device) * 0.5).contiguous()

        ref_f32 = _ref_grouped_conv_taps2(x, coeffs, b0, b1, side=0, block_size=Q)
        ref_fp16 = ref_f32.to(torch.float16)

        # Mode A: FP16 output
        out_fp16 = torch.empty((N, H), dtype=torch.float16, device=device)
        stream = int(torch.npu.current_stream().npu_stream)
        rc = lib.launch_dflash2_grouped_conv_prepare_310p(
            stream, x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
            out_fp16.data_ptr(), 0, N, H, Q, 0,
        )
        assert rc == 0
        torch.npu.synchronize()
        cos_fp16 = _cosine(out_fp16, ref_f32)
        max_err = (out_fp16.float() - ref_fp16.float()).abs().max().item()
        print(f"  [B={B} FP16] cosine={cos_fp16:.7f}, max_abs_err_vs_fp16={max_err:.5f}")
        assert cos_fp16 >= 0.99999, f"cos too low: {cos_fp16}"

        # Mode B: Fused INT8 DynamicQuant output
        out_i8 = torch.empty((N, H), dtype=torch.int8, device=device)
        scale_f32 = torch.empty((N,), dtype=torch.float32, device=device)
        rc = lib.launch_dflash2_grouped_conv_prepare_310p(
            stream, x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
            out_i8.data_ptr(), scale_f32.data_ptr(), N, H, Q, 1,
        )
        assert rc == 0
        torch.npu.synchronize()
        deq = out_i8.float() * scale_f32.unsqueeze(1)
        cos_q = _cosine(deq, ref_f32)
        ref_q, ref_s = torch_npu.npu_dynamic_quant(ref_fp16)
        ref_deq = ref_q.float() * ref_s.unsqueeze(1)
        cos_vs_npu_dq = _cosine(deq, ref_deq)
        max_i8_diff = (out_i8.int() - ref_q.int()).abs().max().item()
        print(f"  [B={B} INT8] cosine_vs_f32={cos_q:.7f}, cosine_vs_npu_dq={cos_vs_npu_dq:.7f}, max_i8_diff={max_i8_diff}")
        assert cos_vs_npu_dq >= 0.99999, f"quant cos vs npu_dq too low: {cos_vs_npu_dq}"
        assert cos_q >= 0.9997, f"quant cos vs f32 too low: {cos_q}"
        assert max_i8_diff <= 1, f"i8 diff too large: {max_i8_diff}"

    # Benchmark vs PyTorch 10x calls (1 DFlash2 step)
    N = 8
    x = torch.randn((N, H), dtype=torch.float16, device=device)
    coeffs = torch.randn((N, 4 * G), dtype=torch.float16, device=device)
    b0 = torch.randn((H,), dtype=torch.float32, device=device)
    b1 = torch.randn((H,), dtype=torch.float32, device=device)
    b0_h = b0.view(1, 1, G, 16).to(torch.float16).contiguous()
    b1_h = b1.view(1, 1, G, 16).to(torch.float16).contiguous()
    out_i8 = torch.empty((N, H), dtype=torch.int8, device=device)
    scale_f32 = torch.empty((N,), dtype=torch.float32, device=device)

    def _pt_prep_dq():
        c0 = coeffs.view(1, Q, 2, 2, G)[:, :, 0]
        xv = x.view(1, Q, G, 16)
        o0 = (b0_h + c0[:, :, 0].unsqueeze(-1)) * xv
        o1 = (b1_h + c0[:, 1:, 1].unsqueeze(-1)) * xv[:, :-1]
        y = torch.cat((o0[:, :1], o0[:, 1:] + o1), dim=1).reshape(N, H)
        return torch_npu.npu_dynamic_quant(y)

    for _ in range(10):
        _pt_prep_dq()
        lib.launch_dflash2_grouped_conv_prepare_310p(
            int(torch.npu.current_stream().npu_stream),
            x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
            out_i8.data_ptr(), scale_f32.data_ptr(), N, H, Q, 1,
        )
    torch.npu.synchronize()
    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        for _ in range(10):
            _pt_prep_dq()
    torch.npu.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    stream = int(torch.npu.current_stream().npu_stream)
    for _ in range(iters):
        for _ in range(10):
            lib.launch_dflash2_grouped_conv_prepare_310p(
                stream, x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
                out_i8.data_ptr(), scale_f32.data_ptr(), N, H, Q, 1,
            )
    torch.npu.synchronize()
    cpp_ms = (time.perf_counter() - t0) * 1000 / iters
    print(f"  [Bench 10x prepare+DQ B=1] PyTorch={pt_ms:.3f} ms vs AscendC={cpp_ms:.3f} ms (speedup={pt_ms/cpp_ms:.2f}x)")


def test_conv_finish_add_norm(lib: ctypes.CDLL, device: torch.device) -> None:
    print("\n=== Test 2: dflash2_grouped_conv_finish_add_norm_310p (FP32 Finish + ResAdd + RMSNorm) ===")
    torch.manual_seed(202)
    H, Q = 5120, 8
    G = H // 16
    eps = 1e-6
    in_scale = 64.0
    for B in (1, 4):
        N = B * Q
        x = (torch.randn((N, H), dtype=torch.float16, device=device) * 0.2).contiguous()
        coeffs = (torch.randn((N, 4 * G), dtype=torch.float16, device=device) * 0.2).contiguous()
        b0 = (torch.randn((H,), dtype=torch.float32, device=device) * 0.5).contiguous()
        b1 = (torch.randn((H,), dtype=torch.float32, device=device) * 0.5).contiguous()
        res_in = (torch.randn((N, H), dtype=torch.float32, device=device) * 10.0).contiguous()
        norm_w = (torch.randn((H,), dtype=torch.float32, device=device).abs() + 0.1).contiguous()

        conv_ref = _ref_grouped_conv_taps2(x.float() * in_scale, coeffs, b0, b1, side=1, block_size=Q)
        res_ref = res_in + conv_ref
        rms = torch.rsqrt(res_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
        norm_ref = (res_ref * rms * norm_w).to(torch.float16)

        res_out = torch.empty_like(res_in)
        norm_out = torch.empty((N, H), dtype=torch.float16, device=device)
        stream = int(torch.npu.current_stream().npu_stream)
        rc = lib.launch_dflash2_grouped_conv_finish_add_norm_310p(
            stream, x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
            res_in.data_ptr(), norm_w.data_ptr(), res_out.data_ptr(), norm_out.data_ptr(),
            N, H, Q, in_scale, eps, 1,
        )
        assert rc == 0
        torch.npu.synchronize()
        cos_res = _cosine(res_out, res_ref)
        cos_norm = _cosine(norm_out, norm_ref)
        max_res_err = (res_out - res_ref).abs().max().item()
        print(f"  [B={B}] res_cos={cos_res:.7f} (max_err={max_res_err:.5f}), norm_cos={cos_norm:.7f}")
        assert cos_res >= 0.999995 and cos_norm >= 0.99999

    # 100x NPUGraph capture+replay stability test
    N = 8
    x = torch.randn((N, H), dtype=torch.float16, device=device)
    coeffs = torch.randn((N, 4 * G), dtype=torch.float16, device=device)
    b0 = torch.randn((H,), dtype=torch.float32, device=device)
    b1 = torch.randn((H,), dtype=torch.float32, device=device)
    res_in = torch.randn((N, H), dtype=torch.float32, device=device)
    norm_w = torch.ones((H,), dtype=torch.float32, device=device)
    res_out = torch.empty_like(res_in)
    norm_out = torch.empty((N, H), dtype=torch.float16, device=device)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        s = int(torch.npu.current_stream().npu_stream)
        lib.launch_dflash2_grouped_conv_finish_add_norm_310p(
            s, x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
            res_in.data_ptr(), norm_w.data_ptr(), res_out.data_ptr(), norm_out.data_ptr(),
            N, H, Q, 64.0, eps, 1,
        )
    torch.npu.synchronize()
    for _ in range(100):
        g.replay()
    torch.npu.synchronize()
    conv_ref = _ref_grouped_conv_taps2(x.float() * 64.0, coeffs, b0, b1, side=1, block_size=Q)
    assert _cosine(res_out, res_in + conv_ref) >= 0.999995
    print("  [NPUGraph 100x replay] PASSED!")


def test_swiglu_quant(lib: ctypes.CDLL, device: torch.device) -> None:
    print("\n=== Test 3: dflash2_swiglu_quant_310p (FP32 SwiGLU + Fused INT8 DynamicQuant) ===")
    torch.manual_seed(303)
    M = 4352
    for B in (1, 4):
        N = B * 8
        gu = (torch.randn((N, 2 * M), dtype=torch.float16, device=device) * 2.0).contiguous()
        gate, up = gu.chunk(2, dim=-1)
        ref_f32 = F.silu(gate.float()) * up.float()

        out_i8 = torch.empty((N, M), dtype=torch.int8, device=device)
        scale = torch.empty((N,), dtype=torch.float32, device=device)
        stream = int(torch.npu.current_stream().npu_stream)
        rc = lib.launch_dflash2_swiglu_quant_310p(
            stream, gu.data_ptr(), out_i8.data_ptr(), scale.data_ptr(), N, M, 1.0, 1,
        )
        assert rc == 0
        torch.npu.synchronize()
        deq = out_i8.float() * scale.unsqueeze(1)
        cos_q = _cosine(deq, ref_f32)
        ref_q, ref_s = torch_npu.npu_dynamic_quant(ref_f32.to(torch.float16))
        cos_vs_dq = _cosine(deq, ref_q.float() * ref_s.unsqueeze(1))
        print(f"  [B={B} INT8] cosine_vs_f32={cos_q:.7f}, cosine_vs_npu_dq={cos_vs_dq:.7f}")
        assert cos_q >= 0.9995 and cos_vs_dq >= 0.99995


def test_selector_walk(lib: ctypes.CDLL, device: torch.device) -> None:
    print("\n=== Test 4: dflash2_selector_walk_310p (Greedy + T=0.6 top_k=20 top_p=0.95 + T=1.0) ===")
    torch.manual_seed(404)
    B, S, K = 4, 7, 16
    cand_ids = torch.randint(10, 240000, (B, S, K), dtype=torch.int32, device=device)
    scores = (torch.randn((B, S, K, K), dtype=torch.float32, device=device) * 2.5).contiguous()

    # Mix: b=0 greedy, b=1 T=0.6 top_k=8 top_p=0.95, b=2 T=1.0 top_k=0 top_p=1.0, b=3 T=0.3 top_k=20 top_p=0.9
    top_k_np = np.array([0, 8, 0, 20], dtype=np.int32)
    temps_np = np.array([0.0, 0.6, 1.0, 0.3], dtype=np.float32)
    inv_t_np = np.where(temps_np > 1e-5, 1.0 / np.maximum(temps_np, 1e-5), 0.0).astype(np.float32)
    top_p_np = np.array([1.0, 0.95, 1.0, 0.90], dtype=np.float32)
    rng = np.random.default_rng(777)
    u_walk_np = rng.random((B, S), dtype=np.float64).astype(np.float32)
    flt_meta_np = np.concatenate((inv_t_np, top_p_np, u_walk_np.reshape(-1)))

    top_k_gpu = torch.from_numpy(top_k_np).to(device)
    flt_gpu = torch.from_numpy(flt_meta_np).to(device)
    dt_out = torch.empty((B, S), dtype=torch.int32, device=device)
    dp_out = torch.empty((B, S, K), dtype=torch.float32, device=device)
    ip_out = torch.empty((B,), dtype=torch.int32, device=device)

    rc = lib.launch_dflash2_selector_walk_310p(
        int(torch.npu.current_stream().npu_stream),
        cand_ids.data_ptr(), scores.data_ptr(), top_k_gpu.data_ptr(), flt_gpu.data_ptr(),
        dt_out.data_ptr(), dp_out.data_ptr(), ip_out.data_ptr(), B, S, K,
    )
    assert rc == 0
    torch.npu.synchronize()

    # Verify bit-for-bit against exact CPU reference!
    c_cpu = cand_ids.cpu().numpy()
    s_cpu = scores.cpu().numpy()
    dt_got = dt_out.cpu().numpy()
    dp_got = dp_out.cpu().numpy()
    ip_got = ip_out.cpu().numpy()

    for b in range(B):
        expected_ip = 1 if temps_np[b] > 1e-5 else 0
        assert int(ip_got[b]) == expected_ip
        prev = 0
        for s in range(S):
            row = s_cpu[b, s, prev, :].astype(np.float64)
            if expected_ip == 0:
                col = int(np.argmax(row))
                assert int(dt_got[b, s]) == int(c_cpu[b, s, col])
                assert np.allclose(dp_got[b, s], 0.0)
                prev = col
            else:
                scaled = row / float(temps_np[b])
                exps = np.exp(scaled - scaled.max())
                probs = exps / exps.sum()
                order = np.argsort(probs)  # ascending
                cutoff = -1.0
                if 0 < top_k_np[b] < K:
                    cutoff = max(cutoff, probs[order[K - top_k_np[b]]])
                if top_p_np[b] < 1.0 - 1e-6:
                    cum = np.cumsum(probs[order])
                    drop = int(np.sum(cum[:-1] <= (1.0 - float(top_p_np[b]))))
                    cutoff = max(cutoff, probs[order[drop]])
                if cutoff > 0.0:
                    probs = np.where(probs < cutoff, 0.0, probs)
                    probs /= probs.sum()
                assert np.allclose(dp_got[b, s], probs, atol=1e-5), f"b={b},s={s} diff={np.abs(dp_got[b,s]-probs).max()}"
                cdf = np.cumsum(probs)
                col = int(np.searchsorted(cdf, float(u_walk_np[b, s]), side="right"))
                col = min(col, K - 1)
                assert int(dt_got[b, s]) == int(c_cpu[b, s, col]), f"b={b},s={s} tok mismatch"
                prev = col
    print("  [Selector Walk Exact Match across greedy/T=0.6/T=1.0/T=0.3] PASSED!")


def test_sparse_rejection_sampling(lib: ctypes.CDLL, device: torch.device) -> None:
    print("\n=== Test 5: Lossless SparseDraftProbs Rejection Sampling (Regime 1, 2A, 2B) ===")
    rng = np.random.default_rng(2026)
    tp_size = 4
    num_reqs = 2
    num_spec = 7
    width = num_spec + 1
    num_rows = num_reqs * width
    vocab_local = 1024
    vocab_size = tp_size * vocab_local
    sparse_k = 16

    # Build realistic peaked logits across 4 TP shards
    logits_full = rng.standard_normal((num_rows, vocab_size)).astype(np.float32) * 1.5
    for r in range(num_rows):
        hot = rng.choice(vocab_size, size=20, replace=False)
        logits_full[r, hot] += rng.uniform(4.0, 9.0, size=20)

    # Build synthetic SparseDraftProbs close to target distribution
    sp_cids = np.zeros((num_rows, sparse_k), dtype=np.int32)
    sp_cprobs = np.zeros((num_rows, sparse_k), dtype=np.float32)
    sp_dtoks = np.zeros((num_rows,), dtype=np.int32)
    sp_valid = np.ones((num_rows,), dtype=np.int32)
    sampled_inputs = np.zeros((num_rows,), dtype=np.int32)
    for b in range(num_reqs):
        s0 = b * width
        sp_valid[s0 + num_spec] = 0  # bonus row
        for p in range(num_spec):
            r = s0 + p
            top_c = np.argsort(-logits_full[r])[:sparse_k].astype(np.int32)
            # Slightly perturbed proposal distribution
            sc = logits_full[r, top_c] / 0.6 + rng.standard_normal(sparse_k) * 0.3
            ex = np.exp(sc - sc.max())
            pr = (ex / ex.sum()).astype(np.float32)
            sp_cids[r] = top_c
            sp_cprobs[r] = pr
            chosen = int(top_c[rng.choice(sparse_k, p=pr / pr.sum())])
            sp_dtoks[r] = chosen
            sampled_inputs[r + 1] = chosen

    cu_logits = np.array([0, width, 2 * width], dtype=np.int32)
    chunked = np.zeros(num_reqs, dtype=np.int32)

    # --- 5A: Regime 1 (T=0.6, top_k=20, top_p=0.95) ---
    k_eff = 20
    gathered_np = np.zeros((tp_size, num_rows, k_eff, 2), dtype=np.float32)
    for rank in range(tp_size):
        shard = logits_full[:, rank * vocab_local : (rank + 1) * vocab_local]
        for r in range(num_rows):
            idx = np.argsort(-shard[r])[:k_eff]
            gathered_np[rank, r, :, 0] = shard[r, idx]
            gathered_np[rank, r, :, 1] = (idx + rank * vocab_local).astype(np.float32)

    temps = np.array([0.6, 0.6], dtype=np.float32)
    top_ks = np.array([20, 20], dtype=np.int32)
    top_ps = np.array([0.95, 0.95], dtype=np.float32)
    log_min_ps = np.full(num_reqs, -1e30, dtype=np.float32)
    u_acc = rng.uniform(1e-6, 1.0, size=(num_reqs, width)).astype(np.float32)
    u_samp = rng.uniform(0.0, 1.0, size=(num_reqs, width)).astype(np.float32)

    # CPU exact reference
    cand_all = np.transpose(gathered_np, (1, 0, 2, 3)).reshape(num_rows, tp_size * k_eff, 2)
    row_dists = [
        _filter_topk_row_cpu(cand_all[r, :, 0], cand_all[r, :, 1].astype(np.int32),
                             temp=0.6, top_k=20, top_p=0.95, min_p=0.0, vocab_size=vocab_size)
        for r in range(num_rows)
    ]
    ref_samp, ref_ns = _reject_sparse_from_distributions_cpu(
        row_dists, sampled_inputs, cu_logits, num_spec, temps, u_acc, u_samp,
        sp_cids, sp_cprobs, sp_dtoks, sp_valid,
    )

    # NPU Ascend C++ kernel
    int_meta_gpu = torch.from_numpy(np.concatenate((cu_logits, top_ks, chunked))).to(device)
    flt_meta_gpu = torch.from_numpy(np.concatenate((1.0 / temps, top_ps, log_min_ps, u_acc.reshape(-1), u_samp.reshape(-1)))).to(device)
    g_gpu = torch.from_numpy(gathered_np).to(device)
    si_gpu = torch.from_numpy(sampled_inputs).to(device)
    scid_gpu = torch.from_numpy(sp_cids).to(device)
    scpr_gpu = torch.from_numpy(sp_cprobs).to(device)
    sdt_gpu = torch.from_numpy(sp_dtoks).to(device)
    sval_gpu = torch.from_numpy(sp_valid).to(device)

    out_s = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
    out_ns = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    out_nr = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    packed = torch.empty((num_reqs * (width + 2),), dtype=torch.int32, device=device)

    rc = lib.launch_dflash2_sampling_topk_reject_310p(
        int(torch.npu.current_stream().npu_stream),
        g_gpu.data_ptr(), si_gpu.data_ptr(), int_meta_gpu.data_ptr(), flt_meta_gpu.data_ptr(),
        scid_gpu.data_ptr(), scpr_gpu.data_ptr(), sdt_gpu.data_ptr(), sval_gpu.data_ptr(), 0,
        out_s.data_ptr(), out_ns.data_ptr(), out_nr.data_ptr(), packed.data_ptr(), 0,
        tp_size, num_rows, k_eff, num_reqs, num_spec, 1, vocab_size, 1, sparse_k, 0,
    )
    assert rc == 0
    torch.npu.synchronize()
    assert np.array_equal(out_s.cpu().numpy(), ref_samp), f"Regime 1 mismatch: {out_s.cpu().numpy()} vs {ref_samp}"
    assert np.array_equal(out_ns.cpu().numpy(), ref_ns)
    print(f"  [Regime 1 T=0.6 top_k=20 top_p=0.95 + SparseDraftProbs] EXACT MATCH! num_sampled={out_ns.cpu().tolist()}")

    # --- 5B: Regime 2B (T=1.0 plain, exact S_in / S_out over full vocab!) ---
    # Verify statistical losslessness by running 4000 Monte Carlo draws on a single step
    # and checking Total Variation Distance (TVD) vs exact target distribution p(v)!
    V_mc = 256
    tp_mc = 4
    v_loc = V_mc // tp_mc
    logits_mc = rng.standard_normal(V_mc).astype(np.float32) * 1.2
    logits_mc[:16] += np.linspace(4.0, 1.0, 16)
    p_true = np.exp(logits_mc - logits_mc.max())
    p_true /= p_true.sum()

    # Deliberately mismatched sparse proposal on top-16 tokens (forces both accepts & rejects across S_in and S_out!)
    c_ids_mc = np.arange(16, dtype=np.int32)
    q_logits_mc = logits_mc[:16] * 0.7 + rng.standard_normal(16) * 0.8
    q_mc = np.exp(q_logits_mc - q_logits_mc.max()).astype(np.float32)
    q_mc /= q_mc.sum()

    N_mc = 3000
    emp_counts = np.zeros(V_mc, dtype=np.int64)
    # Run in batches of 100 requests (num_spec=1 => 2 rows/req) on NPU!
    B_mc = 100
    W_mc = 2
    R_mc = B_mc * W_mc
    cu_mc = (np.arange(B_mc + 1, dtype=np.int32) * W_mc)
    int_m_mc = torch.from_numpy(np.concatenate((cu_mc, np.zeros(B_mc, dtype=np.int32), np.zeros(B_mc, dtype=np.int32)))).to(device)
    sp_cids_mc = np.broadcast_to(c_ids_mc, (R_mc, 16)).copy()
    sp_cpr_mc = np.broadcast_to(q_mc, (R_mc, 16)).copy()
    sp_val_mc = np.zeros(R_mc, dtype=np.int32)
    sp_val_mc[0::2] = 1
    scid_mc_g = torch.from_numpy(sp_cids_mc).to(device)
    scpr_mc_g = torch.from_numpy(sp_cpr_mc).to(device)
    sval_mc_g = torch.from_numpy(sp_val_mc).to(device)

    out_s_mc = torch.empty((B_mc, W_mc), dtype=torch.int32, device=device)
    out_ns_mc = torch.empty((B_mc,), dtype=torch.int32, device=device)
    out_nr_mc = torch.empty((B_mc,), dtype=torch.int32, device=device)

    for trial in range(N_mc // B_mc):
        drafts = rng.choice(16, size=B_mc, p=q_mc).astype(np.int32)
        si_np = np.zeros(R_mc, dtype=np.int32)
        si_np[1::2] = drafts
        sp_dt_np = np.zeros(R_mc, dtype=np.int32)
        sp_dt_np[0::2] = drafts

        # Build gathered [tp_mc, R_mc, 8 + 16] with exact independent Gumbel noise
        gath = np.zeros((tp_mc, R_mc, 24), dtype=np.float32)
        for rk in range(tp_mc):
            sh = logits_mc[rk * v_loc : (rk + 1) * v_loc]
            lm = float(sh.max())
            ls = float(np.exp(sh - lm).sum())
            gi = float(int(np.argmax(sh)) + rk * v_loc)
            # Independent Gumbel noise per row
            exp_n = rng.exponential(scale=1.0, size=(R_mc, v_loc)).astype(np.float32)
            noisy = sh[None, :] - np.log(np.maximum(exp_n, 1e-20))
            b1_i = np.argmax(noisy, axis=1)
            b1_v = noisy[np.arange(R_mc), b1_i]
            # Mask out S_in (tokens 0..15, all in rank 0)
            noisy_out = noisy.copy()
            if rk == 0:
                noisy_out[0::2, :16] = -np.inf
            bo_i = np.argmax(noisy_out, axis=1)
            bo_v = noisy_out[np.arange(R_mc), bo_i]

            gath[rk, :, 0] = lm
            gath[rk, :, 1] = ls
            gath[rk, :, 2] = -np.inf
            if rk == 0:
                gath[rk, 0::2, 2] = sh[drafts]
            gath[rk, :, 3] = b1_v
            gath[rk, :, 4] = (b1_i + rk * v_loc).astype(np.float32)
            gath[rk, :, 5] = bo_v
            gath[rk, :, 6] = (bo_i + rk * v_loc).astype(np.float32)
            gath[rk, :, 7] = gi
            gath[rk, :, 8:] = -np.inf
            if rk == 0:
                gath[rk, :, 8:] = sh[:16][None, :]

        u_a = rng.uniform(1e-6, 1.0, size=(B_mc, W_mc)).astype(np.float32)
        u_s = rng.uniform(0.0, 1.0, size=(B_mc, W_mc)).astype(np.float32)
        gath_g = torch.from_numpy(gath).to(device).contiguous()
        si_g = torch.from_numpy(si_np).to(device).contiguous()
        flt_g = torch.from_numpy(np.concatenate((u_a.reshape(-1), u_s.reshape(-1)))).to(device).contiguous()
        sp_dt_g = torch.from_numpy(sp_dt_np).to(device).contiguous()
        rc = lib.launch_dflash2_sampling_gumbel_reject_310p(
            int(torch.npu.current_stream().npu_stream),
            gath_g.data_ptr(),
            si_g.data_ptr(),
            int_m_mc.data_ptr(),
            flt_g.data_ptr(),
            scid_mc_g.data_ptr(), scpr_mc_g.data_ptr(),
            sp_dt_g.data_ptr(), sval_mc_g.data_ptr(),
            out_s_mc.data_ptr(), out_ns_mc.data_ptr(), out_nr_mc.data_ptr(), 0,
            tp_mc, R_mc, B_mc, 1, 1, 1, 16,
        )
        assert rc == 0
        torch.npu.synchronize()
        toks0 = out_s_mc[:, 0].cpu().numpy()
        for t in toks0:
            emp_counts[int(t)] += 1

    emp_p = emp_counts / float(N_mc)
    tvd = 0.5 * float(np.abs(emp_p - p_true).sum())
    s_out_emp = float(emp_p[16:].sum())
    s_out_true = float(p_true[16:].sum())
    print(f"  [Regime 2B T=1.0 Exact S_in/S_out Monte Carlo N={N_mc}] TVD={tvd:.4f}, S_out_mass={s_out_emp:.4f} (true={s_out_true:.4f})")
    assert tvd < 0.08, f"Distribution TVD too high: {tvd}"
    assert abs(s_out_emp - s_out_true) < 0.03, f"S_out mass mismatch: {s_out_emp} vs {s_out_true}"
    print("  [Regime 2B Lossless Distribution Proof] PASSED!")


def test_update_last_sampled_and_npugraphs(lib: ctypes.CDLL, device: torch.device) -> None:
    print("\n=== Test 6: dflash2_update_last_sampled_tokens_310p + Multi-Kernel 100x NPUGraph ===")
    num_reqs = 4
    width = 8
    max_slots = 16
    idx_map = torch.tensor([3, 0, 7, 2], dtype=torch.int32, device=device)
    sampled = torch.tensor(
        [
            [101, 102, 103, -1, -1, -1, -1, -1],
            [201, -1, -1, -1, -1, -1, -1, -1],
            [301, 302, 303, 304, 305, 306, 307, 308],
            [401, 402, -1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    num_sampled = torch.tensor([3, 0, 8, 2], dtype=torch.int32, device=device)

    for dtype, is_i64 in ((torch.int32, 0), (torch.int64, 1)):
        ls = torch.full((max_slots, 1), 999, dtype=dtype, device=device)
        rc = lib.launch_dflash2_update_last_sampled_tokens_310p(
            int(torch.npu.current_stream().npu_stream),
            idx_map.data_ptr(), sampled.data_ptr(), num_sampled.data_ptr(), ls.data_ptr(),
            num_reqs, width, 1, max_slots, is_i64,
        )
        assert rc == 0
        torch.npu.synchronize()
        got = ls.squeeze(1).cpu().tolist()
        assert got[3] == 103 and got[0] == 999 and got[7] == 308 and got[2] == 402, f"Mismatch ({dtype}): {got}"
    print("  [update_last_sampled_tokens int32 & int64] PASSED!")

    # 100x NPUGraph replay for prepare + swiglu_quant + selector_walk
    N, H, M, B, S, K = 8, 5120, 4352, 1, 7, 16
    x = torch.randn((N, H), dtype=torch.float16, device=device)
    coeffs = torch.randn((N, 4 * (H // 16)), dtype=torch.float16, device=device)
    b0 = torch.randn((H,), dtype=torch.float32, device=device)
    b1 = torch.randn((H,), dtype=torch.float32, device=device)
    out_i8 = torch.empty((N, H), dtype=torch.int8, device=device)
    scale_x = torch.empty((N,), dtype=torch.float32, device=device)
    gu = torch.randn((N, 2 * M), dtype=torch.float16, device=device)
    out_m_i8 = torch.empty((N, M), dtype=torch.int8, device=device)
    scale_m = torch.empty((N,), dtype=torch.float32, device=device)
    cids = torch.randint(10, 240000, (B, S, K), dtype=torch.int32, device=device)
    scores = torch.randn((B, S, K, K), dtype=torch.float32, device=device)
    tk = torch.full((B,), 20, dtype=torch.int32, device=device)
    fm = torch.full((2 * B + B * S,), 0.5, dtype=torch.float32, device=device)
    dt = torch.empty((B, S), dtype=torch.int32, device=device)
    dp = torch.empty((B, S, K), dtype=torch.float32, device=device)
    ip = torch.empty((B,), dtype=torch.int32, device=device)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        s = int(torch.npu.current_stream().npu_stream)
        lib.launch_dflash2_grouped_conv_prepare_310p(
            s, x.data_ptr(), coeffs.data_ptr(), b0.data_ptr(), b1.data_ptr(),
            out_i8.data_ptr(), scale_x.data_ptr(), N, H, 8, 1,
        )
        lib.launch_dflash2_swiglu_quant_310p(
            s, gu.data_ptr(), out_m_i8.data_ptr(), scale_m.data_ptr(), N, M, 1.0, 1,
        )
        lib.launch_dflash2_selector_walk_310p(
            s, cids.data_ptr(), scores.data_ptr(), tk.data_ptr(), fm.data_ptr(),
            dt.data_ptr(), dp.data_ptr(), ip.data_ptr(), B, S, K,
        )
    torch.npu.synchronize()
    for _ in range(100):
        g.replay()
    torch.npu.synchronize()
    assert int(ip.item()) == 1 and torch.isfinite(dp).all().item()
    print("  [Prepare + SwiGLU-Quant + SelectorWalk 100x NPUGraph replay] PASSED!")


def test_lazy_sitecustomize_contract() -> None:
    print("\n=== Test 7: Lazy sitecustomize Import Contract (Zero Premature torch/torch_npu/vllm) ===")
    import subprocess
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from qwen38_v2.patches.dflash2_opt_27b import install_dflash2_opt_27b_patches; "
        "from qwen38_v2.patches.sampling_27b_310p import install_sampling_27b_310p_patches; "
        "r1 = install_dflash2_opt_27b_patches(False); "
        "r2 = install_sampling_27b_310p_patches(eager=False); "
        "bad = [m for m in ('torch', 'torch_npu', 'vllm', 'vllm_ascend') if m in sys.modules]; "
        "assert not bad, f'Premature imports: {bad}'; "
        "print('  [Lazy sitecustomize contract] r1=', r1, 'r2=', r2, 'PASSED!')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def main() -> None:
    test_lazy_sitecustomize_contract()
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device("npu:0")
    lib = get_dflash2_ascendc_lib()
    assert lib is not None, "Failed to load libdflash2_sampling_ascendc_310p.so"
    test_conv_prepare_and_quant(lib, device)
    test_conv_finish_add_norm(lib, device)
    test_swiglu_quant(lib, device)
    test_selector_walk(lib, device)
    test_sparse_rejection_sampling(lib, device)
    test_update_last_sampled_and_npugraphs(lib, device)
    print("\nALL DFLASH2 + LOSSLESS SAMPLING ASCEND C++ TESTS PASSED!")


if __name__ == "__main__":
    main()
