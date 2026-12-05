#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone parity, NPUGraph stability, and microbenchmark suite for
@proj-moe optimizations on Ascend 310P3 (dav-m200 / Atlas 300I Pro):

1. (#24538) QSA merged qkv_proj + index_qk_proj W8A8 FRACTAL_NZ + zero-copy strided split/norm/RoPE
2. (#24540) GDN merged in_proj_qkvz + in_proj_ba W8A8 FRACTAL_NZ + zero-copy strided ba + 64-step rollout accuracy
3. (MoE shared_expert) Fused Ascend C++ Cube W8A8 (2-kernel) vs legacy W8A8 vs #23864 aux-stream overlap
4. (#23602) QSA indexer generalized multi-req grouped MTP shared K-load (B=1..8, seq_lens 512..32768)
5. (#22538) HC row-level block_output + norm-weight reuse (bit-exact parity & latency, rows=8..4096)
6. (#23814) PLE host-RAM lookup skip ~owned rows (bit-exact parity & Kunpeng-920 CPU latency)
"""

from __future__ import annotations

import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from vllm_ascend.utils import maybe_trans_nz

torch_npu.npu.set_compile_mode(jit_compile=False)

_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (
    os.path.normpath(os.path.join(_HERE, "..", "patches")),
    "/home/models/qwen4_work/patches",
):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import hc_310p  # noqa: E402
import moe_gdn_310p  # noqa: E402
import ple_310p  # noqa: E402
import qsa_310p  # noqa: E402

DEVICE = torch.device("npu:0")


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def quantize_w8a8_nz_t(w_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        w_f32 = w_fp16.float()
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float32).squeeze(1).contiguous()
        w_i8 = torch.round(w_f32 / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        w_nz = maybe_trans_nz(w_i8)
        w_nz_t = w_nz.transpose(0, 1)
    return w_nz_t, scale


def bench_graph(fn, iters: int = 80, warmup: int = 10) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_eager(fn, iters: int = 10, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


# ===========================================================================
# 1. (#24538) QSA Merged qkv_proj + index_qk_proj W8A8 + Strided Split/Norm/RoPE
# ===========================================================================
def test_1_qsa_merge_proj() -> None:
    print("\n=== Test 1: (#24538) QSA Merged qkv_proj + index_qk_proj W8A8 FRACTAL_NZ ===")
    torch.manual_seed(101)
    H, qkv_out, idx_out = 2048, 2560, 640

    # 1a. Verify FRACTAL_NZ INT8 unpack roundtrip is bitwise exact
    w_orig_fp16 = (torch.randn(qkv_out, H, device=DEVICE, dtype=torch.float16) * 0.04)
    w_qkv_nz_t, s_qkv = quantize_w8a8_nz_t(w_orig_fp16)
    w_i8_ref = torch.round(w_orig_fp16.float() / s_qkv.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    w_i8_unpacked = torch_npu.npu_format_cast(w_qkv_nz_t.transpose(0, 1), 2).contiguous()
    assert torch.equal(w_i8_unpacked, w_i8_ref), "INT8 FRACTAL_NZ unpack mismatch!"
    print("  [PASS] INT8 FRACTAL_NZ unpack roundtrip bit-exact")

    # 1b. Verify merge_qsa_qkv_indexer_w8a8_310p + strided split/norm/RoPE + indexer top-512 overlap
    w_idx_fp16 = (torch.randn(idx_out, H, device=DEVICE, dtype=torch.float16) * 0.04)
    w_idx_fp16_nz = maybe_trans_nz(w_idx_fp16)

    class _DummyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv_proj = torch.nn.Module()
            self.qkv_proj.weight = torch.nn.Parameter(w_qkv_nz_t.clone(), requires_grad=False)
            self.qkv_proj.register_buffer("_w8a8_310p_scale", s_qkv.clone())
            self.qkv_proj.bias = None
            self.indexer = torch.nn.Module()
            self.indexer.index_qk_proj = torch.nn.Module()
            self.indexer.index_qk_proj.weight = torch.nn.Parameter(w_idx_fp16.clone(), requires_grad=False)
            self.indexer.index_qk_proj.bias = None

    dummy = _DummyMod()
    ok = qsa_310p.merge_qsa_qkv_indexer_w8a8_310p(dummy)
    assert ok and dummy._qwen4_merged_qkv_idx_active
    assert dummy.indexer._qwen4_preprojected_idx_dim == idx_out

    q_w = torch.randn(256, device=DEVICE, dtype=torch.float16) * 0.1
    k_w = torch.randn(256, device=DEVICE, dtype=torch.float16) * 0.1
    iq_w = torch.randn(128, device=DEVICE, dtype=torch.float16) * 0.1
    cs = torch.randn(4096, 64, device=DEVICE, dtype=torch.float16)
    k_comp_keys = torch.randn(2048, 128, device=DEVICE, dtype=torch.float16) * 0.2

    for T in (1, 4, 16, 32):
        x = torch.randn(T, H, device=DEVICE, dtype=torch.float16) * 0.5
        pos = torch.arange(T, device=DEVICE, dtype=torch.int64) + 100

        # FP16 reference
        qkv_fp16 = F.linear(x, w_orig_fp16)
        idx_fp16 = F.linear(x, w_idx_fp16)
        q_ref, k_ref, v_ref, g_ref = qsa_310p._qsa_split_qkv_norm_rope_impl(
            qkv_fp16, q_w, k_w, cs, pos, 4, 1, 256, 64, 1e-6, 1e-6, []
        )
        iq_ref = qsa_310p.qsa_rmsnorm_mrope_310p(idx_fp16[:, :512].reshape(T, 4, 128), iq_w, cs, 1e-6, [], 64, pos)

        # Merged W8A8 + zero-copy strided kernels
        merged = qsa_310p._qsa_w8a8_linear_impl(x, dummy._qwen4_merged_qkv_idx_w, dummy._qwen4_merged_qkv_idx_scale)
        qkv_m = merged[:, :qkv_out]
        idx_m = merged[:, qkv_out:]
        assert not qkv_m.is_contiguous() if T > 1 else True
        q_m, k_m, v_m, g_m = qsa_310p._qsa_split_qkv_norm_rope_impl(
            qkv_m, q_w, k_w, cs, pos, 4, 1, 256, 64, 1e-6, 1e-6, []
        )
        # Check strided vs contiguous bit-exactness
        q_mc, k_mc, v_mc, g_mc = qsa_310p._qsa_split_qkv_norm_rope_impl(
            qkv_m.contiguous(), q_w, k_w, cs, pos, 4, 1, 256, 64, 1e-6, 1e-6, []
        )
        assert torch.equal(q_m, q_mc) and torch.equal(k_m, k_mc) and torch.equal(v_m, v_mc) and torch.equal(g_m, g_mc)

        iq_m = qsa_310p.qsa_rmsnorm_mrope_310p(idx_m[:, :512].view(T, 4, 128), iq_w, cs, 1e-6, [], 64, pos)
        iq_mc = qsa_310p.qsa_rmsnorm_mrope_310p(idx_m[:, :512].contiguous().view(T, 4, 128), iq_w, cs, 1e-6, [], 64, pos)
        assert torch.equal(iq_m, iq_mc), "Strided qsa_rmsnorm_rope mismatch vs contiguous!"

        c_q = cos_sim(q_m, q_ref)
        c_k = cos_sim(k_m, k_ref)
        c_v = cos_sim(v_m, v_ref)
        c_iq = cos_sim(iq_m, iq_ref)
        # Indexer top-512 overlap (ReLU(q @ k^T) summed across 4 heads)
        s_ref = F.relu(torch.einsum("thd,nd->thn", iq_ref.float(), k_comp_keys.float())).sum(dim=1)
        s_m = F.relu(torch.einsum("thd,nd->thn", iq_m.float(), k_comp_keys.float())).sum(dim=1)
        top_ref = s_ref.topk(512, dim=-1).indices
        top_m = s_m.topk(512, dim=-1).indices
        overlaps = [len(set(top_ref[t].tolist()) & set(top_m[t].tolist())) / 512.0 for t in range(T)]
        min_ov = min(overlaps)
        assert c_q >= 0.999 and c_k >= 0.999 and c_v >= 0.999 and c_iq >= 0.998, (c_q, c_k, c_v, c_iq)
        assert min_ov >= 0.985, f"T={T} indexer top-512 overlap too low: {min_ov}"
        print(f"  [PASS] T={T:2d}: cos(Q/K/V/idxQ)=({c_q:.5f}/{c_k:.5f}/{c_v:.5f}/{c_iq:.5f}) top512_overlap={min_ov:.4f}")

    # 1c. 10-layer cold-L2 NPUGraph microbenchmark
    n_layers = 10
    qkv_ws = [quantize_w8a8_nz_t(torch.randn(qkv_out, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_layers)]
    idx_ws_fp16 = [maybe_trans_nz(torch.randn(idx_out, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_layers)]
    merged_ws = [quantize_w8a8_nz_t(torch.randn(qkv_out + idx_out, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_layers)]
    for T in (1, 4, 16, 32):
        x = torch.randn(T, H, device=DEVICE, dtype=torch.float16)

        def run_sep():
            for i in range(n_layers):
                qsa_310p._qsa_w8a8_linear_impl(x, qkv_ws[i][0], qkv_ws[i][1])
                F.linear(x, idx_ws_fp16[i])

        def run_merged():
            for i in range(n_layers):
                qsa_310p._qsa_w8a8_linear_impl(x, merged_ws[i][0], merged_ws[i][1])

        t_sep = bench_graph(run_sep)
        t_mrg = bench_graph(run_merged)
        print(f"  [BENCH 10-layer QSA proj T={T:2d}] sep(W8A8+FP16)={t_sep:.3f}ms -> merged(W8A8)={t_mrg:.3f}ms (delta={t_sep-t_mrg:+.3f}ms, {t_sep/t_mrg:.2f}x)")


# ===========================================================================
# 2. (#24540) GDN Merged in_proj_qkvz + in_proj_ba W8A8 + Recurrent Rollout Check
# ===========================================================================
def test_2_gdn_merge_ba() -> None:
    print("\n=== Test 2: (#24540) GDN Merged in_proj_qkvz + in_proj_ba W8A8 FRACTAL_NZ ===")
    torch.manual_seed(202)
    H, qkvz_out, ba_out = 2048, 3072, 16
    Hk, Hv, D = 4, 8, 128

    w_qkvz_fp16 = torch.randn(qkvz_out, H, device=DEVICE, dtype=torch.float16) * 0.04
    w_ba_fp16 = torch.randn(ba_out, H, device=DEVICE, dtype=torch.float16) * 0.04
    w_qkvz_nz_t, s_qkvz = quantize_w8a8_nz_t(w_qkvz_fp16)

    class _DummyGDN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gqa_interleaved_layout = False
            self.in_proj_qkvz = torch.nn.Module()
            self.in_proj_qkvz.weight = torch.nn.Parameter(w_qkvz_nz_t.clone(), requires_grad=False)
            self.in_proj_qkvz.register_buffer("_w8a8_310p_scale", s_qkvz.clone())
            self.in_proj_qkvz.bias = None
            self.in_proj_ba = torch.nn.Module()
            self.in_proj_ba.weight = torch.nn.Parameter(w_ba_fp16.clone(), requires_grad=False)
            self.in_proj_ba.bias = None

    gdn = _DummyGDN()
    assert moe_gdn_310p.merge_gdn_qkvz_ba_w8a8_310p(gdn)

    # 2a. Verify zero-copy strided ba in gdn_post_conv_prep_ascendc is bit-exact!
    neg_exp_a = (-torch.exp(torch.randn(Hv, device=DEVICE, dtype=torch.float32) * 0.5 - 1.0)).contiguous()
    dt_bias = torch.randn(Hv, device=DEVICE, dtype=torch.float32) * 0.5
    for T in (1, 4, 16):
        x = torch.randn(T, H, device=DEVICE, dtype=torch.float16) * 0.5
        qkvz_ba = moe_gdn_310p._gdn_w8a8_linear_impl(x, gdn._qwen4_merged_qkvz_ba_w, gdn._qwen4_merged_qkvz_ba_scale)
        mq = qkvz_ba[:, :2048].contiguous()
        ba_strided = qkvz_ba[:, 3072:3088]
        b_s, a_s = ba_strided.chunk(2, dim=-1)
        ba_pack, ba_stride = moe_gdn_310p._pack_ba_zero_copy(b_s, a_s)
        assert (ba_stride == 3088) if T > 1 else True
        q1, k1, v1, g1, beta1 = moe_gdn_310p.gdn_post_conv_prep_ascendc(
            mq, ba_pack, neg_exp_a, dt_bias, Hk, Hv, D, ba_row_stride=ba_stride
        )
        q2, k2, v2, g2, beta2 = moe_gdn_310p.gdn_post_conv_prep_ascendc(
            mq, ba_strided.contiguous(), neg_exp_a, dt_bias, Hk, Hv, D, ba_row_stride=0
        )
        assert torch.equal(g1, g2) and torch.equal(beta1, beta2) and torch.equal(q1, q2)

        # Precision check vs FP16 in_proj_ba
        ba_ref = F.linear(x, w_ba_fp16)
        b_ref, a_ref = ba_ref.chunk(2, dim=-1)
        _, _, _, g_ref, beta_ref = moe_gdn_310p.gdn_post_conv_prep_ascendc(
            mq, ba_ref.contiguous(), neg_exp_a, dt_bias, Hk, Hv, D, ba_row_stride=0
        )
        print(
            f"  [PASS] T={T:2d}: cos(ba)={cos_sim(ba_strided, ba_ref):.5f} "
            f"max|g-g_ref|={float((g1-g_ref).abs().max()):.5f} cos(beta)={cos_sim(beta1, beta_ref):.5f}"
        )

    # 2b. 64-step recurrent delta-rule rollout accuracy check (FP16 ba vs W8A8 ba)
    steps = 64
    x_seq = torch.randn(steps, H, device=DEVICE, dtype=torch.float16) * 0.5
    qkvz_ba_seq = moe_gdn_310p._gdn_w8a8_linear_impl(x_seq, gdn._qwen4_merged_qkvz_ba_w, gdn._qwen4_merged_qkvz_ba_scale)
    mq_seq = qkvz_ba_seq[:, :2048].contiguous()
    ba_ref_seq = F.linear(x_seq, w_ba_fp16)
    ba_q_seq = qkvz_ba_seq[:, 3072:3088].contiguous()
    q_r, k_r, v_r, g_r, beta_r = moe_gdn_310p.gdn_post_conv_prep_ascendc(mq_seq, ba_ref_seq, neg_exp_a, dt_bias, Hk, Hv, D)
    _, _, _, g_q, beta_q = moe_gdn_310p.gdn_post_conv_prep_ascendc(mq_seq, ba_q_seq, neg_exp_a, dt_bias, Hk, Hv, D)
    # Simulate recurrent state S[Hv, D, D] in FP32
    s_ref = torch.zeros(Hv, D, D, device=DEVICE, dtype=torch.float32)
    s_q = torch.zeros(Hv, D, D, device=DEVICE, dtype=torch.float32)
    outs_ref, outs_q = [], []
    scale = D ** -0.5
    for t in range(steps):
        qt = q_r[t].float().repeat_interleave(Hv // Hk, dim=0) * scale  # [Hv, D]
        kt = k_r[t].float().repeat_interleave(Hv // Hk, dim=0)
        vt = v_r[t].float()
        for st, gt, bt, outs in ((s_ref, g_r[t], beta_r[t].float(), outs_ref), (s_q, g_q[t], beta_q[t].float(), outs_q)):
            st.mul_(torch.exp(gt).view(Hv, 1, 1))
            kv = torch.einsum("hdk,hk->hd", st, kt)
            delta = (vt - kv) * bt.view(Hv, 1)
            st.add_(torch.einsum("hd,hk->hdk", delta, kt))
            outs.append(torch.einsum("hdk,hk->hd", st, qt))
    o_ref = torch.stack(outs_ref)
    o_q = torch.stack(outs_q)
    c_roll = cos_sim(o_q, o_ref)
    c_last = cos_sim(o_q[-1], o_ref[-1])
    print(f"  [CHECK] 64-step GDN recurrent rollout (W8A8 ba vs FP16 ba): cos_all={c_roll:.6f} cos_step64={c_last:.6f}")

    # 2c. 30-layer cold-L2 NPUGraph microbenchmark (10 distinct weight sets cycled 3x = 30 layers)
    n_uniq = 10
    qkvz_ws = [quantize_w8a8_nz_t(torch.randn(qkvz_out, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_uniq)]
    ba_ws_fp16 = [maybe_trans_nz(torch.randn(ba_out, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_uniq)]
    mrg_ws = [quantize_w8a8_nz_t(torch.randn(qkvz_out + ba_out, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_uniq)]
    for T in (1, 4, 16, 32):
        x = torch.randn(T, H, device=DEVICE, dtype=torch.float16)

        def run_sep():
            for i in range(30):
                j = i % n_uniq
                moe_gdn_310p._gdn_w8a8_linear_impl(x, qkvz_ws[j][0], qkvz_ws[j][1])
                F.linear(x, ba_ws_fp16[j])

        def run_merged():
            for i in range(30):
                j = i % n_uniq
                moe_gdn_310p._gdn_w8a8_linear_impl(x, mrg_ws[j][0], mrg_ws[j][1])

        t_sep = bench_graph(run_sep)
        t_mrg = bench_graph(run_merged)
        print(f"  [BENCH 30-layer GDN proj T={T:2d}] sep(W8A8+FP16)={t_sep:.3f}ms -> merged(W8A8)={t_mrg:.3f}ms (delta={t_sep-t_mrg:+.3f}ms, {t_sep/t_mrg:.2f}x)")


# ===========================================================================
# 3. (MoE shared_expert) Fused Cube W8A8 vs Legacy W8A8 vs #23864 Aux-Stream
# ===========================================================================
def test_3_moe_shared_expert() -> None:
    print("\n=== Test 3: MoE shared_expert Fused Cube W8A8 vs Legacy vs #23864 Aux-Stream ===")
    torch.manual_seed(303)
    H, I, K = 2048, 128, 8

    w_gu_fp16 = torch.randn(2 * I, H, device=DEVICE, dtype=torch.float16) * 0.04
    w_dn_fp16 = torch.randn(H, I, device=DEVICE, dtype=torch.float16) * 0.04
    w_gu_nz_t, s_gu = quantize_w8a8_nz_t(w_gu_fp16)
    w_dn_nz_t, s_dn = quantize_w8a8_nz_t(w_dn_fp16)
    w_gate = (torch.randn(H, device=DEVICE, dtype=torch.float16) * 0.04).contiguous()

    # 3a. Accuracy parity across T = 1, 2, 4, 8, 16, 17, 32 (with & without shared_gate)
    for use_gate in (True, False):
        for T in (1, 2, 4, 8, 16, 17, 32):
            x = torch.randn(T, H, device=DEVICE, dtype=torch.float16) * 0.5
            gmm2 = torch.randn(T * K, H, device=DEVICE, dtype=torch.float16) * 0.3
            perm = torch.randperm(T * K, device=DEVICE, dtype=torch.int32)
            tw = F.softmax(torch.randn(T, K, device=DEVICE, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()

            # FP16 reference
            gu_r = F.linear(x.float(), w_gu_fp16.float())
            act_r = F.silu(gu_r[:, :I]) * gu_r[:, I:]
            dn_r = F.linear(act_r, w_dn_fp16.float())
            if use_gate:
                gs = torch.sigmoid((x.float() * w_gate.float()).sum(dim=-1, keepdim=True))
                dn_r = dn_r * gs
            routed_r = (gmm2.float()[perm.long()].view(T, K, H) * tw.float().unsqueeze(-1)).sum(dim=1)
            ref = (routed_r + dn_r).to(torch.float16)

            # Legacy W8A8 (npu_quant_matmul + npu_swiglu + moe_unpermute_shared_add)
            sh_gu = moe_gdn_310p._gdn_w8a8_linear_impl(x, w_gu_nz_t, s_gu)
            sh_act = torch_npu.npu_swiglu(sh_gu)
            sh_dn = moe_gdn_310p._gdn_w8a8_linear_impl(sh_act, w_dn_nz_t, s_dn)
            out_leg = moe_gdn_310p.moe_unpermute_shared_add_ascendc(
                gmm2, perm, tw, sh_dn, x if use_gate else None, w_gate if use_gate else None
            )

            # Our 2-kernel Fused Cube W8A8
            out_cube = moe_gdn_310p.moe_shared_w8a8_cube_unpermute_add_ascendc(
                x, w_gu_nz_t, s_gu, w_dn_nz_t, s_dn, gmm2, perm, tw, w_gate if use_gate else None
            )

            c_fp16 = cos_sim(out_cube, ref)
            c_leg = cos_sim(out_cube, out_leg)
            max_diff = float((out_cube.float() - out_leg.float()).abs().max())
            assert c_fp16 >= 0.9995 and c_leg >= 0.9998, (use_gate, T, c_fp16, c_leg, max_diff)
        print(f"  [PASS] Fused Cube W8A8 shared_expert (gate={use_gate}) T=1..32: cos_vs_fp16={c_fp16:.6f} cos_vs_legacy={c_leg:.6f} max_diff={max_diff:.5f}")

    # 3b. NPUGraph capture + 50x replay parity
    T = 16
    x = torch.randn(T, H, device=DEVICE, dtype=torch.float16) * 0.5
    gmm2 = torch.randn(T * K, H, device=DEVICE, dtype=torch.float16) * 0.3
    perm = torch.randperm(T * K, device=DEVICE, dtype=torch.int32)
    tw = F.softmax(torch.randn(T, K, device=DEVICE, dtype=torch.float32), dim=-1).to(torch.float16).contiguous()
    out_eager = moe_gdn_310p.moe_shared_w8a8_cube_unpermute_add_ascendc(
        x, w_gu_nz_t, s_gu, w_dn_nz_t, s_dn, gmm2, perm, tw, w_gate
    )
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_g = moe_gdn_310p.moe_shared_w8a8_cube_unpermute_add_ascendc(
            x, w_gu_nz_t, s_gu, w_dn_nz_t, s_dn, gmm2, perm, tw, w_gate
        )
    for _ in range(50):
        g.replay()
    torch.npu.synchronize()
    assert torch.equal(out_g, out_eager), "NPUGraph replay mismatch!"
    print("  [PASS] Fused Cube W8A8 shared_expert NPUGraph 50x replay bit-exact")

    # 3c. 40-layer Cold-L2 NPUGraph Head-to-Head Benchmark:
    #     (A) Legacy shared_expert alone vs (C) Fused Cube W8A8 shared_expert alone
    #     AND Full MoE (routed GMM1+SwiGLU+GMM2 + shared_expert):
    #     (A_full) Legacy sequential vs (B_full) #23864 Aux-stream overlap vs (C_full) Fused Cube sequential
    n_layers = 40
    gu_ws = [quantize_w8a8_nz_t(torch.randn(2 * I, H, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_layers)]
    dn_ws = [quantize_w8a8_nz_t(torch.randn(H, I, device=DEVICE, dtype=torch.float16) * 0.04) for _ in range(n_layers)]
    w_gates = [(torch.randn(H, device=DEVICE, dtype=torch.float16) * 0.04).contiguous() for _ in range(n_layers)]

    # Routed dummy W8A8 GMM weights in FRACTAL_NZ (G, K/32, N/16, 16, 32)
    E = 256
    w13_r = maybe_trans_nz(torch.randint(-127, 127, (E, 2 * I, H), device=DEVICE, dtype=torch.int8))
    w13_s = (torch.randn(E, 2 * I, device=DEVICE, dtype=torch.float32).abs() * 0.01 + 1e-4).contiguous()
    w2_r = maybe_trans_nz(torch.randint(-127, 127, (E, H, I), device=DEVICE, dtype=torch.int8))
    w2_s = (torch.randn(E, H, device=DEVICE, dtype=torch.float32).abs() * 0.01 + 1e-4).contiguous()
    aux_stream = torch.npu.Stream(device=DEVICE)

    for T in (1, 2, 4, 8, 16, 32):
        x = torch.randn(T, H, device=DEVICE, dtype=torch.float16) * 0.5
        logits = torch.randn(T, E, device=DEVICE, dtype=torch.float16)
        sx, er, gl, tw = moe_gdn_310p.moe_routing_fused_ascendc(x, logits, K, True, 1.0)
        gmm2_stub = torch.randn(T * K, H, device=DEVICE, dtype=torch.float16) * 0.3

        def sh_legacy_40():
            for i in range(n_layers):
                gu = moe_gdn_310p._gdn_w8a8_linear_impl(x, gu_ws[i][0], gu_ws[i][1])
                act = torch_npu.npu_swiglu(gu)
                dn = moe_gdn_310p._gdn_w8a8_linear_impl(act, dn_ws[i][0], dn_ws[i][1])
                moe_gdn_310p.moe_unpermute_shared_add_ascendc(gmm2_stub, er, tw, dn, x, w_gates[i])

        def sh_cube_40():
            for i in range(n_layers):
                moe_gdn_310p.moe_shared_w8a8_cube_unpermute_add_ascendc(
                    x, gu_ws[i][0], gu_ws[i][1], dn_ws[i][0], dn_ws[i][1], gmm2_stub, er, tw, w_gates[i]
                )

        t_sh_leg = bench_graph(sh_legacy_40, iters=50)
        t_sh_cube = bench_graph(sh_cube_40, iters=50)
        print(
            f"  [BENCH 40-layer shared+unperm T={T:2d}] legacy={t_sh_leg:.3f}ms -> "
            f"cube_w8a8={t_sh_cube:.3f}ms (delta={t_sh_leg - t_sh_cube:+.3f}ms, {t_sh_leg / t_sh_cube:.2f}x)"
        )

        # Full MoE (routed + shared) comparison: 10 layers scaled x4 to keep capture fast
        def full_legacy_10():
            out = None
            for i in range(10):
                s_x, e_r, g_l, t_w = moe_gdn_310p.moe_routing_fused_ascendc(x, logits, K, True, 1.0)
                h1 = torch_npu.npu_quant_grouped_matmul_dequant(x=s_x, quantized_weight=w13_r, weight_scale=w13_s, group_list=g_l, quant_mode="pertoken")
                h1 = torch_npu.npu_swiglu(h1)
                h2 = torch_npu.npu_quant_grouped_matmul_dequant(x=h1, quantized_weight=w2_r, weight_scale=w2_s, group_list=g_l, quant_mode="pertoken")
                gu = moe_gdn_310p._gdn_w8a8_linear_impl(x, gu_ws[i][0], gu_ws[i][1])
                act = torch_npu.npu_swiglu(gu)
                dn = moe_gdn_310p._gdn_w8a8_linear_impl(act, dn_ws[i][0], dn_ws[i][1])
                out = moe_gdn_310p.moe_unpermute_shared_add_ascendc(h2, e_r, t_w, dn, x, w_gates[i])
            return out

        def full_aux_overlap_10():
            main_s = torch.npu.current_stream()
            out = None
            for i in range(10):
                ev_start = torch.npu.Event()
                ev_done = torch.npu.Event()
                ev_start.record(main_s)
                with torch.npu.stream(aux_stream):
                    aux_stream.wait_event(ev_start)
                    gu = moe_gdn_310p._gdn_w8a8_linear_impl(x, gu_ws[i][0], gu_ws[i][1])
                    act = torch_npu.npu_swiglu(gu)
                    dn = moe_gdn_310p._gdn_w8a8_linear_impl(act, dn_ws[i][0], dn_ws[i][1])
                    ev_done.record(aux_stream)
                s_x, e_r, g_l, t_w = moe_gdn_310p.moe_routing_fused_ascendc(x, logits, K, True, 1.0)
                h1 = torch_npu.npu_quant_grouped_matmul_dequant(x=s_x, quantized_weight=w13_r, weight_scale=w13_s, group_list=g_l, quant_mode="pertoken")
                h1 = torch_npu.npu_swiglu(h1)
                h2 = torch_npu.npu_quant_grouped_matmul_dequant(x=h1, quantized_weight=w2_r, weight_scale=w2_s, group_list=g_l, quant_mode="pertoken")
                main_s.wait_event(ev_done)
                out = moe_gdn_310p.moe_unpermute_shared_add_ascendc(h2, e_r, t_w, dn, x, w_gates[i])
            return out

        def full_cube_10():
            out = None
            for i in range(10):
                s_x, e_r, g_l, t_w = moe_gdn_310p.moe_routing_fused_ascendc(x, logits, K, True, 1.0)
                h1 = torch_npu.npu_quant_grouped_matmul_dequant(x=s_x, quantized_weight=w13_r, weight_scale=w13_s, group_list=g_l, quant_mode="pertoken")
                h1 = torch_npu.npu_swiglu(h1)
                h2 = torch_npu.npu_quant_grouped_matmul_dequant(x=h1, quantized_weight=w2_r, weight_scale=w2_s, group_list=g_l, quant_mode="pertoken")
                out = moe_gdn_310p.moe_shared_w8a8_cube_unpermute_add_ascendc(
                    x, gu_ws[i][0], gu_ws[i][1], dn_ws[i][0], dn_ws[i][1], h2, e_r, t_w, w_gates[i]
                )
            return out

        def full_cube_aux_hybrid_10():
            main_s = torch.npu.current_stream()
            out = None
            for i in range(10):
                ev_start = torch.npu.Event()
                ev_done = torch.npu.Event()
                ev_start.record(main_s)
                with torch.npu.stream(aux_stream):
                    aux_stream.wait_event(ev_start)
                    act_buf = moe_gdn_310p.moe_shared_gate_up_silu_w8a8_cube_ascendc(x, gu_ws[i][0], gu_ws[i][1])
                    ev_done.record(aux_stream)
                s_x, e_r, g_l, t_w = moe_gdn_310p.moe_routing_fused_ascendc(x, logits, K, True, 1.0)
                h1 = torch_npu.npu_quant_grouped_matmul_dequant(x=s_x, quantized_weight=w13_r, weight_scale=w13_s, group_list=g_l, quant_mode="pertoken")
                h1 = torch_npu.npu_swiglu(h1)
                h2 = torch_npu.npu_quant_grouped_matmul_dequant(x=h1, quantized_weight=w2_r, weight_scale=w2_s, group_list=g_l, quant_mode="pertoken")
                main_s.wait_event(ev_done)
                out = moe_gdn_310p.moe_shared_down_unpermute_add_w8a8_cube_ascendc(
                    act_buf, dn_ws[i][0], dn_ws[i][1], h2, e_r, t_w, x, w_gates[i]
                )
            return out

        # Quick parity check between legacy, #23864_aux, and cube_aux_hybrid
        o_leg = full_legacy_10()
        o_aux = full_aux_overlap_10()
        o_hyb = full_cube_aux_hybrid_10()
        torch.npu.synchronize()
        assert torch.equal(o_leg, o_aux), f"#23864_aux mismatch vs legacy at T={T}"
        c_hyb = cos_sim(o_leg, o_hyb)
        assert c_hyb > 0.9999, f"cube_aux_hybrid cos={c_hyb:.6f} at T={T}"

        t_fl = bench_graph(full_legacy_10, iters=30) * 4.0
        t_fa = bench_graph(full_aux_overlap_10, iters=30) * 4.0
        t_fc = bench_graph(full_cube_10, iters=30) * 4.0
        t_fh = bench_graph(full_cube_aux_hybrid_10, iters=30) * 4.0
        print(
            f"  [BENCH 40-layer FULL MoE T={T:2d}] legacy={t_fl:.2f}ms | "
            f"#23864_aux={t_fa:.2f}ms ({t_fl-t_fa:+.2f}ms) | cube_seq={t_fc:.2f}ms ({t_fl-t_fc:+.2f}ms) | "
            f"cube_aux={t_fh:.2f}ms ({t_fl-t_fh:+.2f}ms)"
        )


# ===========================================================================
# 4. (#23602) QSA Indexer Generalized Multi-Req Grouped MTP Shared K-Load
# ===========================================================================
def test_4_qsa_indexer_grouped_k() -> None:
    print("\n=== Test 4: (#23602) QSA Indexer Generalized Multi-Req Grouped MTP Shared K-Load ===")
    torch.manual_seed(404)
    page_size = 32  # 128 tokens / 4
    num_heads = 4
    head_dim = 128
    max_pages = 256  # up to 32768 tokens (8192 compressed blocks)
    num_pages = 300
    ck = (torch.randn(num_pages, page_size, 1, head_dim, device=DEVICE, dtype=torch.float16) * 0.25).contiguous()

    def _run_case(req_seq_lens: list[int], k_per_req: int, pad_rows: int = 0) -> None:
        num_reqs = len(req_seq_lens)
        rows = num_reqs * k_per_req + pad_rows
        bt = torch.zeros((num_reqs, max_pages), device=DEVICE, dtype=torch.int32)
        for r_i, sl in enumerate(req_seq_lens):
            n_p = min(max_pages, (sl // 4 + page_size - 1) // page_size + 1)
            bt[r_i, :n_p] = torch.randint(0, num_pages, (n_p,), device=DEVICE, dtype=torch.int32)
        t2r_list, lpos_list = [], []
        for r_i, sl in enumerate(req_seq_lens):
            for k in range(k_per_req):
                t2r_list.append(r_i)
                lpos_list.append(max(0, sl - k_per_req + k))
        for _ in range(pad_rows):
            t2r_list.append(-1)
            lpos_list.append(0)
        t2r = torch.tensor(t2r_list, device=DEVICE, dtype=torch.int32)
        lpos = torch.tensor(lpos_list, device=DEVICE, dtype=torch.int64)
        sl_t = torch.tensor(req_seq_lens, device=DEVICE, dtype=torch.int32)
        q = (torch.randn(rows, num_heads, head_dim, device=DEVICE, dtype=torch.float16) * 0.25).contiguous()
        meta = types.SimpleNamespace(
            seq_lens=sl_t,
            block_table=bt,
            token_to_req=t2r,
            logical_positions=lpos,
            num_prefills=0,
            max_query_len=k_per_req,
            max_seq_len=max(req_seq_lens),
            query_start_loc=None,
        )

        os.environ["QWEN4_QSA_IDX_GROUPED_K"] = "0"
        out_old = qsa_310p.qsa_select_paged_tokens_310p(q, ck, meta, 2048, 4)
        os.environ["QWEN4_QSA_IDX_GROUPED_K"] = "1"
        out_new = qsa_310p.qsa_select_paged_tokens_310p(q, ck, meta, 2048, 4)
        torch.npu.synchronize()

        for r in range(rows):
            # Tails and padding must be bit-exact
            assert torch.equal(out_old[r, 512:], out_new[r, 512:]), f"Tail mismatch row {r}"
            # Top-512 sets must match (exact same scores & hardware sort!)
            s_old = set(out_old[r, :512].tolist())
            s_new = set(out_new[r, :512].tolist())
            diff = len(s_old ^ s_new)
            assert diff == 0, f"Top-512 set mismatch row {r} (diff={diff}, req={t2r_list[r]})"

    # Parity across B=1, 2, 3, 4, 8, mixed short+long, and padded rows
    _run_case([4096], 4)
    _run_case([512, 8192], 4)
    _run_case([4096, 6144, 12288], 4)
    _run_case([512, 2048, 4096, 8192], 4)
    _run_case([16384, 16384, 16384, 16384], 4)
    _run_case([4096, 8192, 16384, 32768], 4)
    _run_case([8192, 4096], 4, pad_rows=8)  # mixed valid + padded rows in 16-row graph bucket!
    _run_case([4096] * 8, 4)  # B=8 MTP -> rows=32, splitsPerGroup=1!
    print("  [PASS] Exact Top-512 + tails parity across B=1,2,3,4,8 + mixed short/long + padded rows (512..32768)")

    # 10-layer NPUGraph benchmark at B=4 MTP (rows=16) across seq_lens!
    for sl in (2048, 4096, 8192, 16384, 32768):
        num_reqs, k_per_req = 4, 4
        rows = 16
        bt = torch.randint(0, num_pages, (num_reqs, max_pages), device=DEVICE, dtype=torch.int32)
        t2r = torch.tensor([r for r in range(4) for _ in range(4)], device=DEVICE, dtype=torch.int32)
        lpos = torch.tensor([sl - 4 + k for _ in range(4) for k in range(4)], device=DEVICE, dtype=torch.int64)
        sl_t = torch.full((4,), sl, device=DEVICE, dtype=torch.int32)
        q = torch.randn(rows, num_heads, head_dim, device=DEVICE, dtype=torch.float16) * 0.25
        out = torch.empty((rows, 2051), device=DEVICE, dtype=torch.int32)
        meta = types.SimpleNamespace(
            seq_lens=sl_t, block_table=bt, token_to_req=t2r, logical_positions=lpos,
            num_prefills=0, max_query_len=4, max_seq_len=sl, query_start_loc=None,
        )

        os.environ["QWEN4_QSA_IDX_GROUPED_K"] = "0"
        t_old = bench_graph(lambda: [qsa_310p.qsa_select_paged_tokens_310p(q, ck, meta, 2048, 4, out=out) for _ in range(10)], iters=40)
        os.environ["QWEN4_QSA_IDX_GROUPED_K"] = "1"
        t_new = bench_graph(lambda: [qsa_310p.qsa_select_paged_tokens_310p(q, ck, meta, 2048, 4, out=out) for _ in range(10)], iters=40)
        print(f"  [BENCH 10-layer QSA idx B=4(r=16) seq={sl:5d}] old={t_old:.3f}ms -> grouped_K={t_new:.3f}ms (delta={t_old-t_new:+.3f}ms, {t_old/t_new:.2f}x)")

    # Also benchmark B=1 MTP (rows=4) across seq_lens!
    for sl in (4096, 8192, 16384, 32768):
        rows = 4
        bt = torch.randint(0, num_pages, (1, max_pages), device=DEVICE, dtype=torch.int32)
        t2r = torch.zeros(4, device=DEVICE, dtype=torch.int32)
        lpos = torch.tensor([sl - 4 + k for k in range(4)], device=DEVICE, dtype=torch.int64)
        sl_t = torch.tensor([sl], device=DEVICE, dtype=torch.int32)
        q = torch.randn(rows, num_heads, head_dim, device=DEVICE, dtype=torch.float16) * 0.25
        out = torch.empty((rows, 2051), device=DEVICE, dtype=torch.int32)
        meta = types.SimpleNamespace(
            seq_lens=sl_t, block_table=bt, token_to_req=t2r, logical_positions=lpos,
            num_prefills=0, max_query_len=4, max_seq_len=sl, query_start_loc=None,
        )
        os.environ["QWEN4_QSA_IDX_GROUPED_K"] = "0"
        t_old = bench_graph(lambda: [qsa_310p.qsa_select_paged_tokens_310p(q, ck, meta, 2048, 4, out=out) for _ in range(10)], iters=40)
        os.environ["QWEN4_QSA_IDX_GROUPED_K"] = "1"
        t_new = bench_graph(lambda: [qsa_310p.qsa_select_paged_tokens_310p(q, ck, meta, 2048, 4, out=out) for _ in range(10)], iters=40)
        print(f"  [BENCH 10-layer QSA idx B=1(r= 4) seq={sl:5d}] old={t_old:.3f}ms -> cube_grp ={t_new:.3f}ms (delta={t_old-t_new:+.3f}ms, {t_old/t_new:.2f}x)")


# ===========================================================================
# 5. (#22538) HC Row-Level block_output + Norm-Weight Reuse
# ===========================================================================
def test_5_hc_rowwise_reuse() -> None:
    print("\n=== Test 5: (#22538) HC Row-Level block_output + Norm-Weight Reuse ===")
    torch.manual_seed(505)
    hc_count, group_dim = 4, 2048
    dim = hc_count * group_dim

    for rows in (8, 16, 32, 512):
        res = torch.randn(rows, dim, device=DEVICE, dtype=torch.float16) * 0.5
        blk = torch.randn(rows, group_dim, device=DEVICE, dtype=torch.float16) * 0.5
        inj = torch.randn(rows, hc_count, device=DEVICE, dtype=torch.float16) * 0.5
        w_per = torch.randn(dim, device=DEVICE, dtype=torch.float16) * 0.1
        w_sh = torch.randn(group_dim, device=DEVICE, dtype=torch.float16) * 0.1

        for w in (w_per, w_sh):
            os.environ["QWEN4_HC_ROWWISE_REUSE"] = "0"
            c0, n0 = hc_310p.hc_combine_norm(res, blk, inj, w, 1e-6, hc_count)
            os.environ["QWEN4_HC_ROWWISE_REUSE"] = "1"
            c1, n1 = hc_310p.hc_combine_norm(res, blk, inj, w, 1e-6, hc_count)
            torch.npu.synchronize()
            assert torch.equal(c0, c1) and torch.equal(n0, n1), f"hc_combine_norm not bit-exact at rows={rows}"

        os.environ["QWEN4_HC_ROWWISE_REUSE"] = "0"
        f0 = hc_310p.combine_final(res, blk, inj, hc_count)
        os.environ["QWEN4_HC_ROWWISE_REUSE"] = "1"
        f1 = hc_310p.combine_final(res, blk, inj, hc_count)
        assert torch.equal(f0, f1)

    # Also test hc_combine_mix_w8a8 (decode NZ path at rows=8, 16, 32)
    w_dn_nz, w_dn_s = quantize_w8a8_nz_t(torch.randn(272, dim, device=DEVICE, dtype=torch.float16) * 0.04)
    w_up_nz, w_up_s = quantize_w8a8_nz_t(torch.randn(dim, 256, device=DEVICE, dtype=torch.float16) * 0.04)
    w_dn_nz = w_dn_nz.transpose(0, 1)
    w_up_nz = w_up_nz.transpose(0, 1)
    for rows in (8, 16, 32):
        res = torch.randn(rows, dim, device=DEVICE, dtype=torch.float16) * 0.5
        blk = torch.randn(rows, group_dim, device=DEVICE, dtype=torch.float16) * 0.5
        inj = torch.randn(rows, hc_count, device=DEVICE, dtype=torch.float16) * 0.5
        w_per = torch.randn(dim, device=DEVICE, dtype=torch.float16) * 0.1
        os.environ["QWEN4_HC_ROWWISE_REUSE"] = "0"
        h0, b0, i0 = hc_310p.hc_combine_mix_w8a8_fused(res, blk, inj, w_per, w_dn_nz, w_dn_s, w_up_nz, w_up_s, 1e-6, 4, 256, True)
        os.environ["QWEN4_HC_ROWWISE_REUSE"] = "1"
        h1, b1, i1 = hc_310p.hc_combine_mix_w8a8_fused(res, blk, inj, w_per, w_dn_nz, w_dn_s, w_up_nz, w_up_s, 1e-6, 4, 256, True)
        torch.npu.synchronize()
        assert torch.equal(h0, h1) and torch.equal(b0, b1) and torch.equal(i0, i1), f"hc_combine_mix_w8a8 not bit-exact at rows={rows}"
    print("  [PASS] Bit-exact parity (atol=0, rtol=0) on hc_combine_norm, combine_final, hc_combine_mix_w8a8!")

    # Latency benchmark (80 layers scaled)
    w_per = torch.randn(dim, device=DEVICE, dtype=torch.float16) * 0.1
    for rows in (8, 16, 32, 512, 2048):
        res = torch.randn(rows, dim, device=DEVICE, dtype=torch.float16) * 0.5
        blk = torch.randn(rows, group_dim, device=DEVICE, dtype=torch.float16) * 0.5
        inj = torch.randn(rows, hc_count, device=DEVICE, dtype=torch.float16) * 0.5
        if rows <= 32:
            os.environ["QWEN4_HC_ROWWISE_REUSE"] = "0"
            t0 = bench_graph(lambda: [hc_310p.hc_combine_norm(res, blk, inj, w_per, 1e-6, 4) for _ in range(20)], iters=40) * 4.0
            os.environ["QWEN4_HC_ROWWISE_REUSE"] = "1"
            t1 = bench_graph(lambda: [hc_310p.hc_combine_norm(res, blk, inj, w_per, 1e-6, 4) for _ in range(20)], iters=40) * 4.0
        else:
            os.environ["QWEN4_HC_ROWWISE_REUSE"] = "0"
            t0 = bench_eager(lambda: [hc_310p.hc_combine_norm(res, blk, inj, w_per, 1e-6, 4) for _ in range(10)], iters=5) * 8.0
            os.environ["QWEN4_HC_ROWWISE_REUSE"] = "1"
            t1 = bench_eager(lambda: [hc_310p.hc_combine_norm(res, blk, inj, w_per, 1e-6, 4) for _ in range(10)], iters=5) * 8.0
        print(f"  [BENCH 80-block hc_combine_norm rows={rows:4d}] old={t0:.3f}ms -> rowwise={t1:.3f}ms (delta={t0-t1:+.3f}ms, {t0/t1:.2f}x)")


# ===========================================================================
# 6. (#23814) PLE Host-RAM Lookup Skip ~owned Rows
# ===========================================================================
def test_6_ple_skip_unowned() -> None:
    print("\n=== Test 6: (#23814) PLE Host-RAM Lookup Skip ~owned Rows ===")
    torch.manual_seed(606)
    local_rows, emb_dim = 65536, 2048
    vocab_start = 65536
    vocab_end = vocab_start + local_rows
    w_cpu = torch.randn(local_rows, emb_dim, dtype=torch.float16)
    engine = ple_310p.HostPleLookup310P(w_cpu, vocab_start=vocab_start, vocab_end=vocab_end, output_dtype=torch.float16)

    # Bit-exactness across unowned fractions + INT8 fallback
    for T in (1, 4, 16, 4096):
        for unowned_frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            ids = torch.randint(vocab_start, vocab_end, (T,), dtype=torch.int64)
            n_un = int(round(T * unowned_frac))
            if n_un > 0:
                ids[:n_un] = torch.randint(0, vocab_start, (n_un,), dtype=torch.int64)
            out0 = torch.empty((T, emb_dim), dtype=torch.float16)
            out1 = torch.empty((T, emb_dim), dtype=torch.float16)
            os.environ["QWEN4_PLE_SKIP_UNOWNED"] = "0"
            engine.gather_cpu_into(ids, out0)
            os.environ["QWEN4_PLE_SKIP_UNOWNED"] = "1"
            engine.gather_cpu_into(ids, out1)
            assert torch.equal(out0, out1), f"PLE FP16 mismatch T={T} unowned={unowned_frac}"

    # INT8 group-32 fallback parity
    w_i8 = torch.randint(-127, 127, (1024, emb_dim), dtype=torch.int8)
    s_i8 = torch.randn(1024, emb_dim // 32, dtype=torch.float32).abs() * 0.01
    eng_i8 = ple_310p.HostPleLookup310P(w_i8, vocab_start=1024, vocab_end=2048, scale_cpu=s_i8, output_dtype=torch.float16)
    ids = torch.tensor([0, 1025, 9999, 1500, -1, 2047, 500, 1200], dtype=torch.int64)
    o0 = torch.empty((8, emb_dim), dtype=torch.float16)
    o1 = torch.empty((8, emb_dim), dtype=torch.float16)
    os.environ["QWEN4_PLE_SKIP_UNOWNED"] = "0"
    eng_i8.gather_cpu_into(ids, o0)
    os.environ["QWEN4_PLE_SKIP_UNOWNED"] = "1"
    eng_i8.gather_cpu_into(ids, o1)
    assert torch.equal(o0, o1), "PLE INT8 mismatch!"
    print("  [PASS] Bit-exact parity (FP16 NumPy + INT8 fallback) across T=1..4096 and unowned=0..100%")

    # CPU timing benchmark on Kunpeng-920
    for T in (1, 4, 16, 4096):
        out = torch.empty((T, emb_dim), dtype=torch.float16)
        iters = 2000 if T <= 16 else 30
        for unowned_frac in (0.0, 0.75, 1.0):
            ids = torch.randint(vocab_start, vocab_end, (T,), dtype=torch.int64)
            n_un = int(round(T * unowned_frac))
            if n_un > 0:
                ids[:n_un] = 0
            os.environ["QWEN4_PLE_SKIP_UNOWNED"] = "0"
            for _ in range(5):
                engine.gather_cpu_into(ids, out)
            t0 = time.perf_counter()
            for _ in range(iters):
                engine.gather_cpu_into(ids, out)
            ms0 = (time.perf_counter() - t0) * 1000.0 / iters

            os.environ["QWEN4_PLE_SKIP_UNOWNED"] = "1"
            for _ in range(5):
                engine.gather_cpu_into(ids, out)
            t0 = time.perf_counter()
            for _ in range(iters):
                engine.gather_cpu_into(ids, out)
            ms1 = (time.perf_counter() - t0) * 1000.0 / iters
            print(f"  [BENCH PLE CPU T={T:4d} unowned={int(unowned_frac*100):3d}%] old={ms0*1000:7.1f}us -> skip={ms1*1000:7.1f}us ({ms0/max(ms1,1e-9):.2f}x)")


def main() -> int:
    test_1_qsa_merge_proj()
    test_2_gdn_merge_ba()
    test_3_moe_shared_expert()
    test_4_qsa_indexer_grouped_k()
    test_5_hc_rowwise_reuse()
    test_6_ple_skip_unowned()
    print("\nALL 6 @proj-moe TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
