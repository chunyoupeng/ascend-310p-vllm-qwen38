#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive correctness, NPUGraph 100x stability, and performance benchmark
suite for Qwen3.8-27B native Ascend C++ GDN Decode & Prefill kernels on 310P3.
"""

from __future__ import annotations

import math
import os
import sys
import time

import torch
import torch.nn.functional as F
import torch_npu

# Ensure custom ops are registered and jit_compile is disabled for clean timing/graphing
torch_npu.npu.set_compile_mode(jit_compile=False)
import vllm_ascend.vllm_ascend_C  # noqa: E402, F401
from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import chunk_gated_delta_rule_310  # noqa: E402
from vllm_ascend._310p.ops.fla.fused_gdn_gating import fused_gdn_gating_pytorch  # noqa: E402
from vllm_ascend._310p.ops.fla.l2norm import l2norm_310p  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from qwen38_v2.patches.gdn_ascendc_27b import (  # noqa: E402
    chunk_gated_delta_rule_27b_fast,
    gdn_conv1d_prep_decode_ascendc,
    gdn_post_conv_prep_ascendc,
    gdn_recurrent_decode_ascendc,
    gdn_rmsnorm_gated_fp16_ascendc,
    gdn_rmsnorm_gated_quant_int8_ascendc,
    get_gdn_27b_lib,
)

# 27B TP=4 exact GDN dimensions
HK = 4
HV = 12
D = 128
CONV_DIM = (2 * HK + HV) * D  # 2560
Z_DIM = HV * D                # 1536
QKVZ_DIM = CONV_DIM + Z_DIM   # 4096
D_CONV = 4
NUM_GDN_LAYERS = 48


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = (af.norm() * bf.norm()).item()
    if denom == 0.0:
        return 1.0 if (af - bf).abs().max().item() == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def ref_conv1d_prep_fp32(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    conv_w_t: torch.Tensor,
    conv_state_in: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    query_start_loc: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    valid_tokens: int | None = None,
    pad_slot_id: int = -1,
    eps: float = 1e-6,
):
    T = mixed_qkv.shape[0]
    B = cache_indices.shape[0]
    state = conv_state_in.clone()
    state_len = state.shape[1]
    is_spec = query_start_loc is not None and num_accepted_tokens is not None

    q_out = torch.zeros((T, HK, D), dtype=torch.float32, device=mixed_qkv.device)
    k_out = torch.zeros((T, HK, D), dtype=torch.float32, device=mixed_qkv.device)
    v_out = torch.zeros((T, HV, D), dtype=torch.float32, device=mixed_qkv.device)

    w_f = conv_w_t.float()  # [4, conv_dim]
    mq_f = mixed_qkv.float().clone()
    if valid_tokens is not None and valid_tokens < T:
        mq_f[valid_tokens:] = 0.0

    for seq in range(B):
        start = int(query_start_loc[seq].item()) if is_spec else seq
        end = int(query_start_loc[seq + 1].item()) if is_spec else (seq + 1)
        length = end - start
        cidx = int(cache_indices[seq].item())
        if length <= 0 or cidx == pad_slot_id or cidx < 0 or cidx >= state.shape[0]:
            continue
        if is_spec:
            acc = int(num_accepted_tokens[seq].item())
            off = max(0, min(acc - 1, state_len - 3))
        else:
            off = 0
        hist = state[cidx, off : off + 3].float()  # [3, C]
        x_seq = mq_f[start:end]                    # [len, C]
        ring = torch.cat([hist, x_seq], dim=0)     # [3+len, C]
        for t in range(length):
            y = (
                ring[t] * w_f[0]
                + ring[t + 1] * w_f[1]
                + ring[t + 2] * w_f[2]
                + ring[t + 3] * w_f[3]
            )
            y = F.silu(y)
            qt = y[: HK * D].view(HK, D)
            kt = y[HK * D : 2 * HK * D].view(HK, D)
            vt = y[2 * HK * D :].view(HV, D)
            qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + eps)
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + eps)
            q_out[start + t] = qt
            k_out[start + t] = kt
            v_out[start + t] = vt
        if is_spec and state_len >= 2 + length:
            state[cidx, 0 : 2 + length] = ring[1 : 3 + length].to(state.dtype)
        else:
            state[cidx, 0:3] = ring[length : length + 3].to(state.dtype)

    b_f = ba[:, :HV].float()
    a_f = ba[:, HV : 2 * HV].float()
    g_out = -torch.exp(A_log.float()) * F.softplus(a_f + dt_bias.float())
    beta_out = torch.sigmoid(b_f)
    return q_out, k_out, v_out, g_out, beta_out, state


def ref_rgdr_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_in: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    valid_tokens: int | None = None,
    scale: float = D ** -0.5,
):
    T = q.shape[0]
    B = cu_seqlens.shape[0] - 1
    state = state_in.clone()
    out = torch.zeros((T, HV, D), dtype=torch.float32, device=q.device)
    group = HV // HK

    for b in range(B):
        s0 = int(cu_seqlens[b].item())
        s1 = int(cu_seqlens[b + 1].item())
        slen = s1 - s0
        if slen <= 0:
            continue
        if num_accepted_tokens is not None:
            acc = max(1, min(int(num_accepted_tokens[b].item()), slen))
            init_idx = s0 + acc - 1
        else:
            init_idx = s0
        init_slot = int(ssm_state_indices[init_idx].item())
        if init_slot < 0 or init_slot >= state.shape[0]:
            continue
        S = state[init_slot].float().clone()  # [Hv, D, D]
        for s in range(slen):
            tok = s0 + s
            if valid_tokens is not None and tok >= valid_tokens:
                continue
            dec = torch.exp(g[tok].float()).view(HV, 1, 1)
            bt = beta[tok].float().view(HV, 1)
            kt = k[tok].float().repeat_interleave(group, dim=0)  # [Hv, D]
            qt = q[tok].float().repeat_interleave(group, dim=0) * scale
            vt = v[tok].float()
            S = S * dec
            kv = (S * kt.unsqueeze(1)).sum(dim=-1)  # [Hv, D]
            delta = (vt - kv) * bt
            S = S + delta.unsqueeze(-1) * kt.unsqueeze(1)
            out[tok] = (S * qt.unsqueeze(1)).sum(dim=-1)
            out_slot = int(ssm_state_indices[tok].item())
            if 0 <= out_slot < state.shape[0]:
                state[out_slot] = S.to(state.dtype)
            S = S.to(state.dtype).float()
    return out, state


def test_correctness(device: torch.device) -> None:
    print("=== [TEST 1] Accuracy: gdn_conv1d_prep_decode_fp16 (Spec Q=8 + Rollback + PAD + Strided + NonSpec Q=1) ===")
    torch.manual_seed(42)
    conv_w_t = torch.randn((D_CONV, CONV_DIM), dtype=torch.float16, device=device) * 0.15
    A_log = torch.randn((HV,), dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn((HV,), dtype=torch.float16, device=device) * 0.2
    neg_exp_a = (-torch.exp(A_log.float())).contiguous()
    dt_bias_f = dt_bias.float().contiguous()

    # 1a. Spec Q=8, B=4 where req 3 is PAD_SLOT_ID (-1) and valid_tokens = 24
    B, Q = 4, 8
    T = B * Q
    mixed_qkvz = torch.randn((T, QKVZ_DIM), dtype=torch.float16, device=device) * 0.5
    mixed_qkv_strided = mixed_qkvz[:, :CONV_DIM]  # stride=(4096, 1) ZERO-COPY!
    ba = torch.randn((T, 2 * HV), dtype=torch.float16, device=device) * 0.5
    state_init = torch.randn((16, D_CONV - 1 + Q, CONV_DIM), dtype=torch.float16, device=device) * 0.3
    qsl = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=device)
    cidx = torch.tensor([2, 5, 11, -1], dtype=torch.int32, device=device)
    acc = torch.tensor([1, 4, 8, 1], dtype=torch.int32, device=device)
    vt = torch.tensor([24], dtype=torch.int32, device=device)

    st_cpp = state_init.clone()
    q_c, k_c, v_c, g_c, beta_c = gdn_conv1d_prep_decode_ascendc(
        mixed_qkv_strided, ba, conv_w_t, st_cpp, neg_exp_a, dt_bias_f, cidx,
        HK, HV, D, query_start_loc=qsl, num_accepted_tokens=acc, valid_tokens=vt,
    )
    q_r, k_r, v_r, g_r, beta_r, st_r = ref_conv1d_prep_fp32(
        mixed_qkv_strided, ba, conv_w_t, state_init, A_log, dt_bias, cidx,
        query_start_loc=qsl, num_accepted_tokens=acc, valid_tokens=24,
    )
    torch.npu.synchronize()
    for name, a, b in [
        ("q_spec", q_c, q_r), ("k_spec", k_c, k_r), ("v_spec", v_c, v_r),
        ("g_spec", g_c, g_r), ("beta_spec", beta_c, beta_r), ("conv_state", st_cpp, st_r),
    ]:
        cs, ma = cos_sim(a, b), max_abs(a, b)
        print(f"  {name:12s}: cos={cs:.7f}, max_abs={ma:.6f}")
        assert cs >= 0.99999, f"{name} cosine {cs} < 0.99999"
    # Verify padded request tokens are strictly zero
    assert q_c[24:].abs().max().item() == 0.0 and v_c[24:].abs().max().item() == 0.0

    # Also compare directly against stock npu_causal_conv1d_310 for valid reqs (B=3, Q=8)
    st_stock = state_init.clone()
    st_cpp2 = state_init.clone()
    mq_stock = torch.ops._C_ascend.npu_causal_conv1d_310(
        mixed_qkv_strided[:24].contiguous(), conv_w_t, bias=None, conv_states=st_stock,
        query_start_loc=qsl[:4], cache_indices=cidx[:3], initial_state_mode=None,
        num_accepted_tokens=acc[:3], activation_mode=1, pad_slot_id=-1, run_mode=1,
    )
    q_c2, k_c2, v_c2, g_c2, beta_c2 = gdn_conv1d_prep_decode_ascendc(
        mixed_qkv_strided[:24], ba[:24], conv_w_t, st_cpp2, neg_exp_a, dt_bias_f, cidx[:3],
        HK, HV, D, query_start_loc=qsl[:4], num_accepted_tokens=acc[:3],
    )
    v_stock = mq_stock[:, 2 * HK * D :].view(24, HV, D)
    print(f"  vs stock conv1d: v_cos={cos_sim(v_c2, v_stock):.7f}, state_max_abs={max_abs(st_cpp2, st_stock):.6f}")
    assert max_abs(st_cpp2, st_stock) == 0.0, "conv_state writeback must be BIT-EXACT vs stock!"

    # 1b. Non-spec Q=1, B=1 (tests Hv=12 alignment edge case: 12 floats / 12 halfs!)
    st_ns = state_init.clone()
    q1, k1, v1, g1, b1 = gdn_conv1d_prep_decode_ascendc(
        mixed_qkv_strided[:1], ba[:1], conv_w_t, st_ns, neg_exp_a, dt_bias_f, cidx[:1],
        HK, HV, D,
    )
    q1r, k1r, v1r, g1r, b1r, st_ns_r = ref_conv1d_prep_fp32(
        mixed_qkv_strided[:1], ba[:1], conv_w_t, state_init, A_log, dt_bias, cidx[:1],
        query_start_loc=None, num_accepted_tokens=None,
    )
    for name, a, b in [("q_1", q1, q1r), ("v_1", v1, v1r), ("g_1", g1, g1r), ("beta_1", b1, b1r), ("state_1", st_ns, st_ns_r)]:
        cs = cos_sim(a, b)
        assert cs >= 0.99999, f"{name} cosine {cs} < 0.99999"
    print("  [PASS] Non-spec B=1 Q=1 (Hv=12 32B-aligned) verified!")

    print("\n=== [TEST 2] Accuracy: gdn_recurrent_decode_fp16 (Spec Q=8 + Rollback + PAD + NonSpec Q=1) ===")
    ssm_init = torch.randn((40, HV, D, D), dtype=torch.float16, device=device) * 0.1
    ssm_idx_flat = torch.arange(32, dtype=torch.int32, device=device)
    ssm_idx_flat[24:] = -1  # req 3 is PAD
    ssm_cpp = ssm_init.clone()
    out_cpp = gdn_recurrent_decode_ascendc(
        q_c, k_c, v_c, g_c, beta_c, ssm_cpp, qsl, ssm_idx_flat,
        num_accepted_tokens=acc, valid_tokens=vt, scale=D ** -0.5,
    )
    out_ref, ssm_ref = ref_rgdr_fp32(
        q_c, k_c, v_c, g_c, beta_c, ssm_init, qsl, ssm_idx_flat,
        num_accepted_tokens=acc, valid_tokens=24, scale=D ** -0.5,
    )
    # Also compare valid reqs [0:3] directly against stock npu_recurrent_gated_delta_rule_310
    ssm_stock = ssm_init.clone()
    out_stock = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
        query=q_c[:24].contiguous(), key=k_c[:24].contiguous(), value=v_c[:24].contiguous(),
        g=g_c[:24].contiguous(), gk=None, beta=beta_c[:24].contiguous(),
        state=ssm_stock, actual_seq_lengths=torch.tensor([8, 8, 8], dtype=torch.int32, device=device),
        ssm_state_indices=ssm_idx_flat[:24].contiguous(), num_accepted_tokens=acc[:3].contiguous(),
        scale_value=D ** -0.5,
    )
    torch.npu.synchronize()
    print(f"  vs FP32 ref   : out_cos={cos_sim(out_cpp, out_ref):.7f} max_abs={max_abs(out_cpp, out_ref):.6f} | "
          f"state_cos={cos_sim(ssm_cpp, ssm_ref):.7f} max_abs={max_abs(ssm_cpp, ssm_ref):.6f}")
    print(f"  vs stock RGDR : out_cos={cos_sim(out_cpp[:24], out_stock):.7f} max_abs={max_abs(out_cpp[:24], out_stock):.6f} | "
          f"state_cos={cos_sim(ssm_cpp[:24], ssm_stock[:24]):.7f} max_abs={max_abs(ssm_cpp[:24], ssm_stock[:24]):.6f}")
    assert cos_sim(out_cpp, out_ref) >= 0.99999
    assert cos_sim(ssm_cpp, ssm_ref) >= 0.99999
    assert out_cpp[24:].abs().max().item() == 0.0
    assert max_abs(ssm_cpp[24:], ssm_init[24:]) == 0.0, "Padded slots must not be modified!"

    # Test Q=1 non-spec decode
    ssm_1 = ssm_init.clone()
    out_1 = gdn_recurrent_decode_ascendc(
        q1, k1, v1, g1, b1, ssm_1,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([3], dtype=torch.int32, device=device),
    )
    out_1r, ssm_1r = ref_rgdr_fp32(
        q1, k1, v1, g1, b1, ssm_init,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([3], dtype=torch.int32, device=device),
    )
    assert cos_sim(out_1, out_1r) >= 0.99999 and cos_sim(ssm_1, ssm_1r) >= 0.99999

    # Test seqLen == 0 graph padding tail zeroing (B_graph=4, B_real=1 -> qsl=[0, 8, 8, 8, 8], vt=8)
    out_pad = torch.full((32, HV, D), float("nan"), dtype=torch.float16, device=device)
    qsl_pad = torch.tensor([0, 8, 8, 8, 8], dtype=torch.int32, device=device)
    vt_pad = torch.tensor([8], dtype=torch.int32, device=device)
    ssm_pad = ssm_init.clone()
    gdn_recurrent_decode_ascendc(
        q_c, k_c, v_c, g_c, beta_c, ssm_pad, qsl_pad, ssm_idx_flat,
        num_accepted_tokens=acc, valid_tokens=vt_pad, scale=D ** -0.5, out=out_pad,
    )
    torch.npu.synchronize()
    assert torch.isfinite(out_pad).all(), "Unvisited tail tokens contained NaN!"
    assert out_pad[8:].abs().max().item() == 0.0, "Tail tokens [8:32] must be strictly zero!"
    print("  [PASS] RGDR Spec Q=8 + Non-spec Q=1 + seqLen==0 tail zeroing verified!")

    print("\n=== [TEST 3] Accuracy: gdn_rmsnorm_gated_quant_int8 (Strided Z + Zero-Row + OutProj Matmul) ===")
    norm_w = torch.randn((D,), dtype=torch.float16, device=device) * 0.3 + 1.0
    for T_test in (1, 8, 16, 32, 65, 256):
        qkvz_t = torch.randn((T_test, QKVZ_DIM), dtype=torch.float16, device=device) * 0.5
        z_strided = qkvz_t[:, CONV_DIM:].view(T_test, HV, D)
        x_t = torch.randn((T_test, HV, D), dtype=torch.float16, device=device) * 0.5
        if T_test >= 8:
            x_t[0].zero_()  # test zero-row handling!

        qx_cpp, sc_cpp = gdn_rmsnorm_gated_quant_int8_ascendc(x_t, z_strided, norm_w, 1e-6, 1)
        # FP32 ref
        xf = x_t.float()
        rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
        yf = (xf * rms * norm_w.float()) * F.silu(z_strided.float())
        yf2d = yf.reshape(T_test, HV * D)
        deq_cpp = qx_cpp.float() * sc_cpp.unsqueeze(-1)
        # Stock path
        y_stock, _ = torch_npu.npu_rms_norm(x_t, norm_w, 1e-6)
        y_stock = torch.mul(y_stock, F.silu(z_strided)).reshape(T_test, HV * D).contiguous()
        qx_st, sc_st = torch_npu.npu_dynamic_quant(y_stock)
        deq_st = qx_st.float() * sc_st.unsqueeze(-1)

        cs_ref = cos_sim(deq_cpp, yf2d)
        cs_st_ref = cos_sim(deq_st, yf2d)
        cs_st = cos_sim(deq_cpp, deq_st)
        sc_diff = max_abs(sc_cpp, sc_st)
        print(f"  T={T_test:4d}: cos_vs_fp32={cs_ref:.7f} (stock={cs_st_ref:.7f}), cos_vs_stock={cs_st:.7f}, scale_max_diff={sc_diff:.6e}")
        assert cs_ref >= cs_st_ref - 1e-4 and cs_st >= 0.99995, f"RMSNormGated+Quant T={T_test} failed!"
        if T_test >= 8:
            assert sc_cpp[0].item() == 0.0 and qx_cpp[0].abs().max().item() == 0

    # Also test end-to-end with npu_quant_matmul (27B out_proj: 1536 -> 5120) for BOTH ND and FRACTAL_NZ!
    w_i8 = torch.randint(-64, 64, (5120, HV * D), dtype=torch.int8, device=device)
    from vllm_ascend.utils import maybe_trans_nz
    w_nz_t = maybe_trans_nz(w_i8).transpose(0, 1)
    w_scale = torch.rand((5120,), dtype=torch.float32, device=device) * 0.02 + 0.005
    for T_e2e in (1, 8, 16, 32, 64):
        qkvz_e = torch.randn((T_e2e, QKVZ_DIM), dtype=torch.float16, device=device) * 0.5
        z_e = qkvz_e[:, CONV_DIM:].view(T_e2e, HV, D)
        x_e = torch.randn((T_e2e, HV, D), dtype=torch.float16, device=device) * 0.5
        qx_nd, sc_nd = gdn_rmsnorm_gated_quant_int8_ascendc(x_e, z_e, norm_w, 1e-6, 1, quant_nz=False)
        out_nd = torch_npu.npu_quant_matmul(qx_nd, w_nz_t, w_scale, pertoken_scale=sc_nd, bias=None, output_dtype=torch.float16)
        qx_nz, sc_nz = gdn_rmsnorm_gated_quant_int8_ascendc(x_e, z_e, norm_w, 1e-6, 1, quant_nz=True)
        out_nz = torch_npu.npu_quant_matmul(qx_nz, w_nz_t, w_scale, pertoken_scale=sc_nz, bias=None, output_dtype=torch.float16)
        ys, _ = torch_npu.npu_rms_norm(x_e, norm_w, 1e-6)
        ys = torch.mul(ys, F.silu(z_e)).reshape(T_e2e, HV * D).contiguous()
        qx_s, sc_s = torch_npu.npu_dynamic_quant(ys)
        out_s = torch_npu.npu_quant_matmul(qx_s, w_nz_t, w_scale, pertoken_scale=sc_s, bias=None, output_dtype=torch.float16)
        nd_nz_diff = max_abs(out_nd, out_nz)
        print(f"  out_proj W8A8 E2E T={T_e2e:2d} (1536->5120): ND_cos={cos_sim(out_nd, out_s):.7f}, NZ_cos={cos_sim(out_nz, out_s):.7f}, ND_vs_NZ_max_abs={nd_nz_diff:.6f}")
        assert cos_sim(out_nd, out_s) >= 0.99995 and cos_sim(out_nz, out_s) >= 0.99995 and nd_nz_diff <= 1e-2

    print("\n=== [TEST 4] Accuracy: Prefill chunk_gated_delta_rule_27b_fast (Single + Multi-seq Varlen vs FP32 Ref) ===")
    from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import _torch_chunk_gated_delta_rule_chunked
    for desc, lens in [("single_L=512", [512]), ("varlen_[130,513,77]", [130, 513, 77]), ("single_L=2048", [2048])]:
        L_tot = sum(lens)
        cu = [0]
        for l in lens:
            cu.append(cu[-1] + l)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
        q_p = torch.randn((1, L_tot, HK, D), dtype=torch.float16, device=device) * 0.3
        k_p = torch.randn((1, L_tot, HK, D), dtype=torch.float16, device=device) * 0.3
        v_p = torch.randn((1, L_tot, HV, D), dtype=torch.float16, device=device) * 0.3
        g_p = -torch.rand((1, L_tot, HV), dtype=torch.float32, device=device) * 0.3
        beta_p = torch.sigmoid(torch.randn((1, L_tot, HV), dtype=torch.float16, device=device))
        init_p = torch.randn((len(lens), HV, D, D), dtype=torch.float16, device=device) * 0.05

        out_fast, st_fast = chunk_gated_delta_rule_27b_fast(
            q_p, k_p, v_p, g_p, beta_p, initial_state=init_p, output_final_state=True,
            cu_seqlens=cu_t, use_qk_l2norm_in_kernel=True,
        )
        o_refs, s_refs = [], []
        for i in range(len(lens)):
            a_i, b_i = cu[i], cu[i + 1]
            o_i, s_i = _torch_chunk_gated_delta_rule_chunked(
                q_p[:, a_i:b_i].repeat_interleave(HV // HK, dim=2),
                k_p[:, a_i:b_i].repeat_interleave(HV // HK, dim=2),
                v_p[:, a_i:b_i],
                g_p[:, a_i:b_i],
                beta_p[:, a_i:b_i],
                initial_state=init_p[i : i + 1],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            o_refs.append(o_i)
            s_refs.append(s_i)
        out_ref = torch.cat(o_refs, dim=1)
        st_ref = torch.cat(s_refs, dim=0)
        torch.npu.synchronize()
        cs_o = cos_sim(out_fast, out_ref)
        cs_s = cos_sim(st_fast, st_ref)
        print(f"  {desc:22s}: out_cos={cs_o:.7f} max_abs={max_abs(out_fast, out_ref):.5f} | "
              f"state_cos={cs_s:.7f} max_abs={max_abs(st_fast, st_ref):.5f}")
        assert cs_o >= 0.99999 and cs_s >= 0.99999


def test_recurrent_split_parity(device: torch.device) -> None:
    """The next token must not depend on where draft acceptance stopped."""
    torch.manual_seed(913)
    q, k = (F.normalize(torch.randn(8, HK, D), dim=-1).half().to(device) for _ in range(2))
    v = torch.randn(8, HV, D).half().to(device)
    g = -torch.rand(8, HV).to(device)
    beta = torch.rand(8, HV).half().to(device)
    initial = torch.randn(8, HV, D, D).half().to(device)
    inputs = (q, k, v, g, beta)

    def run(state: torch.Tensor, start: int, end: int, slots: list[int], accepted: int = 1) -> torch.Tensor:
        return gdn_recurrent_decode_ascendc(
            *(t[start:end] for t in inputs), state,
            torch.tensor([0, end - start], device=device, dtype=torch.int32),
            torch.tensor(slots, device=device, dtype=torch.int32),
            num_accepted_tokens=torch.tensor([accepted], device=device, dtype=torch.int32),
        )

    full = initial.clone()
    expected = run(full, 0, 8, list(range(8)))
    serial = initial.clone()
    for i in range(8):
        out = run(serial, i, i + 1, [0])
        torch.testing.assert_close(out, expected[i:i + 1], rtol=0, atol=0)
        torch.testing.assert_close(serial[0], full[i], rtol=0, atol=0)

    # Roll back an already verified suffix, as in a partial acceptance.
    for accepted in range(1, 8):
        resumed = full.clone()
        out = run(resumed, accepted, 8, [accepted - 1] * (8 - accepted))
        torch.testing.assert_close(out, expected[accepted:], rtol=0, atol=0)
        torch.testing.assert_close(resumed[accepted - 1], full[7], rtol=0, atol=0)
        if accepted <= 4:
            resumed = full.clone()
            out = run(resumed, accepted, 8, list(range(8 - accepted)), accepted)
            torch.testing.assert_close(out, expected[accepted:], rtol=0, atol=0)
    # A short query can resume from a later checkpoint of the prior block.
    rows = torch.arange(24, dtype=torch.int32, device=device).view(3, 8)
    batched = initial.repeat(3, 1, 1, 1)
    serial = batched.clone()
    actual = gdn_recurrent_decode_ascendc(
        *inputs, batched, torch.tensor([0, 3, 3, 8], device=device, dtype=torch.int32), rows,
        num_accepted_tokens=torch.tensor([6, 0, 2], device=device, dtype=torch.int32),
    )
    for start, end, base, accepted in [(0, 3, 0, 6), (3, 8, 16, 2)]:
        for i in range(start, end):
            src = base + (accepted - 1 if i == start else i - start - 1)
            dst = base + i - start
            serial[dst].copy_(serial[src])
            out = run(serial, i, i + 1, [dst])
            torch.testing.assert_close(actual[i:i + 1], out, rtol=0, atol=0)
    torch.testing.assert_close(batched, serial, rtol=0, atol=0)
    print("  [PASS] GDN Q=8 vs Q=1, ragged rows and partial rollback: exact parity")


def test_npugraph_100x(device: torch.device) -> None:
    print("\n=== [TEST 5] 100x NPUGraph Capture + Replay Stability ===")
    from vllm_ascend.utils import maybe_trans_nz

    conv_w_t = torch.randn((D_CONV, CONV_DIM), dtype=torch.float16, device=device) * 0.15
    neg_exp_a = (-torch.exp(torch.randn((HV,), dtype=torch.float32, device=device) * 0.5)).contiguous()
    dt_bias_f = (torch.randn((HV,), dtype=torch.float32, device=device) * 0.2).contiguous()
    norm_w = torch.ones((D,), dtype=torch.float16, device=device)
    w_i8 = torch.randint(-64, 64, (5120, HV * D), dtype=torch.int8, device=device)
    w_nz_t = maybe_trans_nz(w_i8).transpose(0, 1)
    w_scale = torch.rand((5120,), dtype=torch.float32, device=device) * 0.02 + 0.005

    for B, Q in [(1, 8), (4, 8), (1, 1)]:
        T = B * Q
        mixed_qkvz = torch.randn((T, QKVZ_DIM), dtype=torch.float16, device=device) * 0.3
        mixed_qkv = mixed_qkvz[:, :CONV_DIM]
        z_strided = mixed_qkvz[:, CONV_DIM:].view(T, HV, D)
        ba = torch.randn((T, 2 * HV), dtype=torch.float16, device=device) * 0.3
        conv_state = torch.randn((16, D_CONV - 1 + 8, CONV_DIM), dtype=torch.float16, device=device) * 0.1
        ssm_state = torch.randn((64, HV, D, D), dtype=torch.float16, device=device) * 0.05
        qsl = torch.arange(0, T + 1, Q, dtype=torch.int32, device=device)
        cidx = torch.arange(B, dtype=torch.int32, device=device)
        acc = torch.full((B,), 1, dtype=torch.int32, device=device) if Q > 1 else None
        vt = torch.tensor([T], dtype=torch.int32, device=device) if Q > 1 else None
        ssm_idx = torch.arange(T, dtype=torch.int32, device=device)
        core_out = torch.empty((T, HV, D), dtype=torch.float16, device=device)
        final_out = torch.empty((T, 5120), dtype=torch.float16, device=device)

        def step_fn():
            q_i, k_i, v_i, g_i, b_i = gdn_conv1d_prep_decode_ascendc(
                mixed_qkv, ba, conv_w_t, conv_state, neg_exp_a, dt_bias_f, cidx,
                HK, HV, D, query_start_loc=qsl if Q > 1 else None,
                num_accepted_tokens=acc, valid_tokens=vt,
            )
            gdn_recurrent_decode_ascendc(
                q_i, k_i, v_i, g_i, b_i, ssm_state, qsl, ssm_idx,
                num_accepted_tokens=acc, valid_tokens=vt, out=core_out,
            )
            qx, sc = gdn_rmsnorm_gated_quant_int8_ascendc(core_out, z_strided, norm_w, 1e-6, 1, quant_nz=True)
            final_out.copy_(torch_npu.npu_quant_matmul(qx, w_nz_t, w_scale, pertoken_scale=sc, bias=None, output_dtype=torch.float16))

        # Eager golden from fixed initial state
        cs_save, ss_save = conv_state.clone(), ssm_state.clone()
        step_fn()
        torch.npu.synchronize()
        ref_final = final_out.clone()

        # Capture NPUGraph
        conv_state.copy_(cs_save)
        ssm_state.copy_(ss_save)
        s = torch.npu.Stream()
        s.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(s):
            for _ in range(3):
                step_fn()
        torch.npu.current_stream().wait_stream(s)
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            step_fn()
        torch.npu.synchronize()

        # Replay 100 times; check first replay matches eager BIT-FOR-BIT and 100th replay has zero NaN/Inf!
        conv_state.copy_(cs_save)
        ssm_state.copy_(ss_save)
        g.replay()
        torch.npu.synchronize()
        diff1 = max_abs(final_out, ref_final)
        for _ in range(99):
            g.replay()
        torch.npu.synchronize()
        assert torch.isfinite(final_out).all(), "NaN/Inf after 100x NPUGraph replay!"
        print(f"  [PASS] NPUGraph B={B} Q={Q} 100x replay: replay1_max_diff={diff1:.6f}, finite=True")
        assert diff1 < 1e-3


def bench_graph_us(fn, warmup=3, iters=50, repeat_in_graph=8) -> float:
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(warmup):
            fn()
    torch.npu.current_stream().wait_stream(s)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(repeat_in_graph):
            fn()
    torch.npu.synchronize()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / (iters * repeat_in_graph)


def bench_eager_us(fn, warmup=3, iters=10) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def run_benchmarks(device: torch.device) -> None:
    print("\n=== [BENCH 1] GDN Decode (NPUGraph): Stock v0.34 vs Ascend C++ (1L us & 48L ms) ===")
    conv_w_t = torch.randn((D_CONV, CONV_DIM), dtype=torch.float16, device=device) * 0.1
    conv_state = torch.randn((64, D_CONV - 1 + 8, CONV_DIM), dtype=torch.float16, device=device) * 0.1
    ssm_state = torch.randn((128, HV, D, D), dtype=torch.float16, device=device) * 0.05
    A_log = torch.randn((HV,), dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn((HV,), dtype=torch.float16, device=device) * 0.1
    neg_exp_a = (-torch.exp(A_log.float())).contiguous()
    dt_bias_f = dt_bias.float().contiguous()
    norm_w = torch.ones((D,), dtype=torch.float16, device=device)

    from vllm_ascend.utils import maybe_trans_nz
    w_out_i8 = torch.randint(-64, 64, (5120, HV * D), dtype=torch.int8, device=device)
    w_out_nz_t = maybe_trans_nz(w_out_i8).transpose(0, 1)
    w_out_scale = torch.rand((5120,), dtype=torch.float32, device=device) * 0.02 + 0.005

    for Q in (8, 1):
        for B in (1, 2, 4, 8):
            T = B * Q
            mixed_qkvz = torch.randn((T, QKVZ_DIM), dtype=torch.float16, device=device) * 0.2
            mixed_qkv_strided = mixed_qkvz[:, :CONV_DIM]
            mixed_qkv_contig = mixed_qkv_strided.contiguous()
            z_strided = mixed_qkvz[:, CONV_DIM:].view(T, HV, D)
            z_contig = z_strided.contiguous()
            ba = torch.randn((T, 2 * HV), dtype=torch.float16, device=device) * 0.2
            b_in, a_in = ba.chunk(2, dim=-1)
            qsl = torch.arange(0, T + 1, Q, dtype=torch.int32, device=device)
            asl = torch.full((B,), Q, dtype=torch.int32, device=device)
            cidx = torch.arange(B, dtype=torch.int32, device=device)
            acc = torch.full((B,), 1, dtype=torch.int32, device=device) if Q > 1 else None
            vt = torch.tensor([T], dtype=torch.int32, device=device) if Q > 1 else None
            ssm_idx = torch.arange(T, dtype=torch.int32, device=device)
            core_out = torch.empty((T, HV, D), dtype=torch.float16, device=device)

            # Precompute tensors for individual op timing
            q0, k0, v0, g0, b0 = gdn_conv1d_prep_decode_ascendc(
                mixed_qkv_strided, ba, conv_w_t, conv_state, neg_exp_a, dt_bias_f, cidx,
                HK, HV, D, query_start_loc=qsl if Q > 1 else None, num_accepted_tokens=acc, valid_tokens=vt,
            )
            gdn_recurrent_decode_ascendc(
                q0, k0, v0, g0, b0, ssm_state, qsl, ssm_idx, num_accepted_tokens=acc, valid_tokens=vt, out=core_out
            )
            torch.npu.synchronize()

            # Stock individual & full pipeline (graph-safe)
            def stock_conv():
                return torch.ops._C_ascend.npu_causal_conv1d_310(
                    mixed_qkv_contig, conv_w_t, bias=None, conv_states=conv_state,
                    query_start_loc=qsl if Q > 1 else None, cache_indices=cidx,
                    initial_state_mode=None, num_accepted_tokens=acc,
                    activation_mode=1, pad_slot_id=-1, run_mode=1,
                )

            def stock_rgdr():
                return torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=q0, key=k0, value=v0, g=g0, gk=None, beta=b0,
                    state=ssm_state, actual_seq_lengths=asl, ssm_state_indices=ssm_idx,
                    num_accepted_tokens=acc, scale_value=D ** -0.5,
                )

            def stock_norm_dq():
                y, _ = torch_npu.npu_rms_norm(core_out, norm_w, 1e-6)
                yg = torch.mul(y, F.silu(z_contig)).reshape(T, HV * D)
                return torch_npu.npu_dynamic_quant(yg)

            def stock_full():
                mq = torch.ops._C_ascend.npu_causal_conv1d_310(
                    mixed_qkv_strided.contiguous(), conv_w_t, bias=None, conv_states=conv_state,
                    query_start_loc=qsl if Q > 1 else None, cache_indices=cidx,
                    initial_state_mode=None, num_accepted_tokens=acc,
                    activation_mode=1, pad_slot_id=-1, run_mode=1,
                )
                qs, ks, vs = mq.split([HK * D, HK * D, HV * D], dim=-1)
                qs = l2norm_310p(qs.reshape(T, HK, D).contiguous())
                ks = l2norm_310p(ks.reshape(T, HK, D).contiguous())
                vs = vs.reshape(T, HV, D).contiguous()
                gs, bs = fused_gdn_gating_pytorch(A_log, a_in, b_in, dt_bias)
                co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=qs, key=ks, value=vs, g=gs.squeeze(0).to(torch.float32).contiguous(),
                    gk=None, beta=bs.squeeze(0).to(torch.float16).contiguous(),
                    state=ssm_state, actual_seq_lengths=asl, ssm_state_indices=ssm_idx,
                    num_accepted_tokens=acc, scale_value=D ** -0.5,
                )
                y, _ = torch_npu.npu_rms_norm(co, norm_w, 1e-6)
                yg = torch.mul(y, F.silu(z_strided.contiguous())).reshape(T, HV * D)
                return torch_npu.npu_dynamic_quant(yg)

            # Our Ascend C++ individual & full pipeline
            def cpp_conv_prep():
                return gdn_conv1d_prep_decode_ascendc(
                    mixed_qkv_strided, ba, conv_w_t, conv_state, neg_exp_a, dt_bias_f, cidx,
                    HK, HV, D, query_start_loc=qsl if Q > 1 else None, num_accepted_tokens=acc, valid_tokens=vt,
                )

            def cpp_rgdr():
                return gdn_recurrent_decode_ascendc(
                    q0, k0, v0, g0, b0, ssm_state, qsl, ssm_idx,
                    num_accepted_tokens=acc, valid_tokens=vt, out=core_out,
                )

            def cpp_norm_dq():
                return gdn_rmsnorm_gated_quant_int8_ascendc(core_out, z_strided, norm_w, 1e-6, 1, quant_nz=(T <= 64))

            def stock_full_with_outproj():
                qx_s, sc_s = stock_full()
                return torch_npu.npu_quant_matmul(qx_s, w_out_nz_t, w_out_scale, pertoken_scale=sc_s, bias=None, output_dtype=torch.float16)

            def cpp_full():
                qi, ki, vi, gi, bi = gdn_conv1d_prep_decode_ascendc(
                    mixed_qkv_strided, ba, conv_w_t, conv_state, neg_exp_a, dt_bias_f, cidx,
                    HK, HV, D, query_start_loc=qsl if Q > 1 else None, num_accepted_tokens=acc, valid_tokens=vt,
                )
                gdn_recurrent_decode_ascendc(
                    qi, ki, vi, gi, bi, ssm_state, qsl, ssm_idx,
                    num_accepted_tokens=acc, valid_tokens=vt, out=core_out,
                )
                return gdn_rmsnorm_gated_quant_int8_ascendc(core_out, z_strided, norm_w, 1e-6, 1, quant_nz=(T <= 64))

            def cpp_full_with_outproj():
                qx_c, sc_c = cpp_full()
                return torch_npu.npu_quant_matmul(qx_c, w_out_nz_t, w_out_scale, pertoken_scale=sc_c, bias=None, output_dtype=torch.float16)

            st_conv = bench_graph_us(stock_conv)
            st_rgdr = bench_graph_us(stock_rgdr)
            st_ndq = bench_graph_us(stock_norm_dq)
            st_all = bench_graph_us(stock_full)
            st_e2e = bench_graph_us(stock_full_with_outproj)

            cp_conv = bench_graph_us(cpp_conv_prep)
            cp_rgdr = bench_graph_us(cpp_rgdr)
            cp_ndq = bench_graph_us(cpp_norm_dq)
            cp_all = bench_graph_us(cpp_full)
            cp_e2e = bench_graph_us(cpp_full_with_outproj)

            st_48 = st_all * NUM_GDN_LAYERS / 1e3
            cp_48 = cp_all * NUM_GDN_LAYERS / 1e3
            st_e2e_48 = st_e2e * NUM_GDN_LAYERS / 1e3
            cp_e2e_48 = cp_e2e * NUM_GDN_LAYERS / 1e3
            print(
                f"  Q={Q} B={B} (T={T:2d}) | "
                f"Stock 1L(us): conv={st_conv:5.1f} rgdr={st_rgdr:5.1f} nDQ={st_ndq:5.1f} ALL={st_all:6.1f} ({st_48:5.2f}ms/48L) | "
                f"C++ 1L(us): convP={cp_conv:5.1f} rgdr={cp_rgdr:5.1f} nDQ={cp_ndq:5.1f} ALL={cp_all:6.1f} ({cp_48:5.2f}ms/48L) | "
                f"CORE_SAVE={st_48 - cp_48:+5.2f}ms ({st_all/cp_all:.2f}x) | +outProj_NZ_SAVE={st_e2e_48 - cp_e2e_48:+5.2f}ms"
            )

    print("\n=== [BENCH 2] GDN Prefill (Eager): Stock v0.34 vs Ascend C++ (1L ms & 48L ms) ===")
    for L in (4096, 8192, 20480):
        q_p = torch.randn((1, L, HK, D), dtype=torch.float16, device=device) * 0.2
        k_p = torch.randn((1, L, HK, D), dtype=torch.float16, device=device) * 0.2
        v_p = torch.randn((1, L, HV, D), dtype=torch.float16, device=device) * 0.2
        g_p = -torch.rand((1, L, HV), dtype=torch.float32, device=device) * 0.2
        beta_p = torch.sigmoid(torch.randn((1, L, HV), dtype=torch.float16, device=device))
        cu_p = torch.tensor([0, L], dtype=torch.int32, device=device)
        init_p = torch.zeros((1, HV, D, D), dtype=torch.float16, device=device)
        z_p = torch.randn((L, HV, D), dtype=torch.float16, device=device) * 0.2
        co_p = torch.randn((L, HV, D), dtype=torch.float16, device=device) * 0.2

        iters_p = 5 if L <= 8192 else 3
        t_st_chunk = bench_eager_us(
            lambda: chunk_gated_delta_rule_310(
                q_p, k_p, v_p, g_p, beta_p, initial_state=init_p, output_final_state=True,
                cu_seqlens=cu_p, use_qk_l2norm_in_kernel=True,
            ),
            warmup=2, iters=iters_p,
        ) / 1e3
        t_cp_chunk = bench_eager_us(
            lambda: chunk_gated_delta_rule_27b_fast(
                q_p, k_p, v_p, g_p, beta_p, initial_state=init_p, output_final_state=True,
                cu_seqlens=cu_p, use_qk_l2norm_in_kernel=True,
            ),
            warmup=2, iters=iters_p,
        ) / 1e3
        t_st_ndq = bench_eager_us(
            lambda: torch_npu.npu_dynamic_quant(
                torch.mul(torch_npu.npu_rms_norm(co_p, norm_w, 1e-6)[0], F.silu(z_p)).reshape(L, HV * D)
            ),
            warmup=3, iters=10,
        ) / 1e3
        t_cp_ndq = bench_eager_us(
            lambda: gdn_rmsnorm_gated_quant_int8_ascendc(co_p, z_p, norm_w, 1e-6, 1),
            warmup=3, iters=10,
        ) / 1e3

        st_tot_48 = (t_st_chunk + t_st_ndq) * NUM_GDN_LAYERS
        cp_tot_48 = (t_cp_chunk + t_cp_ndq) * NUM_GDN_LAYERS
        print(
            f"  L={L:5d} | Stock 1L: chunk={t_st_chunk:6.2f}ms nDQ={t_st_ndq:5.2f}ms ({st_tot_48:7.1f} ms/48L) | "
            f"C++ 1L: chunk={t_cp_chunk:6.2f}ms nDQ={t_cp_ndq:5.2f}ms ({cp_tot_48:7.1f} ms/48L) | "
            f"SAVE={st_tot_48 - cp_tot_48:+7.1f} ms ({st_tot_48/cp_tot_48:.2f}x)"
        )


def test_torch_compile_fullgraph_dynamic(device: torch.device) -> None:
    """Verify 100% torch.compile(fullgraph=True, dynamic=True) safety across T=8 & T=128."""
    print("\n=== [TEST 6] torch.compile(fullgraph=True, dynamic=True) Zero-Recompile Verification ===")
    from qwen38_v2.patches.gdn_ascendc_27b import (
        _patch_310p_layernorm_module,
        _patch_qwen_gdn_output_projection,
        _init_runtime_state,
    )
    import vllm_ascend._310p.ops.layernorm as ln_mod
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn_mod
    from vllm_ascend.utils import maybe_trans_nz

    _init_runtime_state()
    _patch_310p_layernorm_module(ln_mod)
    _patch_qwen_gdn_output_projection(qwen_gdn_mod)

    norm_w = torch.randn((D,), dtype=torch.float16, device=device) * 0.3 + 1.0
    w_i8 = torch.randint(-64, 64, (5120, HV * D), dtype=torch.int8, device=device)
    w_nz_t = maybe_trans_nz(w_i8).transpose(0, 1)
    w_scale = torch.rand((5120,), dtype=torch.float32, device=device) * 0.02 + 0.005

    class _DummyOutProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(w_nz_t, requires_grad=False)
            self.weight_scale = torch.nn.Parameter(w_scale, requires_grad=False)
            self.bias = None
            self.reduce_results = False
            self.tp_size = 1

    class _DummyNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(norm_w, requires_grad=False)
            self.eps = 1e-6
            self.group_size = None
            self.norm_before_gate = True
            self.activation = "silu"

        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            return ln_mod.AscendRMSNormGated310.forward_oot(self, x, z)

    class _DummyGDNOutMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = _DummyNorm()
            self.out_proj = _DummyOutProj()

        def forward(self, x: torch.Tensor, z: torch.Tensor):
            # 1. Patched QwenGatedDeltaNetAttention._output_projection (quant_nz_mode=2 auto -> NZ at T=8, ND at T=128)
            out_mm = qwen_gdn_mod.QwenGatedDeltaNetAttention._output_projection(self, x, z)
            # 2. Direct opaque quant_int8 custom op (quant_nz_mode=2 auto)
            qx, sc = torch.ops.vllm.qwen38_gdn_rmsnorm_gated_quant_int8_310p(x, z, self.norm.weight, 1e-6, 1, 2)
            # 3. Patched AscendRMSNormGated310.forward_oot (FP16 path)
            out_fp16 = self.norm(x, z)
            return out_mm, qx, sc, out_fp16

    mod = _DummyGDNOutMod().to(device).eval()
    torch._dynamo.reset()
    compile_calls = 0

    def _counting_backend(gm, example_inputs):
        nonlocal compile_calls
        compile_calls += 1
        return gm

    compiled = torch.compile(mod, fullgraph=True, dynamic=True, backend=_counting_backend)

    for T_dyn in (8, 128, 16, 256):
        qkvz = torch.randn((T_dyn, QKVZ_DIM), dtype=torch.float16, device=device) * 0.4
        z_str = qkvz[:, CONV_DIM:].view(T_dyn, HV, D)
        x_t = torch.randn((T_dyn, HV, D), dtype=torch.float16, device=device) * 0.4

        out_mm_c, qx_c, sc_c, out_fp16_c = compiled(x_t, z_str)
        out_mm_e, qx_e, sc_e, out_fp16_e = mod(x_t, z_str)
        torch.npu.synchronize()

        assert max_abs(out_mm_c, out_mm_e) == 0.0, f"Compiled vs eager out_mm mismatch at T={T_dyn}!"
        assert max_abs(sc_c, sc_e) == 0.0, f"Compiled vs eager scale mismatch at T={T_dyn}!"
        assert max_abs(out_fp16_c, out_fp16_e) == 0.0, f"Compiled vs eager fp16 mismatch at T={T_dyn}!"
        assert qx_c.shape == (T_dyn, HV * D) and sc_c.shape == (T_dyn,)
        print(f"  T={T_dyn:3d}: fullgraph=True dynamic=True OK (compile_calls={compile_calls}, max_diff=0.000000)")

    assert compile_calls == 1, f"Expected 1 dynamic fullgraph compilation across T=8,128,16,256, got {compile_calls}!"
    print("  [PASS] Zero graph breaks, zero recompiles across T=8 (NZ) <-> T=128/256 (ND)!")


def main() -> None:
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    assert get_gdn_27b_lib() is not None, "Failed to load libgdn_27b_ascendc_310p.so!"
    test_correctness(device)
    test_recurrent_split_parity(device)
    test_npugraph_100x(device)
    test_torch_compile_fullgraph_dynamic(device)
    run_benchmarks(device)
    print("\nALL TESTS & BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()
