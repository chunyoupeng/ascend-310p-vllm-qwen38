#!/usr/bin/env python3
"""Accuracy (cos >= 0.99999), NPUGraph 100x replay stability, and calibrated
cold-L2 before/after NPUGraph benchmark for libmoe_gdn_ascendc_310p.so on Ascend 310P3.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys

import torch
import torch.nn.functional as F
import torch_npu

torch_npu.npu.set_compile_mode(jit_compile=False)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vllm_ascend.utils import maybe_trans_nz
from vllm_ascend._310p.ops.fla.fused_gdn_gating import fused_gdn_gating_pytorch
from vllm_ascend._310p.ops.fla.l2norm import l2norm_310p
import vllm_ascend.vllm_ascend_C  # noqa: F401

from qwen4.patches.ple_310p import ple_gate as ple_gate_py

DEVICE = torch.device("npu:0")


def load_moe_gdn_lib() -> ctypes.CDLL:
    candidates = [
        os.path.join(_ROOT, "qwen4", "csrc", "libmoe_gdn_ascendc_310p.so"),
        "/work/qwen4/csrc/libmoe_gdn_ascendc_310p.so",
    ]
    lib_path = next((p for p in candidates if os.path.isfile(p)), None)
    if lib_path is None:
        raise FileNotFoundError(f"libmoe_gdn_ascendc_310p.so not found in {candidates}")
    lib = ctypes.CDLL(lib_path)

    lib.launch_gdn_post_conv_prep_fp16.argtypes = [
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # mixed_qkv
        ctypes.c_void_p,  # ba
        ctypes.c_void_p,  # neg_exp_a
        ctypes.c_void_p,  # dt_bias
        ctypes.c_void_p,  # q_out
        ctypes.c_void_p,  # k_out
        ctypes.c_void_p,  # v_out
        ctypes.c_void_p,  # g_out
        ctypes.c_void_p,  # beta_out
        ctypes.c_uint32,  # num_tokens
        ctypes.c_uint32,  # num_k_heads
        ctypes.c_uint32,  # num_v_heads
        ctypes.c_uint32,  # head_dim
        ctypes.c_uint32,  # beta_aligned_elems
        ctypes.c_float,   # eps
        ctypes.c_float,   # softplus_beta
        ctypes.c_float,   # softplus_threshold
    ]
    lib.launch_gdn_post_conv_prep_fp16.restype = ctypes.c_int

    lib.launch_gdn_rmsnorm_gated_fp16.argtypes = [
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # z
        ctypes.c_void_p,  # weight
        ctypes.c_void_p,  # valid_tokens
        ctypes.c_void_p,  # out
        ctypes.c_uint32,  # num_tokens
        ctypes.c_uint32,  # num_heads
        ctypes.c_uint32,  # head_dim
        ctypes.c_uint32,  # z_row_stride
        ctypes.c_uint32,  # z_col_offset
        ctypes.c_float,   # eps
        ctypes.c_uint32,  # act_mode
        ctypes.c_uint32,  # use_valid_mask
    ]
    lib.launch_gdn_rmsnorm_gated_fp16.restype = ctypes.c_int

    lib.launch_moe_routing_fused_fp16.argtypes = [
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # hidden_states
        ctypes.c_void_p,  # router_logits
        ctypes.c_void_p,  # sorted_hidden
        ctypes.c_void_p,  # expanded_row_idx
        ctypes.c_void_p,  # group_list
        ctypes.c_void_p,  # topk_weights
        ctypes.c_uint32,  # num_tokens
        ctypes.c_uint32,  # hidden_size
        ctypes.c_uint32,  # num_experts
        ctypes.c_uint32,  # top_k
        ctypes.c_uint32,  # renormalize
        ctypes.c_float,   # routed_scale
        ctypes.c_uint32,  # weights_aligned_elems
    ]
    lib.launch_moe_routing_fused_fp16.restype = ctypes.c_int

    lib.launch_moe_unpermute_shared_add_fp16.argtypes = [
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # gmm2_out
        ctypes.c_void_p,  # expanded_row_idx
        ctypes.c_void_p,  # topk_weights
        ctypes.c_void_p,  # shared_down
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # w_shared_gate
        ctypes.c_void_p,  # out
        ctypes.c_uint32,  # num_tokens
        ctypes.c_uint32,  # hidden_size
        ctypes.c_uint32,  # top_k
        ctypes.c_uint32,  # has_shared
        ctypes.c_uint32,  # has_shared_gate
    ]
    lib.launch_moe_unpermute_shared_add_fp16.restype = ctypes.c_int

    lib.launch_ple_gate_fp16.argtypes = [
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # key
        ctypes.c_void_p,  # value
        ctypes.c_void_p,  # hidden
        ctypes.c_void_p,  # norm_key_w
        ctypes.c_void_p,  # norm_query_w
        ctypes.c_void_p,  # norm_conv_w
        ctypes.c_void_p,  # gated_out
        ctypes.c_void_p,  # normed_out
        ctypes.c_uint32,  # num_tokens
        ctypes.c_uint32,  # hc_count
        ctypes.c_uint32,  # group_dim
        ctypes.c_float,   # eps
        ctypes.c_float,   # inv_sqrt_dim
    ]
    lib.launch_ple_gate_fp16.restype = ctypes.c_int
    return lib


LIB = load_moe_gdn_lib()


def cos_and_err(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    g = got.detach().cpu().float().reshape(-1)
    r = ref.detach().cpu().float().reshape(-1)
    assert torch.isfinite(g).all(), "Output has NaN/Inf!"
    max_err = float((g - r).abs().max().item()) if g.numel() else 0.0
    if torch.all(g == 0) and torch.all(r == 0):
        return 1.0, 0.0
    cos = float(F.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item())
    return cos, max_err


def assert_parity(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float = 0.99999) -> None:
    cos, err = cos_and_err(got, ref)
    assert cos >= min_cos, f"FAIL {name}: cos={cos:.7f} < {min_cos} (max_err={err:.6f})"
    print(f"  [PASS] {name:38s}: cos={cos:.7f}, max_err={err:.6f}")


# Thin Python wrappers around C ABI
def cpp_gdn_post_conv_prep(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    head_dim: int = 128,
    eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
):
    T = mixed_qkv.shape[0]
    q_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=mixed_qkv.device)
    k_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=mixed_qkv.device)
    v_out = torch.empty((T, num_v_heads, head_dim), dtype=torch.float16, device=mixed_qkv.device)
    g_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=mixed_qkv.device)
    beta_aligned = ((T * num_v_heads + 15) // 16) * 16
    beta_buf = torch.empty((beta_aligned,), dtype=torch.float16, device=mixed_qkv.device)
    stream = torch.npu.current_stream().npu_stream
    rc = LIB.launch_gdn_post_conv_prep_fp16(
        stream,
        mixed_qkv.data_ptr(),
        ba.data_ptr(),
        neg_exp_a.data_ptr(),
        dt_bias.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        g_out.data_ptr(),
        beta_buf.data_ptr(),
        T,
        num_k_heads,
        num_v_heads,
        head_dim,
        beta_aligned,
        eps,
        softplus_beta,
        softplus_threshold,
    )
    assert rc == 0
    return q_out, k_out, v_out, g_out, beta_buf[: T * num_v_heads].view(T, num_v_heads)


def cpp_gdn_rmsnorm_gated(
    x: torch.Tensor,
    z_base: torch.Tensor,
    weight: torch.Tensor,
    *,
    z_row_stride: int | None = None,
    z_col_offset: int = 0,
    eps: float = 1e-6,
    act_mode: int = 0,
    valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, D = x.shape
    out = torch.empty((T, H * D), dtype=torch.float16, device=x.device)
    if z_row_stride is None:
        z_row_stride = H * D
    stream = torch.npu.current_stream().npu_stream
    rc = LIB.launch_gdn_rmsnorm_gated_fp16(
        stream,
        x.data_ptr(),
        z_base.data_ptr(),
        weight.data_ptr(),
        valid_tokens.data_ptr() if valid_tokens is not None else 0,
        out.data_ptr(),
        T,
        H,
        D,
        z_row_stride,
        z_col_offset,
        eps,
        act_mode,
        1 if valid_tokens is not None else 0,
    )
    assert rc == 0
    return out


def cpp_moe_routing_fused(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int = 8,
    renormalize: bool = True,
    routed_scale: float = 1.0,
):
    T, H = hidden_states.shape
    E = router_logits.shape[1]
    total_rows = T * top_k
    idx_aligned = ((total_rows + 7) // 8) * 8
    w_aligned = ((total_rows + 15) // 16) * 16
    sorted_hidden = torch.empty((total_rows, H), dtype=torch.float16, device=hidden_states.device)
    row_idx_buf = torch.empty((idx_aligned,), dtype=torch.int32, device=hidden_states.device)
    group_list = torch.empty((E,), dtype=torch.int64, device=hidden_states.device)
    w_buf = torch.empty((w_aligned,), dtype=torch.float16, device=hidden_states.device)
    stream = torch.npu.current_stream().npu_stream
    rc = LIB.launch_moe_routing_fused_fp16(
        stream,
        hidden_states.data_ptr(),
        router_logits.data_ptr(),
        sorted_hidden.data_ptr(),
        row_idx_buf.data_ptr(),
        group_list.data_ptr(),
        w_buf.data_ptr(),
        T,
        H,
        E,
        top_k,
        1 if renormalize else 0,
        routed_scale,
        w_aligned,
    )
    assert rc == 0
    return sorted_hidden, row_idx_buf[:total_rows], group_list, w_buf[:total_rows].view(T, top_k)


def cpp_moe_unpermute_shared_add(
    gmm2_out: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_down: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    w_shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    T, K = topk_weights.shape
    H = gmm2_out.shape[1]
    out = torch.empty((T, H), dtype=torch.float16, device=gmm2_out.device)
    has_shared = 1 if shared_down is not None else 0
    has_shared_gate = 1 if (shared_down is not None and x is not None and w_shared_gate is not None) else 0
    stream = torch.npu.current_stream().npu_stream
    rc = LIB.launch_moe_unpermute_shared_add_fp16(
        stream,
        gmm2_out.data_ptr(),
        expanded_row_idx.data_ptr(),
        topk_weights.data_ptr(),
        shared_down.data_ptr() if shared_down is not None else 0,
        x.data_ptr() if x is not None else 0,
        w_shared_gate.data_ptr() if w_shared_gate is not None else 0,
        out.data_ptr(),
        T,
        H,
        K,
        has_shared,
        has_shared_gate,
    )
    assert rc == 0
    return out


def cpp_ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float = 1e-6,
):
    T = hidden.shape[0]
    H = value.shape[-1]
    hc = hidden.shape[-1] // H
    gated = torch.empty_like(hidden)
    normed = torch.empty_like(hidden)
    stream = torch.npu.current_stream().npu_stream
    rc = LIB.launch_ple_gate_fp16(
        stream,
        key.data_ptr(),
        value.data_ptr(),
        hidden.data_ptr(),
        norm_key_w.data_ptr(),
        norm_query_w.data_ptr(),
        norm_conv_w.data_ptr(),
        gated.data_ptr(),
        normed.data_ptr(),
        T,
        hc,
        H,
        eps,
        float(H) ** -0.5,
    )
    assert rc == 0
    return gated, normed


# ===========================================================================
# 1. Accuracy Verification Tests (cos >= 0.99999)
# ===========================================================================
def test_accuracy():
    print("\n=== [1] Numerical Parity Tests (target: cos >= 0.99999) ===")
    torch.manual_seed(42)

    # --- 1A. gdn_post_conv_prep_fp16 ---
    for T in (1, 2, 3, 4, 8):
        Hk, Hv, D = 4, 8, 128
        q_dim, k_dim, v_dim = Hk * D, Hk * D, Hv * D
        mixed_qkv = torch.randn((T, q_dim + k_dim + v_dim), dtype=torch.float16, device=DEVICE) * 2.0
        ba = torch.randn((T, 2 * Hv), dtype=torch.float16, device=DEVICE) * 10.0  # spans softplus threshold=20
        A_log = torch.randn((Hv,), dtype=torch.float32, device=DEVICE) * 0.5
        dt_bias = torch.randn((Hv,), dtype=torch.float32, device=DEVICE) * 8.0
        neg_exp_a = (-torch.exp(A_log)).contiguous()

        q_c, k_c, v_c, g_c, b_c = cpp_gdn_post_conv_prep(mixed_qkv, ba, neg_exp_a, dt_bias)

        # FP32 CPU reference
        mq_f = mixed_qkv.cpu().float()
        q_r = mq_f[:, :q_dim].view(T, Hk, D)
        k_r = mq_f[:, q_dim : q_dim + k_dim].view(T, Hk, D)
        v_r = mq_f[:, q_dim + k_dim :].view(T, Hv, D)
        q_r = q_r * torch.rsqrt(q_r.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_r = k_r * torch.rsqrt(k_r.square().sum(dim=-1, keepdim=True) + 1e-6)
        b_in, a_in = ba.cpu().float().split([Hv, Hv], dim=-1)
        x_sp = a_in + dt_bias.cpu().unsqueeze(0)
        sp = torch.where(x_sp <= 20.0, torch.log1p(torch.exp(x_sp.clamp(max=20.0))), x_sp)
        g_r = (-torch.exp(A_log.cpu())).unsqueeze(0) * sp
        beta_r = torch.sigmoid(b_in)

        assert_parity(f"gdn_post_conv Q (T={T})", q_c, q_r)
        assert_parity(f"gdn_post_conv K (T={T})", k_c, k_r)
        assert_parity(f"gdn_post_conv V (T={T})", v_c, v_r)
        assert_parity(f"gdn_post_conv g (T={T})", g_c, g_r)
        assert_parity(f"gdn_post_conv beta (T={T})", b_c, beta_r)

    # Negative-tail softplus accuracy check (bx down to -30 where log1p(exp(bx)) cancels in FP32!)
    Hk, Hv, D = 4, 8, 128
    q_dim, k_dim, v_dim = Hk * D, Hk * D, Hv * D
    ba_neg = torch.zeros((1, 2 * Hv), dtype=torch.float16, device=DEVICE)
    dt_neg = torch.tensor([-30.0, -25.0, -20.0, -15.0, -11.0, -5.0, 0.0, 25.0], dtype=torch.float32, device=DEVICE)
    neg_a_neg = torch.full((Hv,), -1.0, dtype=torch.float32, device=DEVICE)
    mq_1 = torch.randn((1, q_dim + k_dim + v_dim), dtype=torch.float16, device=DEVICE)
    _, _, _, g_neg_c, _ = cpp_gdn_post_conv_prep(mq_1, ba_neg, neg_a_neg, dt_neg)
    g_neg_r = -F.softplus(dt_neg.cpu().double(), beta=1.0, threshold=20.0).float().unsqueeze(0)
    rel_neg = ((g_neg_c.cpu() - g_neg_r).abs() / g_neg_r.abs().clamp(min=1e-12)).max().item()
    assert rel_neg < 1e-3, f"Negative-tail softplus rel_err too high: {rel_neg}"
    print(f"  [PASS] gdn_post_conv neg-tail softplus       : max_rel_err={rel_neg:.6e}")

    # --- 1B. gdn_rmsnorm_gated_fp16 ---
    for T in (1, 4, 8):
        Hv, D = 8, 128
        x = torch.randn((T, Hv, D), dtype=torch.float16, device=DEVICE) * 3.0
        mqz = torch.randn((T, 2048 + Hv * D), dtype=torch.float16, device=DEVICE) * 3.0
        w = torch.randn((D,), dtype=torch.float16, device=DEVICE) * 0.5 + 1.0
        z_slice = mqz[:, 2048:].view(T, Hv, D)

        for act_mode, act_name in ((0, "sigmoid"), (1, "silu")):
            out_c = cpp_gdn_rmsnorm_gated(x, mqz, w, z_row_stride=3072, z_col_offset=2048, act_mode=act_mode)
            xf = x.cpu().float()
            zf = z_slice.cpu().float()
            wf = w.cpu().float()
            yn = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * wf
            gate = torch.sigmoid(zf) if act_mode == 0 else F.silu(zf)
            ref = (yn * gate).reshape(T, Hv * D)
            assert_parity(f"gdn_rmsnorm_gated {act_name} strided T={T}", out_c, ref)

        if T == 4:
            vt = torch.tensor([2], dtype=torch.int32, device=DEVICE)
            out_m = cpp_gdn_rmsnorm_gated(
                x, mqz, w, z_row_stride=3072, z_col_offset=2048, act_mode=0, valid_tokens=vt
            )
            xf = x.cpu().float()
            zf = z_slice.cpu().float()
            wf = w.cpu().float()
            ref_m = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * wf * torch.sigmoid(zf)).reshape(
                T, Hv * D
            )
            ref_m[2:] = 0.0
            assert_parity("gdn_rmsnorm_gated valid_mask(2/4)", out_m, ref_m)

    # --- 1C. moe_routing_fused + gmm1 + swiglu + gmm2 + moe_unpermute_shared_add ---
    H, E, K, I = 2048, 256, 8, 128
    w1 = maybe_trans_nz(torch.randint(-60, 60, (E, 2 * I, H), dtype=torch.int8, device=DEVICE))
    w1_s = torch.rand((E, 2 * I), dtype=torch.float32, device=DEVICE) * 0.01 + 1e-4
    w2 = maybe_trans_nz(torch.randint(-60, 60, (E, H, I), dtype=torch.int8, device=DEVICE))
    w2_s = torch.rand((E, H), dtype=torch.float32, device=DEVICE) * 0.01 + 1e-4
    w_sh_gu = maybe_trans_nz(torch.randn((2 * I, H), dtype=torch.float16, device=DEVICE) * 0.02)
    w_sh_dn = maybe_trans_nz(torch.randn((H, I), dtype=torch.float16, device=DEVICE) * 0.02)
    w_sh_gate_nd = torch.randn((1, H), dtype=torch.float16, device=DEVICE) * 0.05

    for T in (1, 4, 8):
        x = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 0.5
        # Distinct logits so top-8 tie-breaking is unambiguous
        logits = torch.randn((T, E), dtype=torch.float16, device=DEVICE) * 2.0

        # Baseline vllm-ascend MoE path
        tw0, tid0, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, k=K)
        tw_ref = (tw0 / tw0.sum(dim=-1, keepdim=True)).to(torch.float16)
        tid_ref = tid0.to(torch.int32)
        sx_ref, er_ref, et_ref, _ = torch_npu.npu_moe_init_routing_v2(
            x, tid_ref, active_num=T * K, expert_num=E, drop_pad_mode=0,
            active_expert_range=[0, E], quant_mode=-1, row_idx_type=0,
        )
        gl_ref = et_ref.to(torch.int64)
        g1_ref = torch_npu.npu_quant_grouped_matmul_dequant(
            x=sx_ref, quantized_weight=w1, weight_scale=w1_s, group_list=gl_ref, quant_mode="pertoken"
        )
        sw_ref = torch_npu.npu_swiglu(g1_ref)
        g2_ref = torch_npu.npu_quant_grouped_matmul_dequant(
            x=sw_ref, quantized_weight=w2, weight_scale=w2_s, group_list=gl_ref, quant_mode="pertoken"
        )
        ro_ref = torch_npu.npu_moe_token_unpermute(permuted_tokens=g2_ref, sorted_indices=er_ref, probs=tw_ref)
        sh_dn = F.linear(torch_npu.npu_swiglu(F.linear(x, w_sh_gu)), w_sh_dn)
        sh_g = torch.sigmoid(F.linear(x.float(), w_sh_gate_nd.float())).to(torch.float16)
        full_ref = ro_ref + sh_g * sh_dn

        # Our C++ fused MoE routing + unpermute_shared_add path
        sx_c, er_c, gl_c, tw_c = cpp_moe_routing_fused(x, logits, top_k=K, renormalize=True, routed_scale=1.0)
        assert torch.equal(gl_c.cpu(), gl_ref.cpu()), f"group_list mismatch at T={T}!"
        assert_parity(f"moe_routing topk_weights (T={T})", tw_c, tw_ref)

        g1_c = torch_npu.npu_quant_grouped_matmul_dequant(
            x=sx_c, quantized_weight=w1, weight_scale=w1_s, group_list=gl_c, quant_mode="pertoken"
        )
        sw_c = torch_npu.npu_swiglu(g1_c)
        g2_c = torch_npu.npu_quant_grouped_matmul_dequant(
            x=sw_c, quantized_weight=w2, weight_scale=w2_s, group_list=gl_c, quant_mode="pertoken"
        )
        # Also verify standalone unpermute (has_shared=0) matches npu_moe_token_unpermute
        ro_c = cpp_moe_unpermute_shared_add(g2_c, er_c, tw_c)
        assert_parity(f"moe_unpermute_only (T={T})", ro_c, ro_ref)

        # Verify fused unpermute + shared_gate + shared_add
        full_c = cpp_moe_unpermute_shared_add(g2_c, er_c, tw_c, sh_dn, x, w_sh_gate_nd.view(-1))
        assert_parity(f"moe_full_e2e_fused (T={T})", full_c, full_ref)

        # Verify renormalize=False mode too
        _, _, _, tw_noren = cpp_moe_routing_fused(x, logits, top_k=K, renormalize=False, routed_scale=1.5)
        probs_f32 = torch.softmax(logits.cpu().float(), dim=-1)
        tw_noren_ref = torch.topk(probs_f32, k=K, dim=-1).values * 1.5
        assert_parity(f"moe_routing noren scale=1.5 (T={T})", tw_noren, tw_noren_ref)

    # --- 1D. ple_gate_fp16 (including |x|~300 stress!) ---
    for T, scale in ((1, 1.0), (4, 1.0), (4, 100.0)):
        H, hc = 2048, 4
        key = torch.randn((T, hc * H), dtype=torch.float16, device=DEVICE) * scale
        val = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 2.0
        hid = torch.randn((T, hc * H), dtype=torch.float16, device=DEVICE) * scale
        nk_w = torch.randn((hc * H,), dtype=torch.float16, device=DEVICE) * 0.2
        nq_w = torch.randn((hc * H,), dtype=torch.float16, device=DEVICE) * 0.2
        nc_w = torch.randn((hc * H,), dtype=torch.float16, device=DEVICE) * 0.2

        g_c, n_c = cpp_ple_gate(key, val, hid, nk_w, nq_w, nc_w, 1e-6)
        g_r, n_r = ple_gate_py(key.cpu(), val.cpu(), hid.cpu(), nk_w.cpu(), nq_w.cpu(), nc_w.cpu(), 1e-6)
        assert_parity(f"ple_gate gated (T={T}, sc={scale})", g_c, g_r)
        assert_parity(f"ple_gate normed (T={T}, sc={scale})", n_c, n_r)


# ===========================================================================
# 2. NPUGraph Capture + 100x Replay Stability Test
# ===========================================================================
def test_npugraph_100x():
    print("\n=== [2] NPUGraph Capture + 100x Replay Stability ===")
    for T in (1, 4):
        H, E, K, Hk, Hv, D = 2048, 256, 8, 4, 8, 128
        mqkv = torch.randn((T, 2048), dtype=torch.float16, device=DEVICE)
        ba = torch.randn((T, 16), dtype=torch.float16, device=DEVICE)
        neg_exp_a = -torch.exp(torch.randn((Hv,), dtype=torch.float32, device=DEVICE))
        dt_bias = torch.randn((Hv,), dtype=torch.float32, device=DEVICE)
        mqz = torch.randn((T, 3072), dtype=torch.float16, device=DEVICE)
        nw = torch.ones((D,), dtype=torch.float16, device=DEVICE)
        x = torch.randn((T, H), dtype=torch.float16, device=DEVICE)
        logits = torch.randn((T, E), dtype=torch.float16, device=DEVICE)
        gmm2 = torch.randn((T * K, H), dtype=torch.float16, device=DEVICE)
        sh_dn = torch.randn((T, H), dtype=torch.float16, device=DEVICE)
        w_sg = torch.randn((H,), dtype=torch.float16, device=DEVICE) * 0.05
        key = torch.randn((T, 4 * H), dtype=torch.float16, device=DEVICE)
        nk = torch.zeros((4 * H,), dtype=torch.float16, device=DEVICE)

        def run_all():
            q, k, v, g_val, bt = cpp_gdn_post_conv_prep(mqkv, ba, neg_exp_a, dt_bias)
            yn = cpp_gdn_rmsnorm_gated(v, mqz, nw, z_row_stride=3072, z_col_offset=2048, act_mode=0)
            sx, er, gl, tw = cpp_moe_routing_fused(x, logits, top_k=K)
            mo = cpp_moe_unpermute_shared_add(gmm2, er, tw, sh_dn, x, w_sg)
            pg, pn = cpp_ple_gate(key, x, key, nk, nk, nk, 1e-6)
            return q, k, v, g_val, bt, yn, sx, er, gl, tw, mo, pg, pn

        # Warmup & eager reference
        ref_outs = run_all()
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            cap_outs = run_all()
        torch.npu.synchronize()

        for _ in range(100):
            graph.replay()
        torch.npu.synchronize()

        for i, (co, ro) in enumerate(zip(cap_outs, ref_outs)):
            assert torch.equal(co.cpu(), ro.cpu()), f"100x replay mismatch on output #{i} (T={T})!"

        # Mutate inputs in-place and replay once more to verify live graph inputs update outputs
        mqkv.mul_(0.5)
        x.mul_(-0.7)
        logits.neg_()
        graph.replay()
        torch.npu.synchronize()
        ref_mut = run_all()
        torch.npu.synchronize()
        for i, (co, ro) in enumerate(zip(cap_outs, ref_mut)):
            assert torch.equal(co.cpu(), ro.cpu()), f"Mutated input replay mismatch on output #{i} (T={T})!"
        print(f"  [PASS] All 5 C++ kernels captured & 100x replayed + live-mutated bit-exact (T={T})!")


# ===========================================================================
# 3. Calibrated Cold-L2 NPUGraph Before vs After Benchmark
# ===========================================================================
_BASE_US: float | None = None


def get_base_us() -> float:
    global _BASE_US
    if _BASE_US is not None:
        return _BASE_US
    x = torch.zeros((16,), dtype=torch.float16, device=DEVICE)
    g1 = torch.npu.NPUGraph()
    with torch.npu.graph(g1):
        x.add_(0)
    g21 = torch.npu.NPUGraph()
    with torch.npu.graph(g21):
        for _ in range(21):
            x.add_(0)
    torch.npu.synchronize()
    for _ in range(10):
        g1.replay()
        g21.replay()
    torch.npu.synchronize()
    s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    iters = 200
    s.record()
    for _ in range(iters):
        g1.replay()
    e.record()
    torch.npu.synchronize()
    t1 = s.elapsed_time(e) * 1000.0 / iters
    s.record()
    for _ in range(iters):
        g21.replay()
    e.record()
    torch.npu.synchronize()
    t21 = s.elapsed_time(e) * 1000.0 / iters
    op = max(0.0, (t21 - t1) / 20.0)
    _BASE_US = max(0.0, t1 - op)
    return _BASE_US


def bench_graph(fn, unroll: int = 20, iters: int = 100) -> float:
    base = get_base_us()
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(unroll):
            fn()
    torch.npu.synchronize()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.npu.synchronize()
    return max(0.0, (s.elapsed_time(e) * 1000.0 / iters - base) / unroll)


def bench_before_after():
    print("\n=== [3] Calibrated NPUGraph Before vs After (Cold-L2 + Sub-ops) ===")
    for T, label in ((1, "B=1 decode (T=1)"), (4, "MTP=3 verify (T=4)")):
        print(f"\n-------------------- {label} --------------------")
        H, E, K, I = 2048, 256, 8, 128
        Hk, Hv, D = 4, 8, 128
        qkv_dim, z_dim, conv_k = 2048, 1024, 4
        is_spec = T > 1

        # ---- GDN sub-op comparison ----
        mqkv = torch.randn((T, qkv_dim), dtype=torch.float16, device=DEVICE)
        mqz = torch.randn((T, qkv_dim + z_dim), dtype=torch.float16, device=DEVICE)
        ba = torch.randn((T, 2 * Hv), dtype=torch.float16, device=DEVICE)
        b_s, a_s = ba.split([Hv, Hv], dim=-1)
        A_log = torch.randn((Hv,), dtype=torch.float32, device=DEVICE)
        dt_bias = torch.randn((Hv,), dtype=torch.float32, device=DEVICE)
        neg_exp_a = (-torch.exp(A_log)).contiguous()
        core_out = torch.randn((T, Hv, D), dtype=torch.float16, device=DEVICE)
        z_s = mqz[:, qkv_dim:].view(T, Hv, D)
        norm_w = torch.ones((D,), dtype=torch.float16, device=DEVICE)
        vt = torch.tensor([T], dtype=torch.int32, device=DEVICE)

        def py_gdn_prep():
            q, k, v = torch.split(mqkv, [512, 512, 1024], dim=-1)
            fu = torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)], dim=0)
            q1 = l2norm_310p(fu[: T * 512].view(1, T, Hk, D)).squeeze(0).contiguous()
            k1 = l2norm_310p(fu[T * 512 : T * 1024].view(1, T, Hk, D)).squeeze(0).contiguous()
            v1 = fu[T * 1024 :].view(T, Hv, D).contiguous()
            g, bt = fused_gdn_gating_pytorch(A_log, a_s, b_s, dt_bias)
            return q1, k1, v1, g.squeeze(0).contiguous(), bt.squeeze(0).contiguous()

        t_gdn_prep_py = bench_graph(py_gdn_prep)
        t_gdn_prep_cpp = bench_graph(lambda: cpp_gdn_post_conv_prep(mqkv, ba, neg_exp_a, dt_bias))

        def py_gdn_norm():
            y, _ = torch_npu.npu_rms_norm(core_out, norm_w, 1e-6)
            return torch.mul(y, torch.sigmoid(z_s)).flatten(-2)

        t_gdn_norm_py = bench_graph(py_gdn_norm)
        t_gdn_norm_cpp = bench_graph(
            lambda: cpp_gdn_rmsnorm_gated(
                core_out, mqz, norm_w, z_row_stride=3072, z_col_offset=2048, act_mode=0,
                valid_tokens=vt if is_spec else None,
            )
        )

        # ---- Cold-L2 4-layer full GDN ----
        cold_n = 4
        x_g = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 0.1
        wq_c = [maybe_trans_nz(torch.randn((qkv_dim + z_dim, H), dtype=torch.float16, device=DEVICE) * 0.02) for _ in range(cold_n)]
        wba_c = [maybe_trans_nz(torch.randn((2 * Hv, H), dtype=torch.float16, device=DEVICE) * 0.02) for _ in range(cold_n)]
        wo_c = [maybe_trans_nz(torch.randn((H, z_dim), dtype=torch.float16, device=DEVICE) * 0.02) for _ in range(cold_n)]
        cs_c = [torch.zeros((16, conv_k - 1, qkv_dim), dtype=torch.float16, device=DEVICE) for _ in range(cold_n)]
        ss_c = [torch.zeros((16, Hv, D, D), dtype=torch.float16, device=DEVICE) for _ in range(cold_n)]
        cw = torch.randn((conv_k, qkv_dim), dtype=torch.float16, device=DEVICE).contiguous()
        cache_idx = torch.tensor([1], dtype=torch.int32, device=DEVICE)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=DEVICE)
        ssm_idx = torch.tensor([[1, 2, 3, 4][:T]], dtype=torch.int32, device=DEVICE) if is_spec else torch.tensor([1], dtype=torch.int32, device=DEVICE)
        num_acc = torch.tensor([1], dtype=torch.int32, device=DEVICE) if is_spec else None
        core_buf = torch.empty((T, Hv, D), dtype=torch.float16, device=DEVICE)

        def _zero_padded(tensor, valid_tokens):
            tc = tensor.shape[0]
            pos = torch.arange(tc, device=tensor.device, dtype=valid_tokens.dtype)
            vm = (pos < valid_tokens).to(dtype=tensor.dtype).view([tc] + [1] * (tensor.ndim - 1))
            return tensor * vm

        def fn_cold_gdn_py():
            cur = x_g
            for i in range(cold_n):
                mqz0 = F.linear(cur, wq_c[i])
                ba0 = F.linear(cur, wba_c[i])
                mq0, z0 = mqz0.split([qkv_dim, z_dim], dim=-1)
                z0 = z0.reshape(T, Hv, D)
                b0, a0 = ba0.split([Hv, Hv], dim=-1)
                if is_spec:
                    mq0 = _zero_padded(mq0, qsl[-1])
                mq0 = torch.ops._C_ascend.npu_causal_conv1d_310(
                    mq0, cw, bias=None, conv_states=cs_c[i],
                    query_start_loc=qsl if is_spec else None,
                    cache_indices=cache_idx, initial_state_mode=None,
                    num_accepted_tokens=num_acc, activation_mode=1, pad_slot_id=-1, run_mode=1,
                )
                q0, k0, v0 = torch.split(mq0, [512, 512, 1024], dim=-1)
                fu = torch.cat([q0.reshape(-1), k0.reshape(-1), v0.reshape(-1)], dim=0)
                q1 = l2norm_310p(fu[: T * 512].view(1, T, Hk, D))
                k1 = l2norm_310p(fu[T * 512 : T * 1024].view(1, T, Hk, D))
                v1 = fu[T * 1024 :].view(1, T, Hv, D)
                g0, bt0 = fused_gdn_gating_pytorch(A_log, a0, b0, dt_bias)
                fs = ssm_idx.reshape(-1)[:T].to(torch.int32).contiguous()
                asl = (qsl[1:] - qsl[:-1]).to(torch.int32).contiguous()
                ac = torch.where(asl > 0, num_acc[:1].to(torch.int32), torch.zeros_like(asl)).contiguous() if is_spec else None
                co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=q1.squeeze(0).to(torch.float16).contiguous(),
                    key=k1.squeeze(0).to(torch.float16).contiguous(),
                    value=v1.squeeze(0).to(torch.float16).contiguous(),
                    g=g0.squeeze(0).to(torch.float32).contiguous(),
                    gk=None,
                    beta=bt0.squeeze(0).to(torch.float16).contiguous(),
                    state=ss_c[i], actual_seq_lengths=asl, ssm_state_indices=fs,
                    num_accepted_tokens=ac, scale_value=D ** -0.5,
                )
                core_buf[:T] = co
                if is_spec:
                    core_buf.copy_(_zero_padded(core_buf, qsl[-1]))
                yn, _ = torch_npu.npu_rms_norm(core_buf, norm_w, 1e-6)
                yg = torch.mul(yn, torch.sigmoid(z0))
                cur = F.linear(yg.flatten(-2), wo_c[i])
            return cur

        def fn_cold_gdn_cpp():
            cur = x_g
            # Step-cached metadata computed ONCE across all 30 GDN layers!
            fs = ssm_idx.reshape(-1)[:T].to(torch.int32).contiguous()
            asl = (qsl[1:] - qsl[:-1]).to(torch.int32).contiguous()
            ac = torch.where(asl > 0, num_acc[:1].to(torch.int32), torch.zeros_like(asl)).contiguous() if is_spec else None
            valid_tok = qsl[-1:] if is_spec else None
            for i in range(cold_n):
                mqz0 = F.linear(cur, wq_c[i])
                ba0 = F.linear(cur, wba_c[i])
                mq0 = mqz0[:, :qkv_dim]
                mq0 = torch.ops._C_ascend.npu_causal_conv1d_310(
                    mq0, cw, bias=None, conv_states=cs_c[i],
                    query_start_loc=qsl if is_spec else None,
                    cache_indices=cache_idx, initial_state_mode=None,
                    num_accepted_tokens=num_acc, activation_mode=1, pad_slot_id=-1, run_mode=1,
                )
                q1, k1, v1, g0, bt0 = cpp_gdn_post_conv_prep(mq0, ba0, neg_exp_a, dt_bias)
                co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=q1, key=k1, value=v1, g=g0, gk=None, beta=bt0,
                    state=ss_c[i], actual_seq_lengths=asl, ssm_state_indices=fs,
                    num_accepted_tokens=ac, scale_value=D ** -0.5,
                )
                yg = cpp_gdn_rmsnorm_gated(
                    co, mqz0, norm_w, z_row_stride=3072, z_col_offset=2048,
                    act_mode=0, valid_tokens=valid_tok,
                )
                cur = F.linear(yg, wo_c[i])
            return cur

        t_cold_gdn_py = bench_graph(fn_cold_gdn_py, unroll=3) / cold_n
        t_cold_gdn_cpp = bench_graph(fn_cold_gdn_cpp, unroll=3) / cold_n
        del wq_c, wba_c, wo_c, cs_c, ss_c

        print(f"  [GDN] post_conv_prep    : Py {t_gdn_prep_py:6.1f} us -> C++ {t_gdn_prep_cpp:6.1f} us ({t_gdn_prep_py/max(t_gdn_prep_cpp,0.1):.2f}x) | x30 save = {(t_gdn_prep_py-t_gdn_prep_cpp)*30/1000:.2f} ms")
        print(f"  [GDN] rmsnorm_gated     : Py {t_gdn_norm_py:6.1f} us -> C++ {t_gdn_norm_cpp:6.1f} us ({t_gdn_norm_py/max(t_gdn_norm_cpp,0.1):.2f}x) | x30 save = {(t_gdn_norm_py-t_gdn_norm_cpp)*30/1000:.2f} ms")
        print(f"  [GDN] COLD FULL x30     : Py {t_cold_gdn_py*30/1000:6.2f} ms -> C++ {t_cold_gdn_cpp*30/1000:6.2f} ms | SAVE = {(t_cold_gdn_py-t_cold_gdn_cpp)*30/1000:+.2f} ms ({t_cold_gdn_py/max(t_cold_gdn_cpp,0.1):.2f}x)")

        # ---- MoE sub-op & Cold-L2 4-layer full comparison ----
        x_m = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 0.1
        logits = torch.randn((T, E), dtype=torch.float16, device=DEVICE) * 2.0
        gmm2_m = torch.randn((T * K, H), dtype=torch.float16, device=DEVICE) * 0.1
        sh_dn_m = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 0.1
        w_sg_nd = torch.randn((1, H), dtype=torch.float16, device=DEVICE) * 0.02
        w_sg_nz = maybe_trans_nz(w_sg_nd)

        def py_moe_routing():
            tw0, tid0, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, k=K)
            tw1 = (tw0 / tw0.sum(dim=-1, keepdim=True)).to(torch.float16)
            tid1 = tid0.to(torch.int32)
            sx, er, et, _ = torch_npu.npu_moe_init_routing_v2(
                x_m, tid1, active_num=T * K, expert_num=E, drop_pad_mode=0,
                active_expert_range=[0, E], quant_mode=-1, row_idx_type=0,
            )
            return sx, er, et.to(torch.int64), tw1

        sx_d, er_d, gl_d, tw_d = cpp_moe_routing_fused(x_m, logits, top_k=K)
        t_moe_rt_py = bench_graph(py_moe_routing)
        t_moe_rt_cpp = bench_graph(lambda: cpp_moe_routing_fused(x_m, logits, top_k=K))

        def py_moe_unperm_sh():
            ro = torch_npu.npu_moe_token_unpermute(permuted_tokens=gmm2_m, sorted_indices=er_d, probs=tw_d)
            sg = torch.sigmoid(F.linear(x_m, w_sg_nz))
            return ro + sg * sh_dn_m

        t_moe_unp_py = bench_graph(py_moe_unperm_sh)
        t_moe_unp_cpp = bench_graph(
            lambda: cpp_moe_unpermute_shared_add(gmm2_m, er_d, tw_d, sh_dn_m, x_m, w_sg_nd.view(-1))
        )

        # Cold-L2 4-layer full MoE
        w1_c = [maybe_trans_nz(torch.randint(-60, 60, (E, 2 * I, H), dtype=torch.int8, device=DEVICE)) for _ in range(cold_n)]
        w2_c = [maybe_trans_nz(torch.randint(-60, 60, (E, H, I), dtype=torch.int8, device=DEVICE)) for _ in range(cold_n)]
        w1_s = torch.rand((E, 2 * I), dtype=torch.float32, device=DEVICE) * 0.01 + 1e-4
        w2_s = torch.rand((E, H), dtype=torch.float32, device=DEVICE) * 0.01 + 1e-4
        wr_c = [maybe_trans_nz(torch.randn((E, H), dtype=torch.float16, device=DEVICE) * 0.02) for _ in range(cold_n)]
        wsh1_c = [maybe_trans_nz(torch.randn((2 * I, H), dtype=torch.float16, device=DEVICE) * 0.02) for _ in range(cold_n)]
        wsh2_c = [maybe_trans_nz(torch.randn((H, I), dtype=torch.float16, device=DEVICE) * 0.02) for _ in range(cold_n)]

        def fn_cold_moe_py():
            cur = x_m
            for i in range(cold_n):
                lg = F.linear(cur, wr_c[i])
                tw0, tid0, _ = torch_npu.npu_moe_gating_top_k_softmax(lg, k=K)
                tw1 = (tw0 / tw0.sum(dim=-1, keepdim=True)).to(torch.float16)
                tid1 = tid0.to(torch.int32)
                sx, er, et, _ = torch_npu.npu_moe_init_routing_v2(
                    cur, tid1, active_num=T * K, expert_num=E, drop_pad_mode=0,
                    active_expert_range=[0, E], quant_mode=-1, row_idx_type=0,
                )
                gl = et.to(torch.int64)
                h1 = torch_npu.npu_quant_grouped_matmul_dequant(
                    x=sx, quantized_weight=w1_c[i], weight_scale=w1_s, group_list=gl, quant_mode="pertoken"
                )
                h1 = torch_npu.npu_swiglu(h1)
                h2 = torch_npu.npu_quant_grouped_matmul_dequant(
                    x=h1, quantized_weight=w2_c[i], weight_scale=w2_s, group_list=gl, quant_mode="pertoken"
                )
                ro = torch_npu.npu_moe_token_unpermute(permuted_tokens=h2, sorted_indices=er, probs=tw1)
                s_dn = F.linear(torch_npu.npu_swiglu(F.linear(cur, wsh1_c[i])), wsh2_c[i])
                s_g = torch.sigmoid(F.linear(cur, w_sg_nz))
                cur = ro + s_g * s_dn
            return cur

        def fn_cold_moe_cpp():
            cur = x_m
            for i in range(cold_n):
                lg = F.linear(cur, wr_c[i])
                sx, er, gl, tw1 = cpp_moe_routing_fused(cur, lg, top_k=K)
                h1 = torch_npu.npu_quant_grouped_matmul_dequant(
                    x=sx, quantized_weight=w1_c[i], weight_scale=w1_s, group_list=gl, quant_mode="pertoken"
                )
                h1 = torch_npu.npu_swiglu(h1)
                h2 = torch_npu.npu_quant_grouped_matmul_dequant(
                    x=h1, quantized_weight=w2_c[i], weight_scale=w2_s, group_list=gl, quant_mode="pertoken"
                )
                s_dn = F.linear(torch_npu.npu_swiglu(F.linear(cur, wsh1_c[i])), wsh2_c[i])
                cur = cpp_moe_unpermute_shared_add(h2, er, tw1, s_dn, cur, w_sg_nd.view(-1))
            return cur

        t_cold_moe_py = bench_graph(fn_cold_moe_py, unroll=3) / cold_n
        t_cold_moe_cpp = bench_graph(fn_cold_moe_cpp, unroll=3) / cold_n
        del w1_c, w2_c, wr_c, wsh1_c, wsh2_c

        print(f"  [MoE] routing_fused     : Py {t_moe_rt_py:6.1f} us -> C++ {t_moe_rt_cpp:6.1f} us ({t_moe_rt_py/max(t_moe_rt_cpp,0.1):.2f}x) | x40 save = {(t_moe_rt_py-t_moe_rt_cpp)*40/1000:.2f} ms")
        print(f"  [MoE] unperm+sh_gate+add: Py {t_moe_unp_py:6.1f} us -> C++ {t_moe_unp_cpp:6.1f} us ({t_moe_unp_py/max(t_moe_unp_cpp,0.1):.2f}x) | x40 save = {(t_moe_unp_py-t_moe_unp_cpp)*40/1000:.2f} ms")
        print(f"  [MoE] COLD FULL x40     : Py {t_cold_moe_py*40/1000:6.2f} ms -> C++ {t_cold_moe_cpp*40/1000:6.2f} ms | SAVE = {(t_cold_moe_py-t_cold_moe_cpp)*40/1000:+.2f} ms ({t_cold_moe_py/max(t_cold_moe_cpp,0.1):.2f}x)")

        # ---- PLE gate comparison ----
        key = torch.randn((T, 4 * H), dtype=torch.float16, device=DEVICE) * 0.5
        val = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 0.5
        hid = torch.randn((T, 4 * H), dtype=torch.float16, device=DEVICE) * 0.5
        nk = torch.zeros((4 * H,), dtype=torch.float16, device=DEVICE)
        t_ple_py = bench_graph(lambda: ple_gate_py(key, val, hid, nk, nk, nk, 1e-6))
        t_ple_cpp = bench_graph(lambda: cpp_ple_gate(key, val, hid, nk, nk, nk, 1e-6))
        print(f"  [PLE] ple_gate (x1)     : Py {t_ple_py:6.1f} us -> C++ {t_ple_cpp:6.1f} us ({t_ple_py/max(t_ple_cpp,0.1):.2f}x)")


def test_runtime_patch_integration():
    print("\n=== [4] Live vLLM-Ascend Runtime Patch & Custom Op Integration ===")
    # 4A. Verify lazy install_all(eager=False) does not crash & hooks moe_gdn_310p
    from qwen4.patches import moe_gdn_310p, ple_310p, mtp_qwen4_310p

    status = moe_gdn_310p.install_moe_gdn_310p_patches(eager=True)
    assert status.get("moe_gdn_310p") == "ok", f"Unexpected moe_gdn_310p install status: {status}"
    assert hasattr(torch.ops.vllm, "qwen4_gdn_rmsnorm_gated_310p"), "Missing qwen4_gdn_rmsnorm_gated_310p custom op!"
    assert hasattr(torch.ops.vllm, "qwen4_moe_fused_310p"), "Missing qwen4_moe_fused_310p custom op!"

    # Verify custom op qwen4_gdn_rmsnorm_gated_310p directly (and inside NPUGraph)
    T, Hv, D = 4, 8, 128
    x = torch.randn((T, Hv, D), dtype=torch.float16, device=DEVICE) * 2.0
    mqz = torch.randn((T, 2048 + Hv * D), dtype=torch.float16, device=DEVICE) * 2.0
    z_strided = mqz[:, 2048:].view(T, Hv, D)
    w = torch.randn((D,), dtype=torch.float16, device=DEVICE) * 0.5 + 1.0
    got_op = torch.ops.vllm.qwen4_gdn_rmsnorm_gated_310p(x, z_strided, w, 1e-6, 0)
    xf, zf, wf = x.cpu().float(), z_strided.cpu().float(), w.cpu().float()
    ref_op = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * wf * torch.sigmoid(zf)
    assert_parity("custom_op qwen4_gdn_rmsnorm_gated", got_op, ref_op)

    # Verify ple_310p.ple_gate automatically dispatches to native C++ kernel with cos >= 0.99999
    H, hc = 2048, 4
    key = torch.randn((T, hc * H), dtype=torch.float16, device=DEVICE) * 5.0
    val = torch.randn((T, H), dtype=torch.float16, device=DEVICE) * 2.0
    hid = torch.randn((T, hc * H), dtype=torch.float16, device=DEVICE) * 5.0
    nk = torch.randn((hc * H,), dtype=torch.float16, device=DEVICE) * 0.1
    nq = torch.randn((hc * H,), dtype=torch.float16, device=DEVICE) * 0.1
    nc = torch.randn((hc * H,), dtype=torch.float16, device=DEVICE) * 0.1
    g_got, n_got = ple_310p.ple_gate(key, val, hid, nk, nq, nc, 1e-6)
    g_ref, n_ref = ple_310p.ple_gate(key.cpu(), val.cpu(), hid.cpu(), nk.cpu(), nq.cpu(), nc.cpu(), 1e-6)
    assert_parity("ple_310p.ple_gate (wired C++) gated", g_got, g_ref)
    assert_parity("ple_310p.ple_gate (wired C++) normed", n_got, n_ref)

    # Verify AscendGatedDeltaNetAttention310, AscendRMSNormGated310, AscendMoERunner310 patched flags
    import vllm_ascend._310p.attention.gdn_310 as gdn_mod
    import vllm_ascend._310p.ops.layernorm as ln_mod
    import vllm_ascend._310p.fused_moe.fused_moe as moe_mod

    assert getattr(gdn_mod.AscendGatedDeltaNetAttention310, "_qwen4_moe_gdn_310p_patched", False)
    assert getattr(ln_mod.AscendRMSNormGated310, "_qwen4_moe_gdn_310p_patched", False)
    assert getattr(moe_mod.AscendMoERunner310, "_qwen4_moe_gdn_310p_patched", False)

    # Verify mtp_qwen4_310p cached safe copies & tail neutralization work for B=1 and B=4
    dst1 = torch.full((16,), 99, dtype=torch.int32, device=DEVICE)
    src1 = torch.tensor([11, 22, 33, 44], dtype=torch.int32, device=DEVICE)
    mtp_qwen4_310p._safe_copy_1d_npu(dst1, src1, 4)
    mtp_qwen4_310p._neutralize_tail_1d_npu(dst1, 4, -1)
    assert dst1[:4].cpu().tolist() == [11, 22, 33, 44]
    assert all(v == -1 for v in dst1[4:].cpu().tolist())
    dst2 = torch.zeros((16, 4), dtype=torch.int32, device=DEVICE)
    mtp_qwen4_310p._safe_copy_col_2d_npu(dst2, 2, src1, 4)
    assert dst2[:4, 2].cpu().tolist() == [11, 22, 33, 44]
    assert dst2[:4, 0].cpu().sum().item() == 0

    # Verify host ABI guard rejects invalid shapes cleanly (returns -1 without launching)
    assert LIB.launch_gdn_post_conv_prep_fp16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 8, 64, 16, 1e-6, 1.0, 20.0) == -1
    assert LIB.launch_moe_routing_fused_fp16(0, 0, 0, 0, 0, 0, 0, 64, 2048, 256, 8, 1, 1.0, 512) == -1
    assert LIB.launch_gdn_rmsnorm_gated_fp16(0, 0, 0, 0, 0, 0, 1, 8, 128, 3070, 0, 1e-6, 0, 0) == -1
    print("  [PASS] All live runtime patches, custom ops, ABI guards, and MTP tail-neutralization verified!")


if __name__ == "__main__":
    test_accuracy()
    test_npugraph_100x()
    test_runtime_patch_integration()
    bench_before_after()
    print("\nALL TESTS PASSED!")
