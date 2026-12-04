# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 native Ascend C++ (dav-m200) fused MoE, GDN, and PLE ops for Qwen4-35B-A3B.

Loads ``libmoe_gdn_ascendc_310p.so`` (compiled from ``qwen4/csrc/moe_gdn_ascendc_310p.cpp``)
and wires 5 UB-resident single-launch kernels cleanly into vLLM-Ascend with full
``torch.compile`` custom-op & ACLGraph capture/replay compatibility:

1. **GDN (30 layers/step)**:
   - ``gdn_post_conv_prep_fp16``: replaces ``rearrange_mixed_qkv`` + 15-op
     ``fused_gdn_gating_pytorch`` + 2x ``l2norm_310p`` + ``.contiguous()`` with
     ONE 8-core Ascend C++ kernel (zero-copy ``ba`` slice detection, cached
     ``-exp(A_log)`` and ``dt_bias`` FP32, and per-step ``rgdr`` metadata caching
     shared across all 30 GDN layers).
   - ``gdn_rmsnorm_gated_fp16``: replaces ``npu_rms_norm`` + ``sigmoid``/``silu``
     + ``mul`` in ``AscendRMSNormGated310`` with ONE 8-core Ascend C++ kernel
     supporting zero-copy strided ``z`` directly from ``mixed_qkvz``.
2. **MoE (40 target + 1 MTP layers/step)**:
   - ``moe_routing_fused_fp16``: replaces ``npu_moe_gating_top_k_softmax`` +
     renorm/cast + ``npu_moe_init_routing_v2`` + ``.to(int64)`` with ONE kernel
     for decode/MTP batches (``T <= 32, E <= 256, K <= 8``).
   - ``moe_unpermute_shared_add_fp16``: replaces ``npu_moe_token_unpermute`` +
     ``shared_expert_gate`` linear/sigmoid + ``mul`` + ``routed + shared`` add
     with ONE 8-core column-tiled kernel.
   - Larger prefill batches (``T > 32``) seamlessly fall back to standard 310P path.
3. **PLE (1 layer/step)**:
   - ``ple_gate_fp16``: exported helper consumed by ``ple_310p.ple_gate`` (9.8x
     faster at T=1, 6.8x faster at T=4).

Controlled by ``QWEN4_MOE_GDN_ASCENDC=1`` (default enabled when ``.so`` exists).
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import sys
import types
from functools import cache
from typing import Any

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_INSTALLED = False
_MAX_FUSED_MOE_TOKENS = 32
_MAX_FUSED_MOE_EXPERTS = 256
_MAX_FUSED_MOE_TOPK = 8


def _is_enabled() -> bool:
    return os.getenv("QWEN4_MOE_GDN_ASCENDC", "1") == "1"


def _find_lib_path() -> str | None:
    env_path = os.getenv("QWEN4_MOE_GDN_LIB", "")
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        env_path,
        os.path.join(here, "..", "csrc", "libmoe_gdn_ascendc_310p.so"),
        os.path.join(here, "libmoe_gdn_ascendc_310p.so"),
        "/home/models/qwen4_work/csrc/libmoe_gdn_ascendc_310p.so",
        "/work/qwen4/csrc/libmoe_gdn_ascendc_310p.so",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


@cache
def get_moe_gdn_lib() -> ctypes.CDLL | None:
    """Load and bind ``libmoe_gdn_ascendc_310p.so`` once (or return None)."""
    if not _is_enabled():
        return None
    path = _find_lib_path()
    if path is None:
        logger.debug("libmoe_gdn_ascendc_310p.so not found; falling back to PyTorch 310P ops.")
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.launch_gdn_post_conv_prep_fp16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.launch_gdn_post_conv_prep_fp16.restype = ctypes.c_int

        lib.launch_gdn_rmsnorm_gated_fp16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.launch_gdn_rmsnorm_gated_fp16.restype = ctypes.c_int

        lib.launch_moe_routing_fused_fp16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
        ]
        lib.launch_moe_routing_fused_fp16.restype = ctypes.c_int

        lib.launch_moe_unpermute_shared_add_fp16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.launch_moe_unpermute_shared_add_fp16.restype = ctypes.c_int

        lib.launch_ple_gate_fp16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.launch_ple_gate_fp16.restype = ctypes.c_int

        logger.info("Loaded native Ascend C++ MoE/GDN/PLE library: %s", path)
        return lib
    except Exception as exc:
        logger.warning("Failed to load %s (%s); falling back to PyTorch 310P ops.", path, exc)
        return None


@cache
def _acl_capture_fn():
    try:
        lib = ctypes.CDLL("libascendcl.so")
        if hasattr(lib, "aclmdlRICaptureGetInfo"):
            lib.aclmdlRICaptureGetInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.aclmdlRICaptureGetInfo.restype = ctypes.c_int
            return lib.aclmdlRICaptureGetInfo
    except Exception:
        pass
    return None


def _is_npu_capturing(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    fn = _acl_capture_fn()
    if fn is not None:
        try:
            status = ctypes.c_int(0)
            model_ri = ctypes.c_void_p(0)
            stream_ptr = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            if fn(stream_ptr, ctypes.byref(status), ctypes.byref(model_ri)) == 0:
                return status.value == 1
        except Exception:
            pass
    return False


# ---------------------------------------------------------------------------
# Low-level C++ kernel launchers (direct stream execution, ACLGraph-safe)
# ---------------------------------------------------------------------------


def gdn_post_conv_prep_ascendc(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = get_moe_gdn_lib()
    assert lib is not None
    T = int(mixed_qkv.shape[0])
    device = mixed_qkv.device
    q_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=device)
    k_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=device)
    v_out = torch.empty((T, num_v_heads, head_dim), dtype=torch.float16, device=device)
    g_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=device)
    beta_aligned = ((T * num_v_heads + 15) // 16) * 16
    beta_buf = torch.empty((beta_aligned,), dtype=torch.float16, device=device)
    stream = torch.npu.current_stream().npu_stream
    rc = lib.launch_gdn_post_conv_prep_fp16(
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
        float(eps),
        float(softplus_beta),
        float(softplus_threshold),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_post_conv_prep_fp16 failed with rc={rc}")
    return q_out, k_out, v_out, g_out, beta_buf[: T * num_v_heads].view(T, num_v_heads)


def gdn_rmsnorm_gated_ascendc(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    act_mode: int,
    valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    lib = get_moe_gdn_lib()
    assert lib is not None
    orig_shape = x.shape
    D = int(x.shape[-1])
    if x.ndim == 2:
        T = int(x.shape[0])
        H = 1
        x_contig = x if x.is_contiguous() else x.contiguous()
        if z.ndim == 2 and z.stride(-1) == 1 and (z.stride(0) % 16 == 0):
            z_ptr = z.data_ptr()
            z_row_stride = int(z.stride(0))
        else:
            z_c = z.contiguous()
            z_ptr = z_c.data_ptr()
            z_row_stride = D
    else:
        # [T, Hv, D]
        T = int(x.shape[0])
        H = int(x.shape[1])
        x_contig = x if x.is_contiguous() else x.contiguous()
        # Zero-copy detection for strided view z = mixed_qkvz[:, qkv_dim:].reshape(T, Hv, D)
        if z.ndim == 3 and z.stride(2) == 1 and z.stride(1) == D and (z.stride(0) % 16 == 0):
            z_ptr = z.data_ptr()
            z_row_stride = int(z.stride(0))
        else:
            z_c = z.contiguous()
            z_ptr = z_c.data_ptr()
            z_row_stride = H * D

    w_c = weight if (weight.dtype == torch.float16 and weight.is_contiguous()) else weight.to(torch.float16).contiguous()
    out = torch.empty((T, H, D), dtype=torch.float16, device=x.device)
    stream = torch.npu.current_stream().npu_stream
    rc = lib.launch_gdn_rmsnorm_gated_fp16(
        stream,
        x_contig.data_ptr(),
        z_ptr,
        w_c.data_ptr(),
        valid_tokens.data_ptr() if valid_tokens is not None else 0,
        out.data_ptr(),
        T,
        H,
        D,
        z_row_stride,
        0,
        float(eps),
        int(act_mode),
        1 if valid_tokens is not None else 0,
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_rmsnorm_gated_fp16 failed with rc={rc}")
    return out.view(orig_shape)


def moe_routing_fused_ascendc(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    routed_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = get_moe_gdn_lib()
    assert lib is not None
    T, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    E = int(router_logits.shape[1])
    total_rows = T * top_k
    idx_aligned = ((total_rows + 7) // 8) * 8
    w_aligned = ((total_rows + 15) // 16) * 16
    device = hidden_states.device
    h_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    lg_c = (
        router_logits
        if (router_logits.dtype == torch.float16 and router_logits.is_contiguous())
        else router_logits.to(torch.float16).contiguous()
    )
    sorted_hidden = torch.empty((total_rows, H), dtype=torch.float16, device=device)
    row_idx_buf = torch.empty((idx_aligned,), dtype=torch.int32, device=device)
    group_list = torch.empty((E,), dtype=torch.int64, device=device)
    w_buf = torch.empty((w_aligned,), dtype=torch.float16, device=device)
    stream = torch.npu.current_stream().npu_stream
    rc = lib.launch_moe_routing_fused_fp16(
        stream,
        h_c.data_ptr(),
        lg_c.data_ptr(),
        sorted_hidden.data_ptr(),
        row_idx_buf.data_ptr(),
        group_list.data_ptr(),
        w_buf.data_ptr(),
        T,
        H,
        E,
        top_k,
        1 if renormalize else 0,
        float(routed_scale),
        w_aligned,
    )
    if rc != 0:
        raise RuntimeError(f"launch_moe_routing_fused_fp16 failed with rc={rc}")
    return sorted_hidden, row_idx_buf[:total_rows], group_list, w_buf[:total_rows].view(T, top_k)


def moe_unpermute_shared_add_ascendc(
    gmm2_out: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_down: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    w_shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    lib = get_moe_gdn_lib()
    assert lib is not None
    T, K = int(topk_weights.shape[0]), int(topk_weights.shape[1])
    H = int(gmm2_out.shape[1])
    out = torch.empty((T, H), dtype=torch.float16, device=gmm2_out.device)
    has_shared = 1 if shared_down is not None else 0
    has_shared_gate = 1 if (shared_down is not None and x is not None and w_shared_gate is not None) else 0
    g2_c = gmm2_out if gmm2_out.is_contiguous() else gmm2_out.contiguous()
    sh_c = shared_down if (shared_down is None or shared_down.is_contiguous()) else shared_down.contiguous()
    x_c = x if (x is None or x.is_contiguous()) else x.contiguous()
    stream = torch.npu.current_stream().npu_stream
    rc = lib.launch_moe_unpermute_shared_add_fp16(
        stream,
        g2_c.data_ptr(),
        expanded_row_idx.data_ptr(),
        topk_weights.data_ptr(),
        sh_c.data_ptr() if sh_c is not None else 0,
        x_c.data_ptr() if x_c is not None else 0,
        w_shared_gate.data_ptr() if w_shared_gate is not None else 0,
        out.data_ptr(),
        T,
        H,
        K,
        has_shared,
        has_shared_gate,
    )
    if rc != 0:
        raise RuntimeError(f"launch_moe_unpermute_shared_add_fp16 failed with rc={rc}")
    return out


def ple_gate_ascendc(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fast Ascend C++ PLE gate; returns None if ineligible or .so unavailable."""
    lib = get_moe_gdn_lib()
    if lib is None:
        return None
    if (
        hidden.device.type != "npu"
        or hidden.dtype != torch.float16
        or key.dtype != torch.float16
        or value.dtype != torch.float16
    ):
        return None
    T = int(hidden.shape[0])
    H = int(value.shape[-1])
    if T == 0 or H == 0 or (H % 16 != 0) or (int(hidden.shape[-1]) % H != 0):
        return None
    hc = int(hidden.shape[-1]) // H
    if (
        int(norm_key_w.numel()) != hc * H
        or int(norm_query_w.numel()) != hc * H
        or int(norm_conv_w.numel()) != hc * H
    ):
        return None

    k_c = key if key.is_contiguous() else key.contiguous()
    v_c = value if value.is_contiguous() else value.contiguous()
    h_c = hidden if hidden.is_contiguous() else hidden.contiguous()
    nk_c = norm_key_w if (norm_key_w.dtype == torch.float16 and norm_key_w.is_contiguous()) else norm_key_w.to(torch.float16).contiguous()
    nq_c = norm_query_w if (norm_query_w.dtype == torch.float16 and norm_query_w.is_contiguous()) else norm_query_w.to(torch.float16).contiguous()
    nc_c = norm_conv_w if (norm_conv_w.dtype == torch.float16 and norm_conv_w.is_contiguous()) else norm_conv_w.to(torch.float16).contiguous()

    gated = torch.empty_like(h_c)
    normed = torch.empty_like(h_c)
    stream = torch.npu.current_stream().npu_stream
    rc = lib.launch_ple_gate_fp16(
        stream,
        k_c.data_ptr(),
        v_c.data_ptr(),
        h_c.data_ptr(),
        nk_c.data_ptr(),
        nq_c.data_ptr(),
        nc_c.data_ptr(),
        gated.data_ptr(),
        normed.data_ptr(),
        T,
        hc,
        H,
        float(eps),
        float(H) ** -0.5,
    )
    if rc != 0:
        return None
    return gated, normed


# ---------------------------------------------------------------------------
# Opaque torch.compile Custom Ops (torch.ops.vllm.qwen4_*_310p)
# ---------------------------------------------------------------------------


def _register_custom_ops_if_vllm_available() -> None:
    try:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import get_layer_from_name
        from vllm.utils.torch_utils import (
            LayerNameType,
            _resolve_layer_name,
            direct_register_custom_op,
        )
    except ImportError:
        return

    if not hasattr(torch.ops.vllm, "qwen4_gdn_rmsnorm_gated_310p"):
        def _gdn_rmsnorm_gated_op(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            act_mode: int,
        ) -> torch.Tensor:
            if get_moe_gdn_lib() is not None and x.device.type == "npu" and x.dtype == torch.float16 and z.dtype == torch.float16:
                return gdn_rmsnorm_gated_ascendc(x, z, weight, eps, act_mode)
            y, _ = torch_npu.npu_rms_norm(x, weight, eps)
            g = torch.sigmoid(z) if act_mode == 0 else F.silu(z)
            return torch.mul(y, g)

        def _gdn_rmsnorm_gated_fake(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            act_mode: int,
        ) -> torch.Tensor:
            del z, weight, eps, act_mode
            return x.new_empty(x.shape)

        direct_register_custom_op(
            op_name="qwen4_gdn_rmsnorm_gated_310p",
            op_func=_gdn_rmsnorm_gated_op,
            fake_impl=_gdn_rmsnorm_gated_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

    if not hasattr(torch.ops.vllm, "qwen4_moe_fused_310p"):
        def _qwen4_moe_fused_op(
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            shared_experts_input: torch.Tensor | None,
            input_ids: torch.Tensor | None,
            layer_name: LayerNameType,
            hidden_dim_unpadded: int,
        ) -> torch.Tensor:
            del hidden_dim_unpadded
            runner = get_layer_from_name(_resolve_layer_name(layer_name))
            return _run_fused_moe_310p_or_fallback(
                runner, hidden_states, router_logits, shared_experts_input, input_ids
            )

        def _qwen4_moe_fused_fake(
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            shared_experts_input: torch.Tensor | None,
            input_ids: torch.Tensor | None,
            layer_name: LayerNameType,
            hidden_dim_unpadded: int,
        ) -> torch.Tensor:
            del router_logits, shared_experts_input, input_ids, layer_name
            if hidden_dim_unpadded > 0:
                return hidden_states.new_empty((*hidden_states.shape[:-1], hidden_dim_unpadded))
            return torch.empty_like(hidden_states)

        # Expose LayerNameType in module globals so torch.library.infer_schema
        # resolves PEP 563 stringified annotations cleanly.
        globals()["LayerNameType"] = LayerNameType

        direct_register_custom_op(
            op_name="qwen4_moe_fused_310p",
            op_func=_qwen4_moe_fused_op,
            fake_impl=_qwen4_moe_fused_fake,
            mutates_args=[],
            tags=(torch.Tag.needs_fixed_stride_order,),
        )


# ---------------------------------------------------------------------------
# 1. GDN Runtime Patch (30 layers/step): step-cached meta + C++ post-conv prep
#    + C++ RMSNormGated
# ---------------------------------------------------------------------------


def _get_step_cache(forward_context: Any) -> dict[Any, Any]:
    cache_d = getattr(forward_context, "_gdn_310_step_cache", None)
    if cache_d is None:
        cache_d = {}
        forward_context._gdn_310_step_cache = cache_d
    return cache_d


def _zero_padded_tokens_cached(
    tensor: torch.Tensor,
    valid_tokens: torch.Tensor,
    token_dim: int,
    step_cache: dict[Any, Any],
) -> torch.Tensor:
    if tensor.numel() == 0:
        return tensor
    token_count = int(tensor.shape[token_dim])
    if token_count == 0:
        return tensor
    key = ("vm", valid_tokens.data_ptr(), token_count, tensor.dtype)
    mask_1d = step_cache.get(key)
    if mask_1d is None:
        positions = torch.arange(token_count, device=tensor.device, dtype=valid_tokens.dtype)
        mask_1d = (positions < valid_tokens.to(device=tensor.device)).to(dtype=tensor.dtype)
        step_cache[key] = mask_1d
    mask_shape = [1] * tensor.ndim
    mask_shape[token_dim] = token_count
    return tensor * mask_1d.reshape(mask_shape)


def _get_or_cache_gdn_params(layer: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    neg_exp_a = getattr(layer, "_qwen4_neg_exp_a_f32", None)
    dt_bias_f = getattr(layer, "_qwen4_dt_bias_f32", None)
    conv_w_t = getattr(layer, "_qwen4_conv_w_t", None)
    if neg_exp_a is None or dt_bias_f is None or conv_w_t is None:
        neg_exp_a = (-torch.exp(layer.A_log.detach().float())).contiguous()
        dt_bias_f = layer.dt_bias.detach().float().contiguous()
        cw = layer.conv1d.weight.detach()
        conv_w_t = cw.view(cw.size(0), cw.size(2)).transpose(0, 1).contiguous()
        if not _is_npu_capturing(neg_exp_a.device):
            layer._qwen4_neg_exp_a_f32 = neg_exp_a
            layer._qwen4_dt_bias_f32 = dt_bias_f
            layer._qwen4_conv_w_t = conv_w_t
    return neg_exp_a, dt_bias_f, conv_w_t


def _pack_ba_zero_copy(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    Hv = int(b.shape[-1])
    if (
        b.dtype == torch.float16
        and a.dtype == torch.float16
        and b.ndim == 2
        and a.ndim == 2
        and b.stride(0) == 2 * Hv
        and b.stride(1) == 1
        and a.stride(0) == 2 * Hv
        and a.stride(1) == 1
        and b.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
        and a.storage_offset() == b.storage_offset() + Hv
    ):
        # Zero-copy view of the underlying contiguous [T, 2*Hv] ba tensor!
        return b
    return torch.cat((b.to(torch.float16), a.to(torch.float16)), dim=-1).contiguous()


def _get_cached_rgdr_meta(
    step_cache: dict[Any, Any],
    ssm_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    total_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    key = (
        "rgdr_meta",
        ssm_state_indices.data_ptr(),
        tuple(ssm_state_indices.shape),
        cu_seqlens.data_ptr(),
        tuple(cu_seqlens.shape),
        num_accepted_tokens.data_ptr() if num_accepted_tokens is not None else 0,
        total_tokens,
    )
    cached = step_cache.get(key)
    if cached is not None:
        return cached

    if ssm_state_indices.ndim == 1:
        flat_state_indices = ssm_state_indices[:total_tokens].to(torch.int32).contiguous()
    else:
        num_seqs = int(cu_seqlens.shape[0]) - 1
        flat_state_indices = ssm_state_indices[:num_seqs].reshape(-1)[:total_tokens].to(torch.int32).contiguous()

    actual_seq_lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32).contiguous()
    accepted_tokens = None
    if num_accepted_tokens is not None:
        acc = num_accepted_tokens[: actual_seq_lengths.shape[0]].to(torch.int32).contiguous()
        accepted_tokens = torch.where(actual_seq_lengths > 0, acc, torch.zeros_like(acc)).contiguous()

    res = (flat_state_indices, actual_seq_lengths, accepted_tokens)
    step_cache[key] = res
    return res


def _patch_310p_gdn_module(gdn_mod: types.ModuleType) -> None:
    cls = getattr(gdn_mod, "AscendGatedDeltaNetAttention310", None)
    if cls is None or cls.__dict__.get("_qwen4_moe_gdn_310p_patched", False):
        return

    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector
    from vllm_ascend.utils import enable_sp

    orig_forward_core = cls._forward_core

    @functools.wraps(orig_forward_core)
    def _forward_core_ascendc(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        lib = get_moe_gdn_lib()
        if lib is None or mixed_qkv.dtype != torch.float16 or mixed_qkv.device.type != "npu":
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        assert isinstance(attn_metadata, dict)
        meta = attn_metadata[self.prefix]
        assert isinstance(meta, GDNAttentionMetadata)

        # Fast path: pure decode OR pure uniform spec decode (zero prefill, zero mixed)
        is_pure_decode = (
            meta.spec_sequence_masks is None
            and meta.num_prefills == 0
            and meta.num_decodes > 0
        )
        is_pure_spec = (
            meta.spec_sequence_masks is not None
            and meta.num_prefills == 0
            and meta.num_decodes == 0
        )
        if (
            not (is_pure_decode or is_pure_spec)
            or self.head_k_dim != self.head_v_dim
            or (self.head_k_dim % 16 != 0)
            or enable_sp()
        ):
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        num_actual_tokens = int(meta.num_actual_tokens)
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        head_dim = int(self.head_k_dim)
        if num_v_heads > 32 or (num_v_heads % 8 != 0):
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        step_cache = _get_step_cache(forward_context)
        neg_exp_a, dt_bias_f, conv_w_t = _get_or_cache_gdn_params(self)
        conv_state = self.kv_cache[0]
        ssm_state = self.kv_cache[1]
        activation_num = 1 if self.activation else 0

        if is_pure_spec:
            spec_meta = meta.spec_decode_metadata.spec_causal_conv1d
            spec_qsl = spec_meta.query_start_loc
            spec_valid_tokens = spec_qsl[-1]
            num_spec = int(meta.num_spec_decodes)
            mq = _zero_padded_tokens_cached(mixed_qkv[:num_actual_tokens], spec_valid_tokens, 0, step_cache)
            mq = torch.ops._C_ascend.npu_causal_conv1d_310(
                mq,
                conv_w_t,
                bias=self.conv1d.bias,
                conv_states=conv_state,
                query_start_loc=spec_qsl[: num_spec + 1],
                cache_indices=spec_meta.cache_indices[:num_spec],
                initial_state_mode=None,
                num_accepted_tokens=spec_meta.num_accepted_tokens[:num_spec],
                activation_mode=activation_num,
                pad_slot_id=PAD_SLOT_ID,
                run_mode=1,
            )
            ba_in = _pack_ba_zero_copy(b[:num_actual_tokens], a[:num_actual_tokens])
            q_in, k_in, v_in, g_in, beta_in = gdn_post_conv_prep_ascendc(
                mq, ba_in, neg_exp_a, dt_bias_f, num_k_heads, num_v_heads, head_dim
            )
            fs, asl, ac = _get_cached_rgdr_meta(
                step_cache,
                meta.spec_state_indices_tensor[:num_spec],
                meta.spec_query_start_loc[: num_spec + 1],
                spec_meta.num_accepted_tokens[:num_spec],
                num_actual_tokens,
            )
            co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                query=q_in,
                key=k_in,
                value=v_in,
                g=g_in,
                gk=None,
                beta=beta_in,
                state=ssm_state,
                actual_seq_lengths=asl,
                ssm_state_indices=fs,
                num_accepted_tokens=ac,
                scale_value=head_dim ** -0.5,
            )
            core_attn_out[:num_actual_tokens] = co
            core_attn_out.copy_(_zero_padded_tokens_cached(core_attn_out, spec_valid_tokens, 0, step_cache))
        else:
            num_decodes = int(meta.num_decodes)
            mq = torch.ops._C_ascend.npu_causal_conv1d_310(
                mixed_qkv[:num_decodes],
                conv_w_t,
                bias=self.conv1d.bias,
                conv_states=conv_state,
                query_start_loc=None,
                cache_indices=meta.non_spec_state_indices_tensor[:num_decodes],
                initial_state_mode=None,
                num_accepted_tokens=None,
                activation_mode=activation_num,
                pad_slot_id=PAD_SLOT_ID,
                run_mode=1,
            )
            ba_in = _pack_ba_zero_copy(b[:num_decodes], a[:num_decodes])
            q_in, k_in, v_in, g_in, beta_in = gdn_post_conv_prep_ascendc(
                mq, ba_in, neg_exp_a, dt_bias_f, num_k_heads, num_v_heads, head_dim
            )
            fs, asl, ac = _get_cached_rgdr_meta(
                step_cache,
                meta.non_spec_state_indices_tensor[:num_decodes],
                meta.non_spec_query_start_loc[: num_decodes + 1],
                None,
                num_decodes,
            )
            co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                query=q_in,
                key=k_in,
                value=v_in,
                g=g_in,
                gk=None,
                beta=beta_in,
                state=ssm_state,
                actual_seq_lengths=asl,
                ssm_state_indices=fs,
                num_accepted_tokens=ac,
                scale_value=head_dim ** -0.5,
            )
            core_attn_out[:num_decodes] = co

        maybe_save_kv_layer_to_connector("", [])

    cls._forward_core = _forward_core_ascendc
    cls._qwen4_moe_gdn_310p_patched = True
    logger.info("Patched AscendGatedDeltaNetAttention310._forward_core with native Ascend C++ GDN prep + step cache.")


def _patch_310p_layernorm_module(ln_mod: types.ModuleType) -> None:
    cls = getattr(ln_mod, "AscendRMSNormGated310", None)
    if cls is None or cls.__dict__.get("_qwen4_moe_gdn_310p_patched", False):
        return

    _register_custom_ops_if_vllm_available()
    orig_forward_oot = cls.forward_oot

    @functools.wraps(orig_forward_oot)
    def _forward_oot_ascendc(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if (
            z is not None
            and self.group_size is None
            and self.norm_before_gate
            and x.device.type == "npu"
            and x.dtype == torch.float16
            and z.dtype == torch.float16
            and x.ndim in (2, 3)
            and (int(x.shape[-1]) % 16 == 0)
            and self.activation in ("sigmoid", "silu", "swish")
            and get_moe_gdn_lib() is not None
            and hasattr(torch.ops.vllm, "qwen4_gdn_rmsnorm_gated_310p")
        ):
            act_mode = 0 if self.activation == "sigmoid" else 1
            return torch.ops.vllm.qwen4_gdn_rmsnorm_gated_310p(x, z, self.weight, float(self.eps), act_mode)
        return orig_forward_oot(self, x, z)

    cls.forward_oot = _forward_oot_ascendc
    cls._qwen4_moe_gdn_310p_patched = True
    logger.info("Patched AscendRMSNormGated310.forward_oot with native Ascend C++ fused RMSNormGated.")


# ---------------------------------------------------------------------------
# 2. MoE Runtime Patch (40+1 layers/step): fused routing + fused unperm+shared
# ---------------------------------------------------------------------------


def _get_cached_shared_gate_nd(runner: Any, sh_layer: Any) -> torch.Tensor | None:
    expert_gate = getattr(sh_layer, "expert_gate", None)
    if expert_gate is None:
        return None
    cached = getattr(runner, "_qwen4_shared_gate_nd", None)
    if cached is not None:
        return cached
    w = expert_gate.weight.detach()
    if torch_npu is not None and hasattr(torch_npu, "npu_format_cast"):
        try:
            # Format 2 = ACL_FORMAT_ND
            w_nd = torch_npu.npu_format_cast(w, 2).to(torch.float16).reshape(-1).contiguous()
        except Exception:
            w_nd = w.to(torch.float16).reshape(-1).contiguous()
    else:
        w_nd = w.to(torch.float16).reshape(-1).contiguous()
    if not _is_npu_capturing(w_nd.device):
        runner._qwen4_shared_gate_nd = w_nd
    return w_nd


def _can_use_fused_moe_fastpath(runner: Any, hidden_states: torch.Tensor) -> bool:
    if get_moe_gdn_lib() is None:
        return False
    if hidden_states.device.type != "npu" or hidden_states.dtype != torch.float16:
        return False
    T = int(hidden_states.shape[0])
    H = int(hidden_states.shape[-1])
    if T <= 0 or T > _MAX_FUSED_MOE_TOKENS or (H % 16 != 0):
        return False
    moe_cfg = runner.moe_config
    if (
        moe_cfg.ep_size != 1
        or moe_cfg.is_sequence_parallel
        or moe_cfg.num_experts > _MAX_FUSED_MOE_EXPERTS
        or (moe_cfg.num_experts % 16 != 0)
        or moe_cfg.experts_per_token > _MAX_FUSED_MOE_TOPK
    ):
        return False
    router = getattr(runner, "router", None)
    if (
        router is None
        or getattr(router, "scoring_func", "softmax") != "softmax"
        or getattr(router, "use_grouped_topk", False)
        or getattr(router, "e_score_correction_bias", None) is not None
    ):
        return False
    routed = runner.routed_experts
    if getattr(routed, "ascend_expert_map", None) is not None or getattr(routed, "apply_router_weight_on_input", False):
        return False
    w13 = getattr(routed, "w13_weight", None)
    w2 = getattr(routed, "w2_weight", None)
    w13_s = getattr(routed, "w13_weight_scale", None)
    w2_s = getattr(routed, "w2_weight_scale", None)
    if w13 is None or w2 is None or w13_s is None or w2_s is None or w13.dtype != torch.int8:
        return False
    if getattr(routed, "_ascend_moe_lora_context", None) is not None:
        return False
    return True


def _run_fused_moe_310p_or_fallback(
    runner: Any,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
) -> torch.Tensor:
    if not _can_use_fused_moe_fastpath(runner, hidden_states):
        res = runner._forward_impl(hidden_states, router_logits, shared_experts_input, input_ids)
        if isinstance(res, tuple):
            shared_out, routed_out = res
            if shared_out is None:
                return routed_out
            return shared_out + routed_out
        return res

    # Fast native Ascend C++ path for decode & MTP verify (T <= 32, W8A8_DYNAMIC, TP=4/EP=1)
    if runner.is_internal_router:
        logits = runner._compute_router_logits(hidden_states, router_logits)
    else:
        logits = router_logits

    router = runner.router
    routed = runner.routed_experts
    top_k = int(runner.moe_config.experts_per_token)
    renormalize = bool(getattr(router, "renormalize", True))
    routed_scale = float(getattr(router, "routed_scaling_factor", 1.0)) * float(
        getattr(runner, "routed_scaling_factor", 1.0)
    )

    sx, er, gl, tw = moe_routing_fused_ascendc(
        hidden_states, logits, top_k=top_k, renormalize=renormalize, routed_scale=routed_scale
    )

    h1 = torch_npu.npu_quant_grouped_matmul_dequant(
        x=sx,
        quantized_weight=routed.w13_weight,
        weight_scale=routed.w13_weight_scale,
        group_list=gl,
        quant_mode="pertoken",
    )
    h1 = torch_npu.npu_swiglu(h1)
    h2 = torch_npu.npu_quant_grouped_matmul_dequant(
        x=h1,
        quantized_weight=routed.w2_weight,
        weight_scale=routed.w2_weight_scale,
        group_list=gl,
        quant_mode="pertoken",
    )

    ascend_sh = getattr(runner, "ascend_shared_experts", None)
    if ascend_sh is not None:
        sh_layer = ascend_sh.layer
        sh_in = shared_experts_input if shared_experts_input is not None else hidden_states
        sh_gu, _ = sh_layer.gate_up_proj(sh_in)
        sh_act = sh_layer.act_fn(sh_gu)
        sh_dn, _ = sh_layer.down_proj(sh_act)
        w_sh_gate_nd = _get_cached_shared_gate_nd(runner, sh_layer)
        return moe_unpermute_shared_add_ascendc(h2, er, tw, sh_dn, sh_in, w_sh_gate_nd)

    return moe_unpermute_shared_add_ascendc(h2, er, tw)


def _patch_310p_fused_moe_module(moe_mod: types.ModuleType) -> None:
    cls = getattr(moe_mod, "AscendMoERunner310", None)
    if cls is None or cls.__dict__.get("_qwen4_moe_gdn_310p_patched", False):
        return

    _register_custom_ops_if_vllm_available()
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def _forward_moe_ascendc(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Static graph-time eligibility check (no SymInt branches!)
        if (
            get_moe_gdn_lib() is not None
            and hasattr(torch.ops.vllm, "qwen4_moe_fused_310p")
            and self.moe_config.ep_size == 1
            and not self.moe_config.is_sequence_parallel
            and self.routed_input_transform is None
            and self.routed_output_transform is None
            and not self._should_reduce_routed_before_combine()
            and self.moe_config.num_experts <= _MAX_FUSED_MOE_EXPERTS
            and self.moe_config.experts_per_token <= _MAX_FUSED_MOE_TOPK
            and not self._megamoe_shared_expert_fused
        ):
            # Pre-cache shared_expert_gate ND weight before capture if available
            ascend_sh = getattr(self, "ascend_shared_experts", None)
            if ascend_sh is not None and not torch.compiler.is_compiling():
                _get_cached_shared_gate_nd(self, ascend_sh.layer)

            if shared_experts_input is None:
                hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)
            hidden_states, og_pre, og_post = self._maybe_pad_hidden_states(shared_experts_input, hidden_states)
            result = torch.ops.vllm.qwen4_moe_fused_310p(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                self._encode_layer_name(),
                self.moe_config.hidden_dim_unpadded if self._quant_method.has_unpadded_output else 0,
            )
            if og_pre is not None:
                result = result[..., :og_pre]
            result = self._maybe_reduce_final_output(result, og_post, False)
            return self._maybe_add_zero_expert_output(result)

        return orig_forward(
            self,
            hidden_states,
            router_logits,
            input_ids=input_ids,
            shared_experts_input=shared_experts_input,
        )

    cls.forward = _forward_moe_ascendc
    cls._qwen4_moe_gdn_310p_patched = True
    logger.info("Patched AscendMoERunner310.forward with native Ascend C++ fused MoE routing + unpermute/shared_add.")


# ---------------------------------------------------------------------------
# Public Installer (safe to call before or after vllm_ascend imports)
# ---------------------------------------------------------------------------


def install_moe_gdn_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install native Ascend C++ MoE & GDN patches on Ascend 310P3."""
    global _INSTALLED
    if not _is_enabled():
        return {"moe_gdn_310p": "disabled"}

    if _INSTALLED and not eager:
        return {"moe_gdn_310p": "already_installed"}

    _register_custom_ops_if_vllm_available()

    targets = (
        ("vllm_ascend._310p.attention.gdn_310", _patch_310p_gdn_module),
        ("vllm_ascend._310p.ops.layernorm", _patch_310p_layernorm_module),
        ("vllm_ascend._310p.fused_moe.fused_moe", _patch_310p_fused_moe_module),
    )

    try:
        from qwen4.patches.register_qwen4_310p import _on_module_imported
    except ImportError:
        try:
            from register_qwen4_310p import _on_module_imported  # type: ignore[no-redef]
        except ImportError:
            _on_module_imported = None  # type: ignore[assignment]

    for mod_name, patch_fn in targets:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            patch_fn(mod)
        elif _on_module_imported is not None:
            _on_module_imported(mod_name, patch_fn)
        elif eager:
            try:
                import importlib

                patch_fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager moe_gdn_310p patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return {"moe_gdn_310p": "ok" if get_moe_gdn_lib() is not None else "hooked_no_so"}


__all__ = [
    "get_moe_gdn_lib",
    "gdn_post_conv_prep_ascendc",
    "gdn_rmsnorm_gated_ascendc",
    "moe_routing_fused_ascendc",
    "moe_unpermute_shared_add_ascendc",
    "ple_gate_ascendc",
    "install_moe_gdn_310p_patches",
]
