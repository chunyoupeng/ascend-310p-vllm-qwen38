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


def _is_moe_shared_cube_enabled() -> bool:
    return os.getenv("QWEN4_MOE_SHARED_CUBE", "1").strip().lower() not in ("0", "false", "off", "no")


def _get_moe_shared_cube_max_t() -> int:
    try:
        return max(0, int(os.getenv("QWEN4_MOE_SHARED_CUBE_MAX_T", "2")))
    except ValueError:
        return 2


def _is_moe_shared_overlap_enabled() -> bool:
    return os.getenv("QWEN4_MOE_SHARED_OVERLAP", "1").strip().lower() not in ("0", "false", "off", "no")


def _is_gdn_merge_ba_enabled() -> bool:
    # Default 0: INT8 quantization on GDN gating projection in_proj_ba (16 ch across
    # 30 recurrent layers) shifts tool-calling Token-0 logprobs by +2.71 nats on
    # smoke_test_qwen4.py deploy_service (reverted per accuracy gate; toggleable via =1).
    return os.getenv("QWEN4_GDN_MERGE_BA", "0").strip().lower() not in ("0", "false", "off", "no")


_SHARED_AUX_STREAMS: dict[int, Any] = {}


def _get_shared_overlap_events(runner: Any) -> tuple[Any, Any]:
    evs = getattr(runner, "_qwen4_shared_overlap_events", None)
    if evs is None:
        evs = (torch.npu.Event(), torch.npu.Event())
        runner._qwen4_shared_overlap_events = evs
    return evs


def _get_shared_aux_stream(device: torch.device) -> Any:
    dev_idx = device.index if device.index is not None else int(torch.npu.current_device())
    s = _SHARED_AUX_STREAMS.get(dev_idx)
    if s is None:
        try:
            from vllm_ascend.utils import shared_experts_calculation_stream

            s = shared_experts_calculation_stream()
        except Exception:
            s = None
        if s is None:
            s = torch.npu.Stream(device=device)
        _SHARED_AUX_STREAMS[dev_idx] = s
    return s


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

        if hasattr(lib, "launch_gdn_post_conv_prep_strided_fp16"):
            lib.launch_gdn_post_conv_prep_strided_fp16.argtypes = [
                *lib.launch_gdn_post_conv_prep_fp16.argtypes,
                ctypes.c_uint32,
            ]
            lib.launch_gdn_post_conv_prep_strided_fp16.restype = ctypes.c_int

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

        if hasattr(lib, "launch_moe_shared_gate_up_silu_w8a8_cube"):
            lib.launch_moe_shared_gate_up_silu_w8a8_cube.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # w_gate_up_nz
                ctypes.c_void_p,  # w_gate_up_scale
                ctypes.c_void_p,  # act_out
                ctypes.c_uint32,  # num_tokens
                ctypes.c_uint32,  # hidden_size
                ctypes.c_uint32,  # inter_size
            ]
            lib.launch_moe_shared_gate_up_silu_w8a8_cube.restype = ctypes.c_int

        if hasattr(lib, "launch_moe_shared_down_unpermute_add_w8a8_cube"):
            lib.launch_moe_shared_down_unpermute_add_w8a8_cube.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # act_in
                ctypes.c_void_p,  # w_down_nz
                ctypes.c_void_p,  # w_down_scale
                ctypes.c_void_p,  # gmm2_out
                ctypes.c_void_p,  # expanded_row_idx
                ctypes.c_void_p,  # topk_weights
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # w_shared_gate
                ctypes.c_void_p,  # out
                ctypes.c_uint32,  # num_tokens
                ctypes.c_uint32,  # inter_size
                ctypes.c_uint32,  # hidden_size
                ctypes.c_uint32,  # top_k
                ctypes.c_uint32,  # has_shared_gate
            ]
            lib.launch_moe_shared_down_unpermute_add_w8a8_cube.restype = ctypes.c_int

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

        if hasattr(lib, "launch_ple_conv_spec_fp16"):
            lib.launch_ple_conv_spec_fp16.argtypes = [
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
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int64,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            lib.launch_ple_conv_spec_fp16.restype = ctypes.c_int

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
    ba_row_stride: int = 0,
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
    if ba_row_stride > 0 and hasattr(lib, "launch_gdn_post_conv_prep_strided_fp16"):
        rc = lib.launch_gdn_post_conv_prep_strided_fp16(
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
            int(ba_row_stride),
        )
    else:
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


def moe_shared_gate_up_silu_w8a8_cube_ascendc(
    x: torch.Tensor,
    w_gate_up_nz: torch.Tensor,
    w_gate_up_scale: torch.Tensor,
) -> torch.Tensor:
    """Kernel 1 of fused Ascend C++ Cube W8A8 shared_expert: dynamic_quant + gate_up + SiLU*mul."""
    lib = get_moe_gdn_lib()
    assert lib is not None
    T = int(x.shape[0])
    H = int(x.shape[1])
    I = int(w_gate_up_scale.shape[0]) // 2
    x_c = x if x.is_contiguous() else x.contiguous()
    act_buf = torch.empty((T, I), dtype=torch.float16, device=x.device)
    stream = torch.npu.current_stream().npu_stream
    rc1 = lib.launch_moe_shared_gate_up_silu_w8a8_cube(
        stream,
        x_c.data_ptr(),
        w_gate_up_nz.data_ptr(),
        w_gate_up_scale.data_ptr(),
        act_buf.data_ptr(),
        T,
        H,
        I,
    )
    if rc1 != 0:
        raise RuntimeError(f"launch_moe_shared_gate_up_silu_w8a8_cube failed with rc={rc1}")
    return act_buf


def moe_shared_down_unpermute_add_w8a8_cube_ascendc(
    act_buf: torch.Tensor,
    w_down_nz: torch.Tensor,
    w_down_scale: torch.Tensor,
    gmm2_out: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    x: torch.Tensor | None = None,
    w_shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Kernel 2 of fused Ascend C++ Cube W8A8 shared_expert: down_proj + gate + routed unpermute/add."""
    lib = get_moe_gdn_lib()
    assert lib is not None
    T, K = int(topk_weights.shape[0]), int(topk_weights.shape[1])
    I = int(act_buf.shape[1])
    H = int(w_down_scale.shape[0])
    g2_c = gmm2_out if gmm2_out.is_contiguous() else gmm2_out.contiguous()
    has_gate = 1 if (w_shared_gate is not None and x is not None) else 0
    x_c = (x if x.is_contiguous() else x.contiguous()) if has_gate and x is not None else None
    out = torch.empty((T, H), dtype=torch.float16, device=act_buf.device)
    stream = torch.npu.current_stream().npu_stream
    rc2 = lib.launch_moe_shared_down_unpermute_add_w8a8_cube(
        stream,
        act_buf.data_ptr(),
        w_down_nz.data_ptr(),
        w_down_scale.data_ptr(),
        g2_c.data_ptr(),
        expanded_row_idx.data_ptr(),
        topk_weights.data_ptr(),
        x_c.data_ptr() if x_c is not None else 0,
        w_shared_gate.data_ptr() if w_shared_gate is not None else 0,
        out.data_ptr(),
        T,
        I,
        H,
        K,
        has_gate,
    )
    if rc2 != 0:
        raise RuntimeError(f"launch_moe_shared_down_unpermute_add_w8a8_cube failed with rc={rc2}")
    return out


def moe_shared_w8a8_cube_unpermute_add_ascendc(
    x: torch.Tensor,
    w_gate_up_nz: torch.Tensor,
    w_gate_up_scale: torch.Tensor,
    w_down_nz: torch.Tensor,
    w_down_scale: torch.Tensor,
    gmm2_out: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w_shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """2-kernel Fused Ascend C++ Cube W8A8 shared_expert + gate + routed unpermute/add."""
    act_buf = moe_shared_gate_up_silu_w8a8_cube_ascendc(x, w_gate_up_nz, w_gate_up_scale)
    return moe_shared_down_unpermute_add_w8a8_cube_ascendc(
        act_buf,
        w_down_nz,
        w_down_scale,
        gmm2_out,
        expanded_row_idx,
        topk_weights,
        x,
        w_shared_gate,
    )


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


_PLE_CONV_WT_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def ple_conv_spec_ascendc(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
    null_block_id: int = 0,
) -> bool:
    """Fast Ascend C++ PLE speculative short-conv; returns True if executed."""
    lib = get_moe_gdn_lib()
    if lib is None or not hasattr(lib, "launch_ple_conv_spec_fp16"):
        return False
    if (
        inputs.device.type != "npu"
        or inputs.dtype != torch.float16
        or residual.dtype != torch.float16
        or conv_state.dtype != torch.float16
        or residual.device != inputs.device
        or conv_state.device != inputs.device
        or inputs.ndim != 2
        or residual.shape != inputs.shape
        or conv_state.ndim != 3
        or conv_weights.ndim != 2
        or state_indices.ndim != 1
        or query_start_loc.ndim != 1
        or num_accepted_tokens.ndim != 1
        or (token_indices is not None and token_indices.ndim != 1)
        or not residual.is_contiguous()
        or not conv_state.is_contiguous()
    ):
        return False
    if outer_residual is not None and (
        outer_residual.device != inputs.device
        or outer_residual.dtype != torch.float16
        or outer_residual.shape != inputs.shape
    ):
        return False

    C = int(inputs.shape[1])
    total_phys = int(inputs.shape[0])
    T = int(token_indices.numel()) if token_indices is not None else total_phys
    K = int(conv_weights.shape[1])
    num_reqs = int(state_indices.numel())
    if T == 0 or num_reqs == 0:
        return True
    if (
        int(conv_weights.shape[0]) != C
        or int(query_start_loc.shape[0]) < num_reqs + 1
        or int(num_accepted_tokens.shape[0]) < num_reqs
    ):
        return False
    state_len = (K - 1) * int(dilation)
    state_width = state_len + int(spec_query_len) - 1
    if (
        C == 0
        or (C % 16) != 0
        or K == 0
        or K > 8
        or int(dilation) <= 0
        or int(spec_query_len) <= 0
        or state_width > 16
        or int(conv_state.shape[1]) < state_width
        or int(conv_state.shape[2]) != C
        or (int(residual.data_ptr()) & 31) != 0
        or (int(conv_state.data_ptr()) & 31) != 0
    ):
        return False

    if inputs.data_ptr() == residual.data_ptr():
        in_c = inputs.clone()
    elif inputs.is_contiguous() and (int(inputs.data_ptr()) & 31) == 0:
        in_c = inputs
    else:
        in_c = inputs.contiguous()
    if (int(in_c.data_ptr()) & 31) != 0:
        return False

    outer_c = None
    if outer_residual is not None:
        if outer_residual.data_ptr() == residual.data_ptr():
            outer_c = outer_residual.clone()
        elif outer_residual.is_contiguous() and (int(outer_residual.data_ptr()) & 31) == 0:
            outer_c = outer_residual
        else:
            outer_c = outer_residual.contiguous()
        if (int(outer_c.data_ptr()) & 31) != 0:
            return False

    dev = inputs.device
    w_key = (id(conv_weights), int(getattr(conv_weights, "_version", -1)), dev)
    w_t = _PLE_CONV_WT_CACHE.get(w_key)
    if w_t is None:
        w_t = conv_weights.detach().transpose(0, 1).to(device=dev, dtype=torch.float16).contiguous()
        if not _is_npu_capturing(dev):
            if len(_PLE_CONV_WT_CACHE) >= 32:
                _PLE_CONV_WT_CACHE.clear()
            _PLE_CONV_WT_CACHE[w_key] = w_t
    if (int(w_t.data_ptr()) & 31) != 0:
        return False

    sid_c = state_indices.to(device=dev, dtype=torch.int64).contiguous()
    qsl_c = query_start_loc.to(device=dev, dtype=torch.int64).contiguous()
    acc_c = num_accepted_tokens[:num_reqs].to(device=dev, dtype=torch.int64).contiguous()
    tok_c = token_indices.to(device=dev, dtype=torch.int64).contiguous() if token_indices is not None else None

    stream = int(torch.npu.current_stream().npu_stream)
    rc = lib.launch_ple_conv_spec_fp16(
        stream,
        int(in_c.data_ptr()),
        int(residual.data_ptr()),
        int(conv_state.data_ptr()),
        int(w_t.data_ptr()),
        int(sid_c.data_ptr()),
        int(outer_c.data_ptr()) if outer_c is not None else 0,
        int(qsl_c.data_ptr()),
        int(acc_c.data_ptr()),
        int(tok_c.data_ptr()) if tok_c is not None else 0,
        int(T),
        int(total_phys),
        int(num_reqs),
        int(C),
        int(K),
        int(dilation),
        int(spec_query_len),
        int(conv_state.shape[0]),
        int(conv_state.shape[1]),
        int(null_block_id),
        1 if outer_c is not None else 0,
        1 if tok_c is not None else 0,
    )
    return rc == 0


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

    if not hasattr(torch.ops.vllm, "qwen4_gdn_w8a8_linear_310p"):
        def _gdn_w8a8_linear_op(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
        ) -> torch.Tensor:
            return _gdn_w8a8_linear_impl(x, weight, weight_scale)

        def _gdn_w8a8_linear_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
        ) -> torch.Tensor:
            del weight
            return x.new_empty((*x.shape[:-1], weight_scale.shape[0]))

        direct_register_custom_op(
            op_name="qwen4_gdn_w8a8_linear_310p",
            op_func=_gdn_w8a8_linear_op,
            fake_impl=_gdn_w8a8_linear_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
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


def _pack_ba_zero_copy(b: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, int]:
    Hv = int(b.shape[-1])
    if (
        b.dtype == torch.float16
        and a.dtype == torch.float16
        and b.ndim == 2
        and a.ndim == 2
        and b.stride(1) == 1
        and a.stride(1) == 1
        and b.stride(0) == a.stride(0)
        and b.stride(0) >= 2 * Hv
        and b.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
        and a.storage_offset() == b.storage_offset() + Hv
    ):
        # Zero-copy view of contiguous [T, 2*Hv] OR strided merged [T, 3088] ba slice!
        stride0 = int(b.stride(0))
        return b, (0 if stride0 == 2 * Hv else stride0)
    return torch.cat((b.to(torch.float16), a.to(torch.float16)), dim=-1).contiguous(), 0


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
            ba_in, ba_stride = _pack_ba_zero_copy(b[:num_actual_tokens], a[:num_actual_tokens])
            q_in, k_in, v_in, g_in, beta_in = gdn_post_conv_prep_ascendc(
                mq, ba_in, neg_exp_a, dt_bias_f, num_k_heads, num_v_heads, head_dim, ba_row_stride=ba_stride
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
            ba_in, ba_stride = _pack_ba_zero_copy(b[:num_decodes], a[:num_decodes])
            q_in, k_in, v_in, g_in, beta_in = gdn_post_conv_prep_ascendc(
                mq, ba_in, neg_exp_a, dt_bias_f, num_k_heads, num_v_heads, head_dim, ba_row_stride=ba_stride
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
    has_lib = get_moe_gdn_lib() is not None
    has_op = hasattr(torch.ops.vllm, "qwen4_gdn_rmsnorm_gated_310p")
    orig_forward_oot = cls.forward_oot

    @functools.wraps(orig_forward_oot)
    def _forward_oot_ascendc(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if (
            has_lib
            and has_op
            and z is not None
            and self.group_size is None
            and self.norm_before_gate
            and x.device.type == "npu"
            and x.dtype == torch.float16
            and z.dtype == torch.float16
            and x.ndim in (2, 3)
            and (int(x.shape[-1]) % 16 == 0)
            and self.activation in ("sigmoid", "silu", "swish")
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


def _can_use_fused_shared_cube(sh_layer: Any, sh_in: torch.Tensor) -> bool:
    if not _is_moe_shared_cube_enabled():
        return False
    lib = get_moe_gdn_lib()
    if (
        lib is None
        or not hasattr(lib, "launch_moe_shared_gate_up_silu_w8a8_cube")
        or not hasattr(lib, "launch_moe_shared_down_unpermute_add_w8a8_cube")
    ):
        return False
    if sh_in.device.type != "npu" or sh_in.dtype != torch.float16 or sh_in.ndim != 2:
        return False
    T, H = int(sh_in.shape[0]), int(sh_in.shape[1])
    max_cube_t = min(_MAX_FUSED_MOE_TOKENS, _get_moe_shared_cube_max_t())
    if T <= 0 or T > max_cube_t or (H % 128) != 0 or H > 4096:
        return False

    cached = getattr(sh_layer, "_qwen4_shared_cube_eligible", None)
    if cached is not None:
        return bool(cached)

    gu = getattr(sh_layer, "gate_up_proj", None)
    dn = getattr(sh_layer, "down_proj", None)
    act_fn = getattr(sh_layer, "act_fn", None)
    ok = False
    if (
        gu is not None
        and dn is not None
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and not getattr(dn, "reduce_results", False)
        and type(act_fn).__name__ == "SiluAndMul"
    ):
        gu_w = getattr(gu, "weight", None)
        gu_s = getattr(gu, "_w8a8_310p_scale", None)
        dn_w = getattr(dn, "weight", None)
        dn_s = getattr(dn, "_w8a8_310p_scale", None)
        if (
            isinstance(gu_w, torch.Tensor)
            and isinstance(gu_s, torch.Tensor)
            and isinstance(dn_w, torch.Tensor)
            and isinstance(dn_s, torch.Tensor)
            and gu_w.dtype == torch.int8
            and dn_w.dtype == torch.int8
            and gu_s.dtype == torch.float32
            and dn_s.dtype == torch.float32
            and gu_w.ndim == 2
            and dn_w.ndim == 2
        ):
            two_i = int(gu_s.shape[0])
            inter = two_i // 2
            if (
                (two_i % 64) == 0
                and 32 <= inter <= 256
                and int(dn_s.shape[0]) == H
                and int(gu_w.shape[0]) == H
                and int(gu_w.shape[1]) == two_i
                and int(dn_w.shape[0]) == inter
                and int(dn_w.shape[1]) == H
                and torch_npu is not None
                and int(torch_npu.get_npu_format(gu_w)) not in (0, 2)
                and int(torch_npu.get_npu_format(dn_w)) not in (0, 2)
            ):
                ok = True

    if not _is_npu_capturing(sh_in.device):
        sh_layer._qwen4_shared_cube_eligible = ok
    return ok


def _gdn_w8a8_linear_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    assert torch_npu is not None
    orig_ndim = x.ndim
    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    qx, x_scale = torch_npu.npu_dynamic_quant(x_2d)
    out = torch_npu.npu_quant_matmul(
        qx,
        weight,
        weight_scale,
        pertoken_scale=x_scale,
        bias=None,
        output_dtype=x.dtype,
    )
    if orig_ndim != 2:
        out = out.reshape(*x.shape[:-1], -1)
    return out


def _extract_or_quantize_gdn_w8a8_nd_310p(mod: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    if torch_npu is None:
        return None
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.device.type != "npu":
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    with torch.no_grad():
        if w.dtype == torch.int8:
            scale = getattr(mod, "_w8a8_310p_scale", None)
            if not isinstance(scale, torch.Tensor) or scale.ndim != 1:
                return None
            w_nd = torch_npu.npu_format_cast(w.data.transpose(0, 1), 2).contiguous()
            if int(w_nd.shape[0]) != int(scale.shape[0]):
                w_nd.zero_()
                del w_nd
                return None
            return w_nd, scale.detach().to(torch.float32).contiguous()
        if w.dtype != torch.float16:
            return None
        w_nd = torch_npu.npu_format_cast(w.data, 2)
        w_f32 = w_nd.float()
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float32).squeeze(1).contiguous()
        w_i8 = torch.round(w_f32 / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        w_f32.zero_()
        max_abs.zero_()
        if w_nd is not w.data:
            w_nd.zero_()
        del w_f32, max_abs, w_nd
        return w_i8, scale


def merge_gdn_qkvz_ba_w8a8_310p(gdn_mod: Any) -> bool:
    """Merge GDN ``in_proj_qkvz`` + ``in_proj_ba`` into ONE W8A8 FRACTAL_NZ matmul (#24540)."""
    if getattr(gdn_mod, "_qwen4_merged_qkvz_ba_active", False):
        return False
    if getattr(gdn_mod, "gqa_interleaved_layout", True):
        return False
    p_qkvz = getattr(gdn_mod, "in_proj_qkvz", None)
    p_ba = getattr(gdn_mod, "in_proj_ba", None)
    if p_qkvz is None or p_ba is None or torch_npu is None:
        return False

    try:
        from vllm_ascend.utils import maybe_trans_nz
    except Exception:
        return False

    _register_custom_ops_if_vllm_available()

    pair_qkvz = _extract_or_quantize_gdn_w8a8_nd_310p(p_qkvz)
    if pair_qkvz is None:
        return False
    pair_ba = _extract_or_quantize_gdn_w8a8_nd_310p(p_ba)
    if pair_ba is None:
        pair_qkvz[0].zero_()
        del pair_qkvz
        return False

    w_qkvz_i8, s_qkvz = pair_qkvz
    w_ba_i8, s_ba = pair_ba
    qkvz_out, in_qkvz = int(w_qkvz_i8.shape[0]), int(w_qkvz_i8.shape[1])
    ba_out, in_ba = int(w_ba_i8.shape[0]), int(w_ba_i8.shape[1])
    if (
        in_qkvz != in_ba
        or in_qkvz <= 1
        or (in_qkvz % 32) != 0
        or qkvz_out <= 1
        or ba_out <= 1
        or ((qkvz_out + ba_out) % 16) != 0
    ):
        w_qkvz_i8.zero_()
        w_ba_i8.zero_()
        del w_qkvz_i8, w_ba_i8
        return False

    with torch.no_grad():
        w_merged_i8 = torch.cat((w_qkvz_i8, w_ba_i8), dim=0).contiguous()
        w_merged_nz = maybe_trans_nz(w_merged_i8)
        ok_nz = int(torch_npu.get_npu_format(w_merged_nz)) not in (0, 2)
        w_merged_nz_t = w_merged_nz.transpose(0, 1) if ok_nz else None
        s_merged = torch.cat((s_qkvz, s_ba), dim=0).contiguous()

        w_qkvz_i8.zero_()
        w_ba_i8.zero_()
        if w_merged_i8 is not w_merged_nz:
            w_merged_i8.zero_()
        del w_qkvz_i8, w_ba_i8, w_merged_i8

        if not ok_nz or w_merged_nz_t is None:
            return False

        old_tensors: list[torch.Tensor] = []
        for sub in (p_qkvz, p_ba):
            for attr in ("weight", "weight_nz"):
                t = getattr(sub, attr, None)
                if isinstance(t, torch.Tensor) and t.device.type == "npu":
                    old_tensors.append(t.data)

        dev = w_merged_nz_t.device
        p_qkvz.weight = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.int8, device=dev), requires_grad=False)
        p_ba.weight = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.int8, device=dev), requires_grad=False)
        for sub in (p_qkvz, p_ba):
            if hasattr(sub, "weight_nz"):
                delattr(sub, "weight_nz")
        for t in old_tensors:
            try:
                t.zero_()
            except Exception:
                pass
        del old_tensors

    gdn_mod.register_buffer("_qwen4_merged_qkvz_ba_w", w_merged_nz_t, persistent=False)
    gdn_mod.register_buffer("_qwen4_merged_qkvz_ba_scale", s_merged, persistent=False)
    gdn_mod._qwen4_merged_qkvz_out_dim = qkvz_out
    gdn_mod._qwen4_merged_ba_out_dim = ba_out
    gdn_mod._qwen4_merged_qkvz_ba_active = True
    return True


def _apply_gdn_merged_proj_to_model(model: Any) -> int:
    if not _is_gdn_merge_ba_enabled():
        return 0
    merged = 0
    for _, module in model.named_modules():
        if hasattr(module, "in_proj_qkvz") and hasattr(module, "in_proj_ba"):
            if merge_gdn_qkvz_ba_w8a8_310p(module):
                merged += 1
    if merged > 0:
        torch.npu.empty_cache()
    return merged


def _patch_qwen_gdn_merged_forward(gdn_linear_mod: types.ModuleType) -> None:
    cls = getattr(gdn_linear_mod, "QwenGatedDeltaNetAttention", None)
    if cls is None or cls.__dict__.get("_qwen4_gdn_merge_ba_patched", False):
        return

    _register_custom_ops_if_vllm_available()
    orig_forward = cls.forward
    orig_forward_cuda = cls.forward_cuda
    _encode_layer_name = getattr(gdn_linear_mod, "_encode_layer_name")

    @functools.wraps(orig_forward_cuda)
    def _forward_cuda_merged_310p(self, hidden_states: torch.Tensor, qkvz_input: Any = None) -> torch.Tensor:
        if (
            getattr(self, "_qwen4_merged_qkvz_ba_active", False)
            and qkvz_input is None
            and not self.gqa_interleaved_layout
            and not (
                self.enable_fused_gdn_spec_decode
                and hidden_states.dtype == torch.bfloat16
                and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
            )
        ):
            num_tokens = hidden_states.size(0)
            op_lin = getattr(getattr(torch.ops, "vllm", None), "qwen4_gdn_w8a8_linear_310p", None)
            if op_lin is not None:
                qkvz_ba = op_lin(hidden_states, self._qwen4_merged_qkvz_ba_w, self._qwen4_merged_qkvz_ba_scale)
            else:
                qkvz_ba = _gdn_w8a8_linear_impl(
                    hidden_states, self._qwen4_merged_qkvz_ba_w, self._qwen4_merged_qkvz_ba_scale
                )
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            ba_size = int(self._qwen4_merged_ba_out_dim)
            mixed_qkv, z, ba = qkvz_ba.split([qkv_size, z_size, ba_size], dim=-1)
            if self._fused_gdn_gated_rms_norm is None:
                z = z.view(num_tokens, -1, self.head_v_dim)
            b, a = self.split_ba(ba)

            core_attn_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv,
                b,
                a,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
            if self._fused_gdn_gated_rms_norm is not None:
                out2d = core_attn_out.view(num_tokens, -1)
                out_proj_input = self._fused_gdn_gated_rms_norm(
                    x=out2d,
                    z=z,
                    weight=self.norm.weight,
                    out=out2d,
                    out_proj=self.out_proj,
                    eps=self.norm.eps,
                    num_v_heads=self.num_v_heads // self.tp_size,
                    head_v_dim=self.head_v_dim,
                    norm_before_gate=self.norm.norm_before_gate,
                    activation=self.norm.activation,
                )
                output, _ = self.out_proj(out_proj_input)
                return output
            return self._output_projection(core_attn_out, z)
        return orig_forward_cuda(self, hidden_states, qkvz_input=qkvz_input)

    @functools.wraps(orig_forward)
    def _forward_merged_310p(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_qwen4_merged_qkvz_ba_active", False):
            return _forward_cuda_merged_310p(self, hidden_states)
        return orig_forward(self, hidden_states)

    cls.forward_cuda = _forward_cuda_merged_310p
    cls.forward = _forward_merged_310p
    cls._qwen4_gdn_merge_ba_patched = True
    logger.info("Patched QwenGatedDeltaNetAttention with merged W8A8 in_proj_qkvz+in_proj_ba support.")


def _patch_model_gdn_merge(model_mod: types.ModuleType) -> None:
    if not _is_gdn_merge_ba_enabled():
        return
    for cls_name in ("AscendQwen4ExpModel", "AscendQwen4ExpForConditionalGeneration", "AscendQwen4ExpForCausalLM"):
        cls = getattr(model_mod, cls_name, None)
        if cls is None or getattr(cls, "_qwen4_310p_gdn_merge_patched", False):
            continue
        orig_proc = getattr(cls, "process_weights_after_loading", None)

        def _make_gdn_hook(orig):
            def _proc_gdn_merge(self, *args, **kwargs):
                res = orig(self, *args, **kwargs) if callable(orig) else None
                n = _apply_gdn_merged_proj_to_model(self)
                if n > 0:
                    print(
                        f"[moe_gdn_310p] Merged in_proj_qkvz + in_proj_ba into W8A8 FRACTAL_NZ on "
                        f"{n} GDN layers ({type(self).__name__}).",
                        flush=True,
                    )
                return res

            return _proc_gdn_merge

        cls.process_weights_after_loading = _make_gdn_hook(orig_proc)
        cls._qwen4_310p_gdn_merge_patched = True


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

    ascend_sh = getattr(runner, "ascend_shared_experts", None)
    sh_layer = ascend_sh.layer if ascend_sh is not None else None
    sh_in = (shared_experts_input if shared_experts_input is not None else hidden_states) if sh_layer is not None else None
    w_sh_gate_nd = _get_cached_shared_gate_nd(runner, sh_layer) if sh_layer is not None else None
    use_cube = sh_layer is not None and sh_in is not None and _can_use_fused_shared_cube(sh_layer, sh_in)
    use_overlap = (
        sh_layer is not None
        and sh_in is not None
        and _is_moe_shared_overlap_enabled()
        and (use_cube or not getattr(getattr(sh_layer, "down_proj", None), "reduce_results", False))
    )

    if use_overlap:
        main_s = torch.npu.current_stream()
        aux_s = _get_shared_aux_stream(hidden_states.device)
        capturing = _is_npu_capturing(hidden_states.device)
        ev_start, ev_done = _get_shared_overlap_events(runner)
        ev_start.record(main_s)
        sh_act_cube = None
        sh_dn = None
        with torch.npu.stream(aux_s):
            aux_s.wait_event(ev_start)
            if not capturing:
                sh_in.record_stream(aux_s)
            if use_cube:
                sh_act_cube = moe_shared_gate_up_silu_w8a8_cube_ascendc(
                    sh_in,
                    sh_layer.gate_up_proj.weight,
                    sh_layer.gate_up_proj._w8a8_310p_scale,
                )
                if not capturing:
                    sh_act_cube.record_stream(main_s)
            else:
                sh_gu, _ = sh_layer.gate_up_proj(sh_in)
                sh_act = sh_layer.act_fn(sh_gu)
                sh_dn, _ = sh_layer.down_proj(sh_act)
                if not capturing:
                    sh_dn.record_stream(main_s)
            ev_done.record(aux_s)
        try:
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
        finally:
            main_s.wait_event(ev_done)
        if use_cube:
            return moe_shared_down_unpermute_add_w8a8_cube_ascendc(
                sh_act_cube,
                sh_layer.down_proj.weight,
                sh_layer.down_proj._w8a8_310p_scale,
                h2,
                er,
                tw,
                sh_in,
                w_sh_gate_nd,
            )
        return moe_unpermute_shared_add_ascendc(h2, er, tw, sh_dn, sh_in, w_sh_gate_nd)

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

    if sh_layer is not None and sh_in is not None:
        if use_cube:
            return moe_shared_w8a8_cube_unpermute_add_ascendc(
                sh_in,
                sh_layer.gate_up_proj.weight,
                sh_layer.gate_up_proj._w8a8_310p_scale,
                sh_layer.down_proj.weight,
                sh_layer.down_proj._w8a8_310p_scale,
                h2,
                er,
                tw,
                w_sh_gate_nd,
            )
        sh_gu, _ = sh_layer.gate_up_proj(sh_in)
        sh_act = sh_layer.act_fn(sh_gu)
        sh_dn, _ = sh_layer.down_proj(sh_act)
        return moe_unpermute_shared_add_ascendc(h2, er, tw, sh_dn, sh_in, w_sh_gate_nd)

    return moe_unpermute_shared_add_ascendc(h2, er, tw)


def _patch_310p_fused_moe_module(moe_mod: types.ModuleType) -> None:
    cls = getattr(moe_mod, "AscendMoERunner310", None)
    if cls is None or cls.__dict__.get("_qwen4_moe_gdn_310p_patched", False):
        return

    _register_custom_ops_if_vllm_available()
    _has_moe_lib = get_moe_gdn_lib() is not None
    _has_moe_op = hasattr(torch.ops.vllm, "qwen4_moe_fused_310p")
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
            _has_moe_lib
            and _has_moe_op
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
        ("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", _patch_qwen_gdn_merged_forward),
        ("vllm_ascend.models.qwen4_exp.model", _patch_model_gdn_merge),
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
    "moe_shared_w8a8_cube_unpermute_add_ascendc",
    "merge_gdn_qkvz_ba_w8a8_310p",
    "ple_gate_ascendc",
    "ple_conv_spec_ascendc",
    "install_moe_gdn_310p_patches",
]
