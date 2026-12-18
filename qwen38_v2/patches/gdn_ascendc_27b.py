# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 native Ascend C++ (dav-m200) GDN Decode & Prefill acceleration
for Qwen3.8-27B (48 GDN layers, TP=4: Hk=4, Hv=12, D=128, d_conv=4, conv_dim=2560).

Loads ``libgdn_27b_ascendc_310p.so`` (compiled from ``qwen38_v2/csrc/gdn_27b_ascendc_310p.cpp``)
and wires 100% lossless, ACLGraph-safe single-launch kernels into vLLM-Ascend ``v0.34.0rc1-310p``:

1. **GDN Decode (48 layers/step)** — ``QWEN38_GDN_ASCENDC=1``:
   - ``gdn_conv1d_prep_decode_fp16`` (``QWEN38_GDN_CONV_PREP_ASCENDC=1``):
     ONE 8-core Ascend C++ kernel replacing ``_zero_padded_tokens`` +
     ``npu_causal_conv1d_310`` + ``rearrange_mixed_qkv`` + ``fused_gdn_gating_pytorch``
     + 2x ``l2norm_310p`` + strided ``mixed_qkv`` copy! Supports direct strided
     reads from ``mixed_qkvz[:, :2560]``, single-burst ``conv_state`` write-back
     with exact spec rollback (``num_accepted_tokens``), and hidden gating on the
     last AI Core.
   - ``gdn_recurrent_decode_fp16`` (``QWEN38_GDN_RECURRENT_ASCENDC=1``):
     ONE 8-core UB-resident multi-step Recurrent Gated Delta Rule kernel
     (``vTile=64`` -> ``24*B`` tasks saturating all 8 AI Cores even at ``B=1``,
     double-buffered overlapped MTE3 state stores, hardware ``Brcb``, batched
     output write, exact ``ssm_state_indices`` rollback & ``valid_tokens`` mask).
   - ``gdn_rmsnorm_gated_quant_int8`` (``QWEN38_GDN_NORM_QUANT_ASCENDC=1``):
     Fused ``RMSNormGated`` (zero-copy strided ``z``, FP32 norm, SiLU/Sigmoid) +
     per-token symmetric INT8 ``DynamicQuant`` feeding ``out_proj``'s
     ``npu_quant_matmul`` directly, eliminating FP16 round-trip & separate
     ``npu_dynamic_quant`` across all 48 GDN layers!

2. **GDN Prefill (48 layers/prefill)** — ``QWEN38_GDN_PREFILL_ASCENDC=1``:
   - ``gdn_prefill_wy_prep_fp16`` + ``gdn_solve_tril_diag16_fp16`` + Cube block merge
   - ``gdn_chunk_fwd_ho_fp16`` (``QWEN38_GDN_PREFILL_FWD_ASCENDC=1``):
     Fused dav-m200 Cube ``Mmad`` FwdH + FwdO with L1-resident FP32+FP16 state.
"""

from __future__ import annotations

import ctypes
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys
import types
from functools import cache
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch

torch: Any = None
torch_npu: Any = None

logger = logging.getLogger(__name__)

_INSTALLED = False
_INSTALLED_HOOKS = False
_RUNTIME_INITIALIZED = False
_OPS_REGISTERED = False
_HOOK_FINDER: "_GdnPostImportFinder | None" = None

# Pre-cached plain flags/ints populated in _init_runtime_state() inside Worker
# post-import hooks BEFORE torch._dynamo fullgraph capture (zero os.environ /
# os.path / ctypes calls inside traced forward methods!).
_GDN_LIB: ctypes.CDLL | None = None
_GDN_ACTIVE: bool = False
_HAS_TORCH_NPU: bool = False
_USE_FUSED_CONV: bool = True
_USE_CUSTOM_RGDR: bool = True
_USE_NORM_QUANT: bool = True
_USE_PREFILL: bool = True
_USE_PREFILL_FWD: bool = True
_QUANT_NZ_MODE: int = 2  # 0=nd, 1=nz, 2=auto (T <= 64 -> FRACTAL_NZ, T > 64 -> ND)


def _ensure_torch() -> Any:
    """Lazily import torch & torch_npu only when runtime kernels or hooks fire."""
    global torch, torch_npu, _HAS_TORCH_NPU
    if torch is None:
        import torch as _torch

        torch = _torch
    if torch_npu is None:
        try:
            import torch_npu as _torch_npu

            torch_npu = _torch_npu
            _HAS_TORCH_NPU = True
        except ImportError:
            torch_npu = None
            _HAS_TORCH_NPU = False
    else:
        _HAS_TORCH_NPU = True
    return torch


def _parse_quant_nz_mode() -> int:
    mode = os.environ.get("QWEN38_QUANT_NZ", "auto").strip().lower()
    if mode in ("0", "false", "off", "no", "nd"):
        return 0
    if mode in ("1", "true", "on", "yes", "nz"):
        return 1
    return 2


def _init_runtime_state() -> None:
    """Eagerly preload torch_npu, .so lib, custom ops, and plain env flags.

    Called inside Worker post-import hooks (NEVER during lazy sitecustomize.py
    startup) so torch.compile(fullgraph=True, dynamic=True) never sees os.path,
    os.environ, ctypes, or importlib calls in traced forward() methods.
    """
    global _RUNTIME_INITIALIZED, _GDN_LIB, _GDN_ACTIVE
    global _USE_FUSED_CONV, _USE_CUSTOM_RGDR, _USE_NORM_QUANT
    global _USE_PREFILL, _USE_PREFILL_FWD, _QUANT_NZ_MODE
    _ensure_torch()
    if _RUNTIME_INITIALIZED:
        return
    _GDN_LIB = get_gdn_27b_lib()
    _GDN_ACTIVE = (_GDN_LIB is not None) and _HAS_TORCH_NPU
    _USE_FUSED_CONV = _env_flag("QWEN38_GDN_CONV_PREP_ASCENDC", "1")
    _USE_CUSTOM_RGDR = _env_flag("QWEN38_GDN_RECURRENT_ASCENDC", "1")
    _USE_NORM_QUANT = _env_flag("QWEN38_GDN_NORM_QUANT_ASCENDC", "1")
    _USE_PREFILL = _env_flag("QWEN38_GDN_PREFILL_ASCENDC", "1")
    _USE_PREFILL_FWD = _env_flag("QWEN38_GDN_PREFILL_FWD_ASCENDC", "1")
    _QUANT_NZ_MODE = _parse_quant_nz_mode()
    _register_custom_ops_if_vllm_available()
    _RUNTIME_INITIALIZED = True

GDN_CHUNK_SIZE = 64
GDN_MAX_HEAD_DIM = 128
GDN_MAX_SPEC_Q = 8
_SCALE_STRIDE8_MAX_ROWS = 63
_AUTO_NZ_MAX_ROWS = 64


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _resolve_quant_nz(rows: int, quant_nz: bool | None = None, quant_nz_mode: int | None = None) -> bool:
    if quant_nz is not None:
        return bool(quant_nz)
    mode = _QUANT_NZ_MODE if quant_nz_mode is None else int(quant_nz_mode)
    if mode == 0:
        return False
    if mode == 1:
        return True
    return rows <= _AUTO_NZ_MAX_ROWS


def is_enabled() -> bool:
    return _env_flag("QWEN38_GDN_ASCENDC", "1")


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        try:
            return bool(compiler.is_compiling())
        except Exception:
            return False
    return False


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


def _current_npu_stream_ptr() -> int:
    return int(torch.npu.current_stream().npu_stream)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _find_lib_path() -> str | None:
    env_path = os.environ.get("QWEN38_GDN_ASCENDC_LIB", "").strip()
    csrc_dir = os.environ.get("QWEN38_CSRC_DIR", "").strip()
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        env_path,
        os.path.join(csrc_dir, "libgdn_27b_ascendc_310p.so") if csrc_dir else "",
        os.path.join(os.path.dirname(here), "csrc", "libgdn_27b_ascendc_310p.so"),
        os.path.join(here, "libgdn_27b_ascendc_310p.so"),
        "/home/models/qwen38_v2_work/csrc/libgdn_27b_ascendc_310p.so",
        "/home/models/qwen38_v2_work/qwen38_v2/csrc/libgdn_27b_ascendc_310p.so",
        "/home/models/qwen38_v2_gdn/qwen38_v2/csrc/libgdn_27b_ascendc_310p.so",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


@cache
def get_gdn_27b_lib() -> ctypes.CDLL | None:
    """Lazily load and bind ``libgdn_27b_ascendc_310p.so`` once."""
    if not is_enabled():
        return None
    path = _find_lib_path()
    if path is None:
        logger.debug("[gdn_ascendc_27b] libgdn_27b_ascendc_310p.so not found; using stock 310P ops.")
        return None
    try:
        lib = ctypes.CDLL(path)
        vp = ctypes.c_void_p
        u32 = ctypes.c_uint32
        i32 = ctypes.c_int32
        f32 = ctypes.c_float
        rc_t = ctypes.c_int

        lib.launch_gdn_conv1d_prep_decode_fp16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, i32, u32, u32, u32, u32,
            f32, f32, f32,
        ]
        lib.launch_gdn_conv1d_prep_decode_fp16.restype = rc_t

        lib.launch_gdn_post_conv_prep_fp16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, u32, f32, f32, f32, u32,
        ]
        lib.launch_gdn_post_conv_prep_fp16.restype = rc_t

        lib.launch_gdn_recurrent_decode_strided_fp16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, u32, u32, u32, f32,
        ]
        lib.launch_gdn_recurrent_decode_strided_fp16.restype = rc_t

        lib.launch_gdn_rmsnorm_gated_quant_int8.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, u32, f32, u32, u32, u32, u32,
        ]
        lib.launch_gdn_rmsnorm_gated_quant_int8.restype = rc_t

        lib.launch_gdn_rmsnorm_gated_fp16.argtypes = [
            vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, f32, u32, u32,
        ]
        lib.launch_gdn_rmsnorm_gated_fp16.restype = rc_t

        lib.launch_gdn_prefill_wy_prep_fp16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            vp, vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, u32, u32, f32,
        ]
        lib.launch_gdn_prefill_wy_prep_fp16.restype = rc_t

        lib.launch_gdn_solve_tril_diag16_fp16.argtypes = [vp, vp, vp, vp, u32]
        lib.launch_gdn_solve_tril_diag16_fp16.restype = rc_t

        lib.launch_gdn_chunk_fwd_ho_fp16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            u32, u32, u32, u32, u32, u32, u32, u32, f32,
        ]
        lib.launch_gdn_chunk_fwd_ho_fp16.restype = rc_t

        logger.info("[gdn_ascendc_27b] Loaded native Ascend C++ GDN library: %s", path)
        return lib
    except Exception as exc:
        logger.warning("[gdn_ascendc_27b] Failed to load %s (%s); using stock ops.", path, exc)
        return None


# ---------------------------------------------------------------------------
# Low-level C++ kernel wrappers (direct stream launch, ACLGraph-safe)
# ---------------------------------------------------------------------------


def gdn_conv1d_prep_decode_ascendc(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    conv_w_t: torch.Tensor,
    conv_state: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    cache_indices: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    *,
    conv_bias: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
    ba_row_stride: int = 0,
    pad_slot_id: int = -1,
    activation_mode: int = 1,
    eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused decode causal_conv1d_update + SiLU + Q/K L2Norm + V copy + GDN gating."""
    _ensure_torch()
    lib = get_gdn_27b_lib()
    assert lib is not None
    T = int(mixed_qkv.shape[0])
    num_reqs = int(cache_indices.shape[0])
    conv_dim = (num_k_heads * 2 + num_v_heads) * head_dim
    device = mixed_qkv.device

    # Zero-copy strided mixed_qkv support (e.g. mixed_qkvz[:, :2560] with stride 4096)
    if (
        mixed_qkv.ndim == 2
        and mixed_qkv.stride(1) == 1
        and mixed_qkv.stride(0) >= conv_dim
        and (int(mixed_qkv.stride(0)) % 16 == 0)
        and (mixed_qkv.data_ptr() % 32 == 0)
    ):
        mq_in = mixed_qkv
        qkv_row_stride = int(mixed_qkv.stride(0))
    else:
        mq_in = mixed_qkv.contiguous()
        qkv_row_stride = conv_dim

    is_spec = 1 if (query_start_loc is not None and num_accepted_tokens is not None) else 0
    qsl_i32 = (
        query_start_loc if (query_start_loc is None or (query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous()))
        else query_start_loc.to(torch.int32).contiguous()
    )
    cidx_i32 = (
        cache_indices if (cache_indices.dtype == torch.int32 and cache_indices.is_contiguous())
        else cache_indices.to(torch.int32).contiguous()
    )
    acc_i32 = (
        num_accepted_tokens if (num_accepted_tokens is None or (num_accepted_tokens.dtype == torch.int32 and num_accepted_tokens.is_contiguous()))
        else num_accepted_tokens.to(torch.int32).contiguous()
    )
    vt_i32 = (
        valid_tokens if (valid_tokens is None or (valid_tokens.dtype == torch.int32 and valid_tokens.is_contiguous()))
        else valid_tokens.to(torch.int32).contiguous()
    )

    q_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=device)
    k_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=device)
    v_out = torch.empty((T, num_v_heads, head_dim), dtype=torch.float16, device=device)
    g_aligned = ((T * num_v_heads + 7) // 8) * 8
    beta_aligned = ((T * num_v_heads + 15) // 16) * 16
    g_buf = torch.empty((g_aligned,), dtype=torch.float32, device=device)
    beta_buf = torch.empty((beta_aligned,), dtype=torch.float16, device=device)

    rc = lib.launch_gdn_conv1d_prep_decode_fp16(
        _current_npu_stream_ptr(),
        mq_in.data_ptr(),
        ba.data_ptr(),
        conv_w_t.data_ptr(),
        conv_bias.data_ptr() if conv_bias is not None else 0,
        conv_state.data_ptr(),
        neg_exp_a.data_ptr(),
        dt_bias.data_ptr(),
        qsl_i32.data_ptr() if qsl_i32 is not None else 0,
        cidx_i32.data_ptr(),
        acc_i32.data_ptr() if acc_i32 is not None else 0,
        vt_i32.data_ptr() if vt_i32 is not None else 0,
        q_out.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        g_buf.data_ptr(),
        beta_buf.data_ptr(),
        T,
        num_reqs,
        num_k_heads,
        num_v_heads,
        head_dim,
        qkv_row_stride,
        int(ba_row_stride),
        int(conv_state.shape[0]),
        int(conv_state.shape[1]),
        g_aligned,
        beta_aligned,
        int(pad_slot_id),
        is_spec,
        1 if conv_bias is not None else 0,
        int(activation_mode),
        1 if vt_i32 is not None else 0,
        float(eps),
        float(softplus_beta),
        float(softplus_threshold),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_conv1d_prep_decode_fp16 failed with rc={rc}")
    return (
        q_out,
        k_out,
        v_out,
        g_buf[: T * num_v_heads].view(T, num_v_heads),
        beta_buf[: T * num_v_heads].view(T, num_v_heads),
    )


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
    """Standalone post-conv L2Norm(Q, K) + V copy + GDN gating (any Hv<=32)."""
    _ensure_torch()
    lib = get_gdn_27b_lib()
    assert lib is not None
    T = int(mixed_qkv.shape[0])
    device = mixed_qkv.device
    mq_c = mixed_qkv if mixed_qkv.is_contiguous() else mixed_qkv.contiguous()
    q_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=device)
    k_out = torch.empty((T, num_k_heads, head_dim), dtype=torch.float16, device=device)
    v_out = torch.empty((T, num_v_heads, head_dim), dtype=torch.float16, device=device)
    g_aligned = ((T * num_v_heads + 7) // 8) * 8
    beta_aligned = ((T * num_v_heads + 15) // 16) * 16
    g_buf = torch.empty((g_aligned,), dtype=torch.float32, device=device)
    beta_buf = torch.empty((beta_aligned,), dtype=torch.float16, device=device)
    rc = lib.launch_gdn_post_conv_prep_fp16(
        _current_npu_stream_ptr(),
        mq_c.data_ptr(),
        ba.data_ptr(),
        neg_exp_a.data_ptr(),
        dt_bias.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        g_buf.data_ptr(),
        beta_buf.data_ptr(),
        T,
        num_k_heads,
        num_v_heads,
        head_dim,
        g_aligned,
        beta_aligned,
        float(eps),
        float(softplus_beta),
        float(softplus_threshold),
        int(ba_row_stride),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_post_conv_prep_fp16 failed with rc={rc}")
    return (
        q_out,
        k_out,
        v_out,
        g_buf[: T * num_v_heads].view(T, num_v_heads),
        beta_buf[: T * num_v_heads].view(T, num_v_heads),
    )


def gdn_recurrent_decode_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    num_accepted_tokens: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """8-core UB-resident multi-step Recurrent Gated Delta Rule (D=128, Q<=8)."""
    _ensure_torch()
    lib = get_gdn_27b_lib()
    assert lib is not None
    T, Hk, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    Hv = int(v.shape[1])
    num_reqs = int(cu_seqlens.shape[0]) - 1
    num_state_slots = int(state.shape[0])
    scale_val = (D ** -0.5) if scale is None else float(scale)

    cu_i32 = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.to(torch.int32).contiguous()
    fs_i32 = state_indices.to(torch.int32).contiguous()
    state_row_width = fs_i32.shape[1] if fs_i32.ndim == 2 else 0
    acc_i32 = (
        num_accepted_tokens if (num_accepted_tokens is None or (num_accepted_tokens.dtype == torch.int32 and num_accepted_tokens.is_contiguous()))
        else num_accepted_tokens.to(torch.int32).contiguous()
    )
    vt_i32 = (
        valid_tokens if (valid_tokens is None or (valid_tokens.dtype == torch.int32 and valid_tokens.is_contiguous()))
        else valid_tokens.to(torch.int32).contiguous()
    )
    if out is None:
        out = torch.empty((T, Hv, D), dtype=torch.float16, device=q.device)
    else:
        assert out.is_contiguous() and out.shape[:3] == (T, Hv, D)

    rc = lib.launch_gdn_recurrent_decode_strided_fp16(
        _current_npu_stream_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        g.data_ptr(),
        beta.data_ptr(),
        state.data_ptr(),
        cu_i32.data_ptr(),
        fs_i32.data_ptr(),
        acc_i32.data_ptr() if acc_i32 is not None else 0,
        vt_i32.data_ptr() if vt_i32 is not None else 0,
        out.data_ptr(),
        T,
        num_reqs,
        Hk,
        Hv,
        num_state_slots,
        state_row_width,
        1 if acc_i32 is not None else 0,
        1 if vt_i32 is not None else 0,
        float(scale_val),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_recurrent_decode_strided_fp16 failed with rc={rc}")
    return out


def gdn_rmsnorm_gated_quant_int8_ascendc(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    act_mode: int,
    valid_tokens: torch.Tensor | None = None,
    *,
    quant_nz: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNormGated (strided z) + per-token symmetric INT8 DynamicQuant (ND or FRACTAL_NZ)."""
    _ensure_torch()
    lib = get_gdn_27b_lib()
    assert lib is not None
    T = int(x.shape[0])
    if x.ndim == 2:
        H = 1
        D = int(x.shape[1])
        x_c = x if x.is_contiguous() else x.contiguous()
        if z.ndim == 2 and z.stride(-1) == 1 and (z.stride(0) % 16 == 0) and (z.data_ptr() % 32 == 0):
            z_ptr = z.data_ptr()
            z_row_stride = int(z.stride(0))
        else:
            z_c = z.contiguous()
            z_ptr = z_c.data_ptr()
            z_row_stride = D
    else:
        H = int(x.shape[1])
        D = int(x.shape[2])
        x_c = x if x.is_contiguous() else x.contiguous()
        if (
            z.ndim == 3
            and z.stride(2) == 1
            and z.stride(1) == D
            and (z.stride(0) % 16 == 0)
            and (z.data_ptr() % 32 == 0)
        ):
            z_ptr = z.data_ptr()
            z_row_stride = int(z.stride(0))
        else:
            z_c = z.contiguous()
            z_ptr = z_c.data_ptr()
            z_row_stride = H * D

    w_c = weight if (weight.dtype == torch.float16 and weight.is_contiguous()) else weight.to(torch.float16).contiguous()
    use_nz = bool(quant_nz) and (torch_npu is not None)
    if use_nz:
        q_out = torch_npu.empty_with_format((T, H * D), dtype=torch.int8, device=x.device, acl_format=29)
    else:
        q_out = torch.empty((T, H * D), dtype=torch.int8, device=x.device)

    if T <= _SCALE_STRIDE8_MAX_ROWS:
        scale_stride = 8
        scale_aligned = T * 8
        scale_buf = torch.empty((T, 8), dtype=torch.float32, device=x.device)
        scale_view = scale_buf[:, 0]
    else:
        scale_stride = 1
        scale_aligned = ((T + 15) // 16) * 16
        scale_buf = torch.empty((scale_aligned,), dtype=torch.float32, device=x.device)
        scale_view = scale_buf[:T]

    rc = lib.launch_gdn_rmsnorm_gated_quant_int8(
        _current_npu_stream_ptr(),
        x_c.data_ptr(),
        z_ptr,
        w_c.data_ptr(),
        valid_tokens.data_ptr() if valid_tokens is not None else 0,
        q_out.data_ptr(),
        scale_buf.data_ptr(),
        T,
        H,
        D,
        z_row_stride,
        0,
        scale_aligned,
        float(eps),
        int(act_mode),
        1 if valid_tokens is not None else 0,
        1 if use_nz else 0,
        scale_stride,
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_rmsnorm_gated_quant_int8 failed with rc={rc}")
    return q_out, scale_view


def gdn_rmsnorm_gated_fp16_ascendc(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    act_mode: int,
    valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused RMSNormGated -> FP16 output (fallback for unquantized out_proj)."""
    _ensure_torch()
    lib = get_gdn_27b_lib()
    assert lib is not None
    orig_shape = x.shape
    D = int(x.shape[-1])
    if x.ndim == 2:
        T, H = int(x.shape[0]), 1
        x_c = x if x.is_contiguous() else x.contiguous()
        if z.ndim == 2 and z.stride(-1) == 1 and (z.stride(0) % 16 == 0) and (z.data_ptr() % 32 == 0):
            z_ptr, z_row_stride = z.data_ptr(), int(z.stride(0))
        else:
            z_c = z.contiguous()
            z_ptr, z_row_stride = z_c.data_ptr(), D
    else:
        T, H = int(x.shape[0]), int(x.shape[1])
        x_c = x if x.is_contiguous() else x.contiguous()
        if (
            z.ndim == 3
            and z.stride(2) == 1
            and z.stride(1) == D
            and (z.stride(0) % 16 == 0)
            and (z.data_ptr() % 32 == 0)
        ):
            z_ptr, z_row_stride = z.data_ptr(), int(z.stride(0))
        else:
            z_c = z.contiguous()
            z_ptr, z_row_stride = z_c.data_ptr(), H * D

    w_c = weight if (weight.dtype == torch.float16 and weight.is_contiguous()) else weight.to(torch.float16).contiguous()
    out = torch.empty((T, H, D), dtype=torch.float16, device=x.device)
    rc = lib.launch_gdn_rmsnorm_gated_fp16(
        _current_npu_stream_ptr(),
        x_c.data_ptr(),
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


# ---------------------------------------------------------------------------
# GDN Prefill Ascend C++ WY + Cube FwdH/FwdO (48 layers/prefill)
# ---------------------------------------------------------------------------


def _build_chunk_map_and_metadata(
    batch_size: int,
    seq_len: int,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int = GDN_CHUNK_SIZE,
) -> tuple[list[int], list[int], list[tuple[int, int, int]], list[int] | None, list[int] | None, int]:
    chunk_map: list[int] = []
    seq_info: list[int] = []
    seq_ranges: list[tuple[int, int, int]] = []

    if cu_seqlens is None:
        chunks_per_seq = _cdiv(seq_len, chunk_size) if seq_len > 0 else 0
        for b in range(batch_size):
            seq_ranges.append((b, 0, seq_len))
            seq_info.extend((b * chunks_per_seq, (b + 1) * chunks_per_seq))
            base = b * seq_len
            for c in range(chunks_per_seq):
                off = c * chunk_size
                vlen = min(chunk_size, seq_len - off)
                chunk_map.extend((base + off, vlen))
        return chunk_map, seq_info, seq_ranges, None, None, batch_size

    cu_cpu = cu_seqlens.detach().to(torch.int64).cpu().tolist()
    num_seqs = len(cu_cpu) - 1
    padded_cu = [0]
    chunk_indices: list[int] = []
    compact_seq_idx = 0
    out_cursor = 0
    chunk_cursor = 0

    for seq_idx in range(num_seqs):
        start = int(cu_cpu[seq_idx])
        end = int(cu_cpu[seq_idx + 1])
        s_len = max(0, end - start)
        n_chunks = _cdiv(s_len, chunk_size) if s_len > 0 else 0
        seq_info.extend((chunk_cursor, chunk_cursor + n_chunks))
        chunk_cursor += n_chunks
        for c in range(n_chunks):
            off = c * chunk_size
            vlen = min(chunk_size, s_len - off)
            chunk_map.extend((start + off, vlen))
            chunk_indices.extend((compact_seq_idx, c))
        if n_chunks > 0:
            compact_seq_idx += 1
        seq_ranges.append((0, out_cursor, out_cursor + s_len))
        out_cursor += s_len
        padded_cu.append(padded_cu[-1] + n_chunks * chunk_size)

    return chunk_map, seq_info, seq_ranges, padded_cu, chunk_indices, num_seqs


@cache
def _v11_solve(path):
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_SOLVE_LIB must be an absolute path')
    fn = ctypes.CDLL(path).launch_gdn_v11_solve
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
    fn.restype = ctypes.c_int
    logger.warning('[V11-SOLVE] loaded %s', path)
    return fn


@cache
def _v11_solve64(path):
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_SOLVE64_LIB must be an absolute path')
    fn = ctypes.CDLL(path).launch_gdn_v11_solve64
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
    fn.restype = ctypes.c_int
    logger.warning('[V11-SOLVE64] loaded %s', path)
    return fn


@cache
def _v11_ho(path):
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_HO_LIB must be an absolute path')
    fn = ctypes.CDLL(path).launch_gdn_v11_ho
    fn.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_uint32] * 8 + [ctypes.c_float]
    fn.restype = ctypes.c_int
    logger.warning('[V11-HO] loaded %s', path)
    return fn


@cache
def _v11_ho_ckpt(path):
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_HO_LIB must be an absolute path')
    lib = ctypes.CDLL(path)
    fn = getattr(lib, 'launch_gdn_v11_ho_ckpt', None)
    if fn is None:
        return None
    fn.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 9 + [ctypes.c_float]
    fn.restype = ctypes.c_int
    logger.warning('[V11-HO-CKPT] loaded %s', path)
    return fn


def _gdn_wy_prepare_flat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    eps: float = 1e-6,
):
    lib = get_gdn_27b_lib()
    assert lib is not None

    batch_size, seq_len, num_k_heads, head_dim = q.shape
    num_v_heads = v.shape[2]
    device = q.device

    # Cache chunk_map/seq_info device tensors across all 48 GDN layers per prefill step
    # (eliminates 47 redundant D2H .cpu().tolist() syncs + 47 H2D copies per prefill!).
    meta_cached = None
    step_cache = None
    try:
        from vllm.forward_context import get_forward_context
        fc = get_forward_context()
        if fc is not None and getattr(fc, "attn_metadata", None) is not None:
            step_cache = _get_step_cache(fc)
            meta_key = (
                "prefill_chunk_meta",
                batch_size,
                seq_len,
                cu_seqlens.data_ptr() if cu_seqlens is not None else 0,
                tuple(cu_seqlens.shape) if cu_seqlens is not None else (),
            )
            meta_cached = step_cache.get(meta_key)
    except Exception:
        step_cache = None

    if meta_cached is not None:
        chunk_map_t, seq_info_t, num_chunks, seq_ranges, cu_list, chunk_indices_list, num_states = meta_cached
    else:
        chunk_map_list, seq_info_list, seq_ranges, cu_list, chunk_indices_list, num_states = (
            _build_chunk_map_and_metadata(batch_size, seq_len, cu_seqlens, GDN_CHUNK_SIZE)
        )
        num_chunks = len(chunk_map_list) // 2
        meta_cat = torch.tensor(chunk_map_list + seq_info_list, dtype=torch.int32, device=device)
        chunk_map_t = meta_cat[: len(chunk_map_list)]
        seq_info_t = meta_cat[len(chunk_map_list) :]
        if step_cache is not None:
            step_cache[meta_key] = (
                chunk_map_t, seq_info_t, num_chunks, seq_ranges, cu_list, chunk_indices_list, num_states,
            )

    if num_chunks == 0:
        empty_qk = q.new_empty((num_k_heads, 0, head_dim))
        empty_v = v.new_empty((num_v_heads, 0, head_dim))
        empty_g = g.new_empty((num_v_heads, 0), dtype=torch.float32)
        return (
            empty_qk, empty_qk, empty_v, empty_v, empty_g,
            chunk_map_t, seq_info_t, 0, seq_ranges, cu_list, chunk_indices_list, num_states,
        )

    total_tokens = batch_size * seq_len
    t_pad_total = num_chunks * GDN_CHUNK_SIZE
    num_blocks = num_v_heads * num_chunks

    q_c = q.reshape(total_tokens, num_k_heads, head_dim).contiguous()
    k_c = k.reshape(total_tokens, num_k_heads, head_dim).contiguous()
    v_c = v.reshape(total_tokens, num_v_heads, head_dim).contiguous()
    g_c = g.reshape(total_tokens, num_v_heads).to(torch.float32).contiguous()
    beta_is_fp32 = 1 if beta.dtype == torch.float32 else 0
    beta_c = (
        beta.reshape(total_tokens, num_v_heads).contiguous()
        if beta_is_fp32
        else beta.reshape(total_tokens, num_v_heads).to(torch.float16).contiguous()
    )

    q_kernel_flat = torch.empty((num_k_heads, t_pad_total, head_dim), dtype=torch.float16, device=device)
    k_kernel_flat = torch.empty((num_k_heads, t_pad_total, head_dim), dtype=torch.float16, device=device)
    k_exp = torch.empty((num_blocks, GDN_CHUNK_SIZE, head_dim), dtype=torch.float16, device=device)
    k_beta = torch.empty((num_blocks, GDN_CHUNK_SIZE, head_dim), dtype=torch.float16, device=device)
    v_beta = torch.empty((num_blocks, GDN_CHUNK_SIZE, head_dim), dtype=torch.float16, device=device)
    k_beta_exp_g = torch.empty((num_blocks, GDN_CHUNK_SIZE, head_dim), dtype=torch.float16, device=device)
    g_kernel_flat = torch.empty((num_v_heads, t_pad_total), dtype=torch.float32, device=device)

    rc1 = lib.launch_gdn_prefill_wy_prep_fp16(
        _current_npu_stream_ptr(),
        q_c.data_ptr(),
        k_c.data_ptr(),
        v_c.data_ptr(),
        g_c.data_ptr(),
        beta_c.data_ptr(),
        chunk_map_t.data_ptr(),
        q_kernel_flat.data_ptr(),
        k_kernel_flat.data_ptr(),
        k_exp.data_ptr(),
        k_beta.data_ptr(),
        v_beta.data_ptr(),
        k_beta_exp_g.data_ptr(),
        g_kernel_flat.data_ptr(),
        total_tokens,
        num_chunks,
        num_k_heads,
        num_v_heads,
        head_dim,
        1 if use_qk_l2norm_in_kernel else 0,
        beta_is_fp32,
        float(eps),
    )
    if rc1 != 0:
        raise RuntimeError(f"launch_gdn_prefill_wy_prep_fp16 failed with rc={rc1}")

    kk_raw = torch.bmm(k_beta, k_exp.transpose(1, 2))
    if not kk_raw.is_contiguous():
        kk_raw = kk_raw.contiguous()

    a_mat = torch.empty((num_blocks, GDN_CHUNK_SIZE, GDN_CHUNK_SIZE), dtype=torch.float16, device=device)
    solve = lib.launch_gdn_solve_tril_diag16_fp16
    path64 = os.getenv('QWEN38_V11_SOLVE64_LIB')
    path = path64 or os.getenv('QWEN38_V11_SOLVE_LIB')
    merged = False
    if (path and batch_size == num_states == 1 and cu_seqlens is None
            and num_v_heads == 12 and 1 <= num_blocks <= 768
            and os.getenv('QWEN38_V9_HALF') == '1'):
        merged = bool(path64)
        solve = _v11_solve64(path) if merged else _v11_solve(path)
    rc2 = solve(
        _current_npu_stream_ptr(),
        kk_raw.data_ptr(),
        g_kernel_flat.data_ptr(),
        a_mat.data_ptr(),
        num_blocks,
    )
    if rc2 != 0:
        raise RuntimeError(f"launch_gdn_solve_tril_diag16_fp16 failed with rc={rc2}")

    fast_merge = False
    if not merged and os.getenv('QWEN38_V8_MERGE_LIB'):
        if __package__:
            from . import v8_merge
        else:
            import v8_merge
        fast_merge = v8_merge.enabled(batch_size, seq_len, num_states, num_v_heads, num_blocks)
    if merged:
        a_inv = a_mat
    elif fast_merge:
        a_inv = v8_merge.merge(a_mat)
    else:
        # Exact block-doubling Cube merge: 16x16 -> 32x32 -> 64x64
        m_d0 = torch.cat((a_mat[:, 0:16, 0:16], a_mat[:, 32:48, 32:48]), dim=0)
        m_d1 = torch.cat((a_mat[:, 16:32, 16:32], a_mat[:, 48:64, 48:64]), dim=0)
        a_off16 = torch.cat((a_mat[:, 16:32, 0:16], a_mat[:, 48:64, 32:48]), dim=0)
        m_off16 = torch.bmm(torch.bmm(m_d1, a_off16), m_d0)
        a_mat[:, 16:32, 0:16].copy_(m_off16[:num_blocks])
        a_mat[:, 48:64, 32:48].copy_(m_off16[num_blocks:])

        m_top = a_mat[:, 0:32, 0:32].contiguous()
        m_bot_d = a_mat[:, 32:64, 32:64].contiguous()
        a_bot32 = a_mat[:, 32:64, 0:32].contiguous()
        m_bot_off = torch.bmm(torch.bmm(m_bot_d, a_bot32), m_top)
        a_mat[:, 32:64, 0:32].copy_(m_bot_off)
        a_inv = a_mat

    u_flat = torch.bmm(a_inv, v_beta).reshape(num_v_heads, t_pad_total, head_dim)
    w_flat = torch.bmm(a_inv, k_beta_exp_g).reshape(num_v_heads, t_pad_total, head_dim)
    if not u_flat.is_contiguous():
        u_flat = u_flat.contiguous()
    if not w_flat.is_contiguous():
        w_flat = w_flat.contiguous()

    return (
        q_kernel_flat,
        k_kernel_flat,
        w_flat,
        u_flat,
        g_kernel_flat,
        chunk_map_t,
        seq_info_t,
        num_chunks,
        seq_ranges,
        cu_list,
        chunk_indices_list,
        num_states,
    )


def chunk_gated_delta_rule_27b_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    _fallback_fn: Any = None,
    _return_state_view: bool = False,
    _ckpt_chunk: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Drop-in Ascend C++ accelerated replacement for ``chunk_gated_delta_rule_310``."""
    _ensure_torch()
    lib = _GDN_LIB if _RUNTIME_INITIALIZED else get_gdn_27b_lib()
    ascend_ops = getattr(torch.ops, "_C_ascend", None)
    use_prefill = _USE_PREFILL if _RUNTIME_INITIALIZED else _env_flag("QWEN38_GDN_PREFILL_ASCENDC", "1")
    use_prefill_fwd = _USE_PREFILL_FWD if _RUNTIME_INITIALIZED else _env_flag("QWEN38_GDN_PREFILL_FWD_ASCENDC", "1")
    use_fused_fwd = (
        lib is not None
        and use_prefill_fwd
        and q.shape[-1] == 128
    )
    has_stock_fwd = (
        ascend_ops is not None
        and hasattr(ascend_ops, "chunk_gated_delta_rule_fwd_h_vllm")
        and hasattr(ascend_ops, "chunk_fwd_o_vllm")
    )
    can_fast = (
        lib is not None
        and use_prefill
        and not head_first
        and not _is_torch_compiling()
        and g is not None
        and beta is not None
        and q.device.type == "npu"
        and not _is_npu_capturing(q.device)
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and v.dtype == torch.float16
        and g.dtype in (torch.float32, torch.float16)
        and beta.dtype in (torch.float16, torch.float32)
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
        and (v.shape[-2] % q.shape[-2]) == 0
        and (use_fused_fwd or has_stock_fwd)
    )
    if not can_fast:
        if _fallback_fn is not None:
            return _fallback_fn(
                q, k, v, g, beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                head_first=head_first,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
        raise RuntimeError("chunk_gated_delta_rule_27b_fast ineligible and no fallback provided.")

    input_was_tnd = False
    if q.ndim == 3:
        if cu_seqlens is None:
            raise ValueError("TND inputs require cu_seqlens.")
        q_4d, k_4d, v_4d = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        g_3d, beta_3d = g.unsqueeze(0), beta.unsqueeze(0)
        input_was_tnd = True
    elif q.ndim == 4:
        q_4d, k_4d, v_4d, g_3d, beta_3d = q, k, v, g, beta
    else:
        raise ValueError(f"Unsupported q ndim={q.ndim}")

    batch_size, original_tokens, num_k_heads, head_dim = q_4d.shape
    num_v_heads = v_4d.shape[2]
    scale_val = (head_dim ** -0.5) if scale is None else float(scale)

    (
        q_flat,
        k_flat,
        w_flat,
        u_flat,
        g_flat,
        chunk_map_t,
        seq_info_t,
        num_chunks,
        seq_ranges,
        cu_list,
        chunk_indices_list,
        num_states,
    ) = _gdn_wy_prepare_flat(
        q_4d,
        k_4d,
        v_4d,
        g_3d,
        beta_3d,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    if num_chunks == 0:
        empty_out = v.new_empty((0, *v_4d.shape[2:])) if input_was_tnd else v.new_empty(v_4d.shape)
        return empty_out, (initial_state if output_final_state else None)

    if use_fused_fwd:
        total_tokens = batch_size * original_tokens
        out_flat = torch.empty((total_tokens, num_v_heads, head_dim), dtype=torch.float16, device=v_4d.device)

        has_init_state = 0
        init_state_is_fp32 = 0
        init_state_ptr = 0
        state_kv: torch.Tensor | None = None
        if initial_state is not None:
            has_init_state = 1
            if initial_state.dtype == torch.float32:
                init_state_is_fp32 = 1
                state_kv = initial_state.transpose(-1, -2).contiguous()
            else:
                state_kv = initial_state.to(torch.float16).transpose(-1, -2).contiguous()
            init_state_ptr = state_kv.data_ptr()

        final_state_kv: torch.Tensor | None = None
        final_state_ptr = 0
        if output_final_state:
            final_state_kv = torch.empty(
                (num_states, num_v_heads, head_dim, head_dim), dtype=torch.float32, device=v_4d.device
            )
            final_state_ptr = final_state_kv.data_ptr()

        ho = lib.launch_gdn_chunk_fwd_ho_fp16
        path = os.getenv('QWEN38_V11_HO_LIB')
        use_v11_ho = (
            bool(path) and batch_size == num_states == 1 and cu_seqlens is None
            and num_k_heads == 4 and num_v_heads == 12 and output_final_state
            and init_state_is_fp32 and 1 <= total_tokens <= 4096
            and num_chunks == _cdiv(total_tokens, GDN_CHUNK_SIZE)
            and os.getenv('QWEN38_V9_HALF') == '1'
        )
        ckpt_state_kv: torch.Tensor | None = None
        if _ckpt_chunk > 0:
            if not use_v11_ho or _ckpt_chunk > num_chunks:
                raise RuntimeError(
                    f'mid-chunk SSM checkpoint requires v11_ho with 1 <= _ckpt_chunk <= {num_chunks}, '
                    f'got _ckpt_chunk={_ckpt_chunk}, use_v11_ho={use_v11_ho}'
                )
            ho_ckpt = _v11_ho_ckpt(path)
            if ho_ckpt is None:
                raise RuntimeError('v11_ho DSO missing launch_gdn_v11_ho_ckpt')
            ckpt_state_kv = torch.empty(
                (num_states, num_v_heads, head_dim, head_dim), dtype=torch.float32, device=v_4d.device
            )
            rc = ho_ckpt(
                _current_npu_stream_ptr(),
                q_flat.data_ptr(),
                k_flat.data_ptr(),
                w_flat.data_ptr(),
                u_flat.data_ptr(),
                g_flat.data_ptr(),
                init_state_ptr,
                seq_info_t.data_ptr(),
                chunk_map_t.data_ptr(),
                out_flat.data_ptr(),
                final_state_ptr,
                ckpt_state_kv.data_ptr(),
                total_tokens,
                num_states,
                num_chunks,
                int(_ckpt_chunk),
                num_k_heads,
                num_v_heads,
                has_init_state,
                init_state_is_fp32,
                1 if output_final_state else 0,
                float(scale_val),
            )
        else:
            if use_v11_ho:
                ho = _v11_ho(path)
            rc = ho(
                _current_npu_stream_ptr(),
                q_flat.data_ptr(),
                k_flat.data_ptr(),
                w_flat.data_ptr(),
                u_flat.data_ptr(),
                g_flat.data_ptr(),
                init_state_ptr,
                seq_info_t.data_ptr(),
                chunk_map_t.data_ptr(),
                out_flat.data_ptr(),
                final_state_ptr,
                total_tokens,
                num_states,
                num_chunks,
                num_k_heads,
                num_v_heads,
                has_init_state,
                init_state_is_fp32,
                1 if output_final_state else 0,
                float(scale_val),
            )
        if rc != 0:
            raise RuntimeError(f"launch_gdn_chunk_fwd_ho_fp16 failed with rc={rc}")

        out = out_flat if input_was_tnd else out_flat.view(batch_size, original_tokens, num_v_heads, head_dim)
        if not output_final_state:
            return out, None
        assert final_state_kv is not None
        # Only an internal FP32 midpoint is consumed directly by the inverse
        # transpose above. Public outputs and persisted checkpoints stay dense.
        final_state = final_state_kv.transpose(-1, -2)
        if not _return_state_view:
            final_state = final_state.contiguous()
        if initial_state is not None and initial_state.dtype != torch.float32:
            final_state = final_state.to(initial_state.dtype)
        if _ckpt_chunk > 0:
            assert ckpt_state_kv is not None
            ckpt_state = ckpt_state_kv.transpose(-1, -2).contiguous()
            return out, final_state, ckpt_state
        return out, final_state

    # Fallback: Ascend C++ WY + stock fwd_h/fwd_o
    t_pad_total = num_chunks * GDN_CHUNK_SIZE
    if batch_size == 1:
        q_kernel, k_kernel = q_flat.unsqueeze(0), k_flat.unsqueeze(0)
        u_kernel, w_kernel = u_flat.unsqueeze(0), w_flat.unsqueeze(0)
        g_kernel = g_flat.unsqueeze(0)
    else:
        t_pad_seq = t_pad_total // batch_size
        q_kernel = q_flat.view(num_k_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        k_kernel = k_flat.view(num_k_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        u_kernel = u_flat.view(num_v_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        w_kernel = w_flat.view(num_v_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        g_kernel = g_flat.view(num_v_heads, batch_size, t_pad_seq).transpose(0, 1).contiguous()

    state = (
        torch.zeros(num_states, num_v_heads, head_dim, head_dim, dtype=torch.float32, device=v_4d.device)
        if initial_state is None
        else initial_state
    )
    state_kernel = state.transpose(-1, -2).contiguous()
    h, v_new, final_state_kernel = ascend_ops.chunk_gated_delta_rule_fwd_h_vllm(
        k_kernel, w_kernel, u_kernel, g=g_kernel, gk=None,
        initial_state=state_kernel, output_final_state=output_final_state,
        chunk_size=GDN_CHUNK_SIZE, save_new_value=True,
        cu_seqlens=cu_list, chunk_indices=chunk_indices_list,
        use_exp2=False, transpose_state_layout=False,
    )
    o_kernel = ascend_ops.chunk_fwd_o_vllm(
        q_kernel, k_kernel, v_new, h, scale_val, g=g_kernel, g_gamma=None,
        cu_seqlens=cu_list, chunk_indices=chunk_indices_list,
        chunk_size=GDN_CHUNK_SIZE, transpose_state_layout=False,
    )
    out = o_kernel.transpose(1, 2).contiguous().to(v_4d.dtype)
    if cu_seqlens is not None:
        if len(seq_ranges) == 1 and seq_ranges[0][1] == 0 and seq_ranges[0][2] == original_tokens:
            out = out[:, :original_tokens]
            if input_was_tnd:
                out = out[0]
        else:
            unpadded = out.new_empty((1, original_tokens, *out.shape[2:]))
            padded_cursor = 0
            for _, start, end in seq_ranges:
                s_len = end - start
                p_len = _cdiv(s_len, GDN_CHUNK_SIZE) * GDN_CHUNK_SIZE if s_len > 0 else 0
                if s_len > 0:
                    unpadded[:, start:end] = out[:, padded_cursor : padded_cursor + s_len]
                padded_cursor += p_len
            out = unpadded[0] if input_was_tnd else unpadded
    else:
        out = out[:, :original_tokens]
    final_state = final_state_kernel.transpose(-1, -2).contiguous() if output_final_state else None
    return out, final_state


# ---------------------------------------------------------------------------
# Opaque torch.compile Custom Ops (ACLGraph-safe)
# ---------------------------------------------------------------------------


def _register_custom_ops_if_vllm_available() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    _ensure_torch()
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return

    # Make `torch` visible in module globals for PEP 563 schema inference inside
    # direct_register_custom_op without importing torch at module import time.
    globals()["torch"] = torch

    if not hasattr(torch.ops.vllm, "qwen38_gdn_rmsnorm_gated_quant_int8_310p"):
        def _op_quant(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            act_mode: int,
            quant_nz_mode: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            use_nz = (quant_nz_mode == 1) or (quant_nz_mode == 2 and int(x.shape[0]) <= _AUTO_NZ_MAX_ROWS)
            return gdn_rmsnorm_gated_quant_int8_ascendc(
                x, z, weight, eps, act_mode, quant_nz=use_nz
            )

        def _fake_quant(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            act_mode: int,
            quant_nz_mode: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del z, weight, eps, act_mode, quant_nz_mode
            rows = x.shape[0]
            dim = x.shape[1] * x.shape[2] if x.ndim == 3 else x.shape[1]
            return (
                x.new_empty((rows, dim), dtype=torch.int8),
                x.new_empty((rows,), dtype=torch.float32),
            )

        direct_register_custom_op(
            op_name="qwen38_gdn_rmsnorm_gated_quant_int8_310p",
            op_func=_op_quant,
            fake_impl=_fake_quant,
            mutates_args=[],
        )

    if not hasattr(torch.ops.vllm, "qwen38_gdn_rmsnorm_gated_quant_matmul_310p"):
        def _op_mm(
            x: torch.Tensor,
            z: torch.Tensor,
            norm_weight: torch.Tensor,
            proj_weight: torch.Tensor,
            proj_weight_scale: torch.Tensor,
            eps: float,
            act_mode: int,
            quant_nz_mode: int,
        ) -> torch.Tensor:
            assert torch_npu is not None
            use_nz = (quant_nz_mode == 1) or (quant_nz_mode == 2 and int(x.shape[0]) <= _AUTO_NZ_MAX_ROWS)
            qx, x_scale = gdn_rmsnorm_gated_quant_int8_ascendc(
                x, z, norm_weight, eps, act_mode, quant_nz=use_nz
            )
            return torch_npu.npu_quant_matmul(
                qx,
                proj_weight,
                proj_weight_scale,
                pertoken_scale=x_scale,
                bias=None,
                output_dtype=x.dtype,
            )

        def _fake_mm(
            x: torch.Tensor,
            z: torch.Tensor,
            norm_weight: torch.Tensor,
            proj_weight: torch.Tensor,
            proj_weight_scale: torch.Tensor,
            eps: float,
            act_mode: int,
            quant_nz_mode: int,
        ) -> torch.Tensor:
            del z, norm_weight, proj_weight, eps, act_mode, quant_nz_mode
            return x.new_empty((x.shape[0], proj_weight_scale.shape[0]))

        direct_register_custom_op(
            op_name="qwen38_gdn_rmsnorm_gated_quant_matmul_310p",
            op_func=_op_mm,
            fake_impl=_fake_mm,
            mutates_args=[],
        )

    if not hasattr(torch.ops.vllm, "qwen38_gdn_rmsnorm_gated_fp16_310p"):
        def _op_fp16(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            act_mode: int,
        ) -> torch.Tensor:
            if _GDN_ACTIVE and x.device.type == "npu" and x.dtype == torch.float16 and z.dtype == torch.float16:
                return gdn_rmsnorm_gated_fp16_ascendc(x, z, weight, eps, act_mode)
            y, _ = torch_npu.npu_rms_norm(x, weight, eps)
            g = torch.sigmoid(z) if act_mode == 0 else torch.nn.functional.silu(z)
            return torch.mul(y, g)

        def _fake_fp16(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            act_mode: int,
        ) -> torch.Tensor:
            del z, weight, eps, act_mode
            return x.new_empty(x.shape)

        direct_register_custom_op(
            op_name="qwen38_gdn_rmsnorm_gated_fp16_310p",
            op_func=_op_fp16,
            fake_impl=_fake_fp16,
            mutates_args=[],
        )

    _OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# Runtime Patches for v0.34.0rc1-310p
# ---------------------------------------------------------------------------


def _get_step_cache(forward_context: Any) -> dict[Any, Any]:
    cache_d = getattr(forward_context, "_qwen38_gdn_step_cache", None)
    if cache_d is None:
        cache_d = {}
        forward_context._qwen38_gdn_step_cache = cache_d
    return cache_d


def _get_or_cache_gdn_params(layer: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    neg_exp_a = getattr(layer, "_qwen38_neg_exp_a_f32", None)
    dt_bias_f = getattr(layer, "_qwen38_dt_bias_f32", None)
    conv_w_t = getattr(layer, "_qwen38_conv_w_t", None)
    if neg_exp_a is None or dt_bias_f is None or conv_w_t is None:
        neg_exp_a = (-torch.exp(layer.A_log.detach().float())).contiguous()
        dt_bias_f = layer.dt_bias.detach().float().contiguous()
        cw = layer.conv1d.weight.detach()
        conv_w_t = cw.view(cw.size(0), cw.size(2)).transpose(0, 1).to(torch.float16).contiguous()
        if not _is_npu_capturing(neg_exp_a.device):
            layer._qwen38_neg_exp_a_f32 = neg_exp_a
            layer._qwen38_dt_bias_f32 = dt_bias_f
            layer._qwen38_conv_w_t = conv_w_t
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
        stride0 = int(b.stride(0))
        return b, (0 if stride0 == 2 * Hv else stride0)
    return torch.cat((b.to(torch.float16), a.to(torch.float16)), dim=-1).contiguous(), 0


def _pack_state_rows(rows: torch.Tensor, cu: torch.Tensor, total_tokens: int) -> torch.Tensor:
    """The stock recurrent op expects packed indices, not per-request rows."""
    if rows.ndim == 1:
        return rows
    pos = torch.arange(total_tokens, device=rows.device, dtype=torch.int32)
    req = (pos[:, None] >= cu[None, 1:-1]).sum(dim=1)
    col = pos - cu.index_select(0, req)
    indices = req * rows.shape[1] + col
    return rows.flatten().index_select(0, indices.clamp_max(rows.numel() - 1))


def _get_cached_decode_meta(
    step_cache: dict[Any, Any],
    ssm_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cache_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    total_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    key = (
        "dec_meta",
        ssm_state_indices.data_ptr(),
        tuple(ssm_state_indices.shape),
        cu_seqlens.data_ptr(),
        tuple(cu_seqlens.shape),
        cache_indices.data_ptr(),
        tuple(cache_indices.stride()),
        num_accepted_tokens.data_ptr() if num_accepted_tokens is not None else 0,
        total_tokens,
    )
    cached = step_cache.get(key)
    if cached is not None:
        return cached

    cu_i32 = cu_seqlens.to(torch.int32).contiguous()
    # 310P can supply [request, checkpoint]. The fused conv reads one
    # cache line per request, while the recurrent kernel needs the full row.
    conv_slots = cache_indices[:, 0] if cache_indices.ndim == 2 else cache_indices
    cidx_i32 = conv_slots.to(torch.int32).contiguous()
    if ssm_state_indices.ndim == 1:
        state_indices = ssm_state_indices[:total_tokens].to(torch.int32).contiguous()
    else:
        # Keep every checkpoint in each row, including those beyond this
        # round's query length that may be needed for partial acceptance.
        state_indices = ssm_state_indices[:cu_i32.shape[0] - 1].to(torch.int32).contiguous()

    actual_seq_lengths = (cu_i32[1:] - cu_i32[:-1]).contiguous()
    accepted_tokens = None
    if num_accepted_tokens is not None:
        acc = num_accepted_tokens[: actual_seq_lengths.shape[0]].to(torch.int32).contiguous()
        accepted_tokens = torch.where(actual_seq_lengths > 0, acc, torch.zeros_like(acc)).contiguous()

    res = (cu_i32, cidx_i32, state_indices, actual_seq_lengths, accepted_tokens)
    step_cache[key] = res
    return res


def _patch_ragged_spec_recurrent(gdn_mod: types.ModuleType) -> None:
    """Keep full checkpoint rows in the stock mixed prefill/spec forward path."""
    from vllm_ascend._310p.ops.fla import gdn_310 as stock
    from vllm_ascend.utils import enable_sp

    original = stock.npu_recurrent_gated_delta_rule_310
    if getattr(gdn_mod, "npu_recurrent_gated_delta_rule_310", None) is not original:
        return

    @functools.wraps(original)
    def recurrent(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None,
        beta: torch.Tensor,
        state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> torch.Tensor:
        # The vendor kernel returns early when the *previous* acceptance exceeds
        # this step's row length. Compacting the table loses that checkpoint.
        rows = cu_seqlens.shape[0] - 1
        tokens = v.shape[1]
        if (
            num_accepted_tokens is None or g is None
            or cu_seqlens.ndim != 1 or num_accepted_tokens.shape != (rows,)
            or ssm_state_indices.shape != (rows, GDN_MAX_SPEC_Q)
            or not 0 < tokens < rows * GDN_MAX_SPEC_Q
            or q.shape != (1, tokens, 4, 128) or k.shape != q.shape
            or v.shape != (1, tokens, 12, 128) or g.shape != v.shape[:-1] or beta.shape != g.shape
            or state.shape[1:] != (12, 128, 128) or state.dtype != torch.float16 or not state.is_contiguous()
            or state.device.type != "npu" or enable_sp() or stock._EXTRA_CTX.capturing
            or torch.compiler.is_compiling() or state.device.index != torch.npu.current_device()
            or any(x.device != state.device for x in (q, k, v, g, beta, cu_seqlens, ssm_state_indices, num_accepted_tokens))
            or state.data_ptr() % 32 != 0
        ):
            return original(q, k, v, g, beta, state, cu_seqlens, ssm_state_indices,
                            num_accepted_tokens, use_qk_l2norm_in_kernel)

        if use_qk_l2norm_in_kernel:
            q, k = stock.l2norm_310p(q), stock.l2norm_310p(k)
        return gdn_recurrent_decode_ascendc(
            q.squeeze(0).half().contiguous(), k.squeeze(0).half().contiguous(),
            v.squeeze(0).half().contiguous(), g.squeeze(0).float().contiguous(),
            beta.squeeze(0).half().contiguous(), state, cu_seqlens, ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
        ).unsqueeze(0)

    # The attention module imports the helper by name; leave the global op alone.
    gdn_mod.npu_recurrent_gated_delta_rule_310 = recurrent


def _patch_310p_gdn_module(gdn_mod: types.ModuleType) -> None:
    _init_runtime_state()
    # Also ensure chunk_gated_delta_rule_310 rebind if prefill patch already installed
    chunk_mod_loaded = sys.modules.get("vllm_ascend._310p.ops.fla.chunk_gated_delta_rule")
    if (
        chunk_mod_loaded is not None
        and chunk_mod_loaded.__dict__.get("_qwen38_gdn_prefill_patched", False)
        and hasattr(gdn_mod, "chunk_gated_delta_rule_310")
    ):
        gdn_mod.chunk_gated_delta_rule_310 = chunk_mod_loaded.chunk_gated_delta_rule_310

    cls = getattr(gdn_mod, "AscendGatedDeltaNetAttention310", None)
    if cls is None or cls.__dict__.get("_qwen38_gdn_ascendc_patched", False):
        return

    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector
    from vllm_ascend.utils import enable_sp

    orig_forward_core = cls._forward_core
    gdn_active = _GDN_ACTIVE
    use_fused_conv = _USE_FUSED_CONV
    use_custom_rgdr = _USE_CUSTOM_RGDR
    if gdn_active and use_custom_rgdr:
        _patch_ragged_spec_recurrent(gdn_mod)

    @functools.wraps(orig_forward_core)
    def _forward_core_ascendc(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        if not gdn_active or mixed_qkv.dtype != torch.float16 or mixed_qkv.device.type != "npu":
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        assert isinstance(attn_metadata, dict)
        meta = attn_metadata[self.prefix]
        assert isinstance(meta, GDNAttentionMetadata)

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
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or int(self.conv1d.weight.size(2)) != 4
            or enable_sp()
        ):
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        num_actual_tokens = int(meta.num_actual_tokens)
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        head_dim = 128
        if num_v_heads > 32 or (num_v_heads % num_k_heads != 0):
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        step_cache = _get_step_cache(forward_context)
        neg_exp_a, dt_bias_f, conv_w_t = _get_or_cache_gdn_params(self)
        conv_state = self.kv_cache[0]
        ssm_state = self.kv_cache[1]
        activation_num = 1 if self.activation else 0

        if is_pure_spec:
            spec_meta = meta.spec_decode_metadata.spec_causal_conv1d
            num_spec = int(meta.num_spec_decodes)
            spec_qsl = spec_meta.query_start_loc[: num_spec + 1]
            spec_valid_tokens = spec_meta.query_start_loc[-1]
            # Check max Q_LEN <= 8 (uniform DFlash2 block_size=8 satisfies T <= num_spec * 8)
            if num_spec <= 0 or num_actual_tokens > num_spec * GDN_MAX_SPEC_Q:
                return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

            cu_i32, cidx_i32, fs_i32, asl_i32, acc_i32 = _get_cached_decode_meta(
                step_cache,
                meta.spec_state_indices_tensor[:num_spec],
                meta.spec_query_start_loc[: num_spec + 1],
                spec_meta.cache_indices[:num_spec],
                spec_meta.num_accepted_tokens[:num_spec],
                num_actual_tokens,
            )
            spec_qsl_i32 = step_cache.get(("spec_qsl_i32", spec_qsl.data_ptr(), num_spec))
            if spec_qsl_i32 is None:
                spec_qsl_i32 = spec_qsl.to(torch.int32).contiguous()
                step_cache[("spec_qsl_i32", spec_qsl.data_ptr(), num_spec)] = spec_qsl_i32
            vt_i32 = step_cache.get(("vt_i32", spec_valid_tokens.data_ptr()))
            if vt_i32 is None:
                vt_i32 = spec_valid_tokens.to(torch.int32).reshape(1).contiguous()
                step_cache[("vt_i32", spec_valid_tokens.data_ptr())] = vt_i32

            ba_in, ba_stride = _pack_ba_zero_copy(b[:num_actual_tokens], a[:num_actual_tokens])
            if use_fused_conv and conv_state.dtype == torch.float16 and conv_state.is_contiguous():
                q_in, k_in, v_in, g_in, beta_in = gdn_conv1d_prep_decode_ascendc(
                    mixed_qkv[:num_actual_tokens],
                    ba_in,
                    conv_w_t,
                    conv_state,
                    neg_exp_a,
                    dt_bias_f,
                    cidx_i32,
                    num_k_heads,
                    num_v_heads,
                    head_dim,
                    conv_bias=self.conv1d.bias,
                    query_start_loc=spec_qsl_i32,
                    num_accepted_tokens=acc_i32,
                    valid_tokens=vt_i32,
                    ba_row_stride=ba_stride,
                    pad_slot_id=PAD_SLOT_ID,
                    activation_mode=activation_num,
                )
            else:
                mq = torch.ops._C_ascend.npu_causal_conv1d_310(
                    mixed_qkv[:num_actual_tokens].contiguous(),
                    conv_w_t,
                    bias=self.conv1d.bias,
                    conv_states=conv_state,
                    query_start_loc=spec_qsl,
                    cache_indices=spec_meta.cache_indices[:num_spec],
                    initial_state_mode=None,
                    num_accepted_tokens=spec_meta.num_accepted_tokens[:num_spec],
                    activation_mode=activation_num,
                    pad_slot_id=PAD_SLOT_ID,
                    run_mode=1,
                )
                q_in, k_in, v_in, g_in, beta_in = gdn_post_conv_prep_ascendc(
                    mq, ba_in, neg_exp_a, dt_bias_f, num_k_heads, num_v_heads, head_dim, ba_row_stride=ba_stride
                )

            if use_custom_rgdr and ssm_state.dtype == torch.float16 and ssm_state.is_contiguous():
                out_view = core_attn_out[:num_actual_tokens]
                if out_view.is_contiguous() and (out_view.data_ptr() % 32 == 0):
                    gdn_recurrent_decode_ascendc(
                        q_in, k_in, v_in, g_in, beta_in, ssm_state,
                        cu_i32, fs_i32,
                        num_accepted_tokens=acc_i32,
                        valid_tokens=vt_i32,
                        scale=head_dim ** -0.5,
                        out=out_view,
                    )
                else:
                    co = gdn_recurrent_decode_ascendc(
                        q_in, k_in, v_in, g_in, beta_in, ssm_state,
                        cu_i32, fs_i32,
                        num_accepted_tokens=acc_i32,
                        valid_tokens=vt_i32,
                        scale=head_dim ** -0.5,
                    )
                    core_attn_out[:num_actual_tokens] = co
            else:
                co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=q_in, key=k_in, value=v_in, g=g_in, gk=None, beta=beta_in,
                    state=ssm_state, actual_seq_lengths=asl_i32,
                    ssm_state_indices=_pack_state_rows(fs_i32, cu_i32, num_actual_tokens),
                    num_accepted_tokens=acc_i32,
                    scale_value=head_dim ** -0.5,
                )
                core_attn_out[:num_actual_tokens] = co
        else:
            num_decodes = int(meta.num_decodes)
            cu_i32, cidx_i32, fs_i32, asl_i32, _ = _get_cached_decode_meta(
                step_cache,
                meta.non_spec_state_indices_tensor[:num_decodes],
                meta.non_spec_query_start_loc[: num_decodes + 1],
                meta.non_spec_state_indices_tensor[:num_decodes],
                None,
                num_decodes,
            )
            ba_in, ba_stride = _pack_ba_zero_copy(b[:num_decodes], a[:num_decodes])
            if use_fused_conv and conv_state.dtype == torch.float16 and conv_state.is_contiguous():
                q_in, k_in, v_in, g_in, beta_in = gdn_conv1d_prep_decode_ascendc(
                    mixed_qkv[:num_decodes],
                    ba_in,
                    conv_w_t,
                    conv_state,
                    neg_exp_a,
                    dt_bias_f,
                    cidx_i32,
                    num_k_heads,
                    num_v_heads,
                    head_dim,
                    conv_bias=self.conv1d.bias,
                    query_start_loc=None,
                    num_accepted_tokens=None,
                    valid_tokens=None,
                    ba_row_stride=ba_stride,
                    pad_slot_id=PAD_SLOT_ID,
                    activation_mode=activation_num,
                )
            else:
                mq = torch.ops._C_ascend.npu_causal_conv1d_310(
                    mixed_qkv[:num_decodes].contiguous(),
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
                q_in, k_in, v_in, g_in, beta_in = gdn_post_conv_prep_ascendc(
                    mq, ba_in, neg_exp_a, dt_bias_f, num_k_heads, num_v_heads, head_dim, ba_row_stride=ba_stride
                )

            if use_custom_rgdr and ssm_state.dtype == torch.float16 and ssm_state.is_contiguous():
                out_view = core_attn_out[:num_decodes]
                if out_view.is_contiguous() and (out_view.data_ptr() % 32 == 0):
                    gdn_recurrent_decode_ascendc(
                        q_in, k_in, v_in, g_in, beta_in, ssm_state,
                        cu_i32, fs_i32,
                        num_accepted_tokens=None,
                        valid_tokens=None,
                        scale=head_dim ** -0.5,
                        out=out_view,
                    )
                else:
                    co = gdn_recurrent_decode_ascendc(
                        q_in, k_in, v_in, g_in, beta_in, ssm_state,
                        cu_i32, fs_i32,
                        num_accepted_tokens=None,
                        valid_tokens=None,
                        scale=head_dim ** -0.5,
                    )
                    core_attn_out[:num_decodes] = co
            else:
                co = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=q_in, key=k_in, value=v_in, g=g_in, gk=None, beta=beta_in,
                    state=ssm_state, actual_seq_lengths=asl_i32,
                    ssm_state_indices=fs_i32.reshape(-1)[:num_decodes], num_accepted_tokens=None,
                    scale_value=head_dim ** -0.5,
                )
                core_attn_out[:num_decodes] = co

        maybe_save_kv_layer_to_connector("", [])

    cls._forward_core = _forward_core_ascendc
    cls._qwen38_gdn_ascendc_patched = True
    logger.info("[gdn_ascendc_27b] Patched AscendGatedDeltaNetAttention310._forward_core (fused conv1d+prep + UB RGDR).")


def _patch_qwen_gdn_output_projection(gdn_linear_mod: types.ModuleType) -> None:
    _init_runtime_state()
    cls = getattr(gdn_linear_mod, "QwenGatedDeltaNetAttention", None)
    if cls is None or cls.__dict__.get("_qwen38_norm_quant_patched", False):
        return
    if not _USE_NORM_QUANT:
        return

    has_op = hasattr(torch.ops.vllm, "qwen38_gdn_rmsnorm_gated_quant_matmul_310p")
    if not (_GDN_ACTIVE and has_op):
        return

    from vllm.distributed import tensor_model_parallel_all_reduce

    orig_output_projection = cls._output_projection
    quant_nz_mode = _QUANT_NZ_MODE

    @functools.wraps(orig_output_projection)
    def _output_projection_fused(self, core_attn_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        out_proj = self.out_proj
        w = getattr(out_proj, "weight", None)
        ws = getattr(out_proj, "weight_scale", None)
        if (
            core_attn_out.device.type == "npu"
            and core_attn_out.dtype == torch.float16
            and z.dtype == torch.float16
            and self.norm.group_size is None
            and self.norm.norm_before_gate
            and self.norm.activation in ("sigmoid", "silu", "swish")
            and getattr(out_proj, "bias", None) is None
            and isinstance(w, torch.Tensor)
            and w.dtype == torch.int8
            and isinstance(ws, torch.Tensor)
            and ws.dtype == torch.float32
            and ws.ndim == 1
        ):
            act_mode = 0 if self.norm.activation == "sigmoid" else 1
            out_parallel = torch.ops.vllm.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
                core_attn_out,
                z,
                self.norm.weight,
                w,
                ws,
                float(self.norm.eps),
                act_mode,
                quant_nz_mode,
            )
            if out_proj.reduce_results and out_proj.tp_size > 1:
                return tensor_model_parallel_all_reduce(out_parallel)
            return out_parallel
        return orig_output_projection(self, core_attn_out, z)

    cls._output_projection = _output_projection_fused
    cls._qwen38_norm_quant_patched = True
    logger.info(
        "[gdn_ascendc_27b] Patched QwenGatedDeltaNetAttention._output_projection "
        "(fused RMSNormGated+INT8Quant+Matmul, quant_nz_mode=%d).",
        quant_nz_mode,
    )


def _patch_310p_layernorm_module(ln_mod: types.ModuleType) -> None:
    _init_runtime_state()
    cls = getattr(ln_mod, "AscendRMSNormGated310", None)
    if cls is None or cls.__dict__.get("_qwen38_gdn_ascendc_patched", False):
        return
    has_op = hasattr(torch.ops.vllm, "qwen38_gdn_rmsnorm_gated_fp16_310p")
    if not (_GDN_ACTIVE and has_op):
        return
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
            and (x.shape[-1] % 16 == 0)
            and self.activation in ("sigmoid", "silu", "swish")
        ):
            act_mode = 0 if self.activation == "sigmoid" else 1
            return torch.ops.vllm.qwen38_gdn_rmsnorm_gated_fp16_310p(x, z, self.weight, float(self.eps), act_mode)
        return orig_forward_oot(self, x, z)

    cls.forward_oot = _forward_oot_ascendc
    cls._qwen38_gdn_ascendc_patched = True


def _patch_310p_prefill_chunk_gdr(chunk_mod: types.ModuleType) -> None:
    _init_runtime_state()
    if not _USE_PREFILL:
        return
    if chunk_mod.__dict__.get("_qwen38_gdn_prefill_patched", False):
        return
    orig_fn = getattr(chunk_mod, "chunk_gated_delta_rule_310", None)
    if orig_fn is None:
        return

    @functools.wraps(orig_fn)
    def _wrapped(*args, **kwargs):
        return chunk_gated_delta_rule_27b_fast(*args, _fallback_fn=orig_fn, **kwargs)

    chunk_mod.chunk_gated_delta_rule_310 = _wrapped
    chunk_mod._qwen38_gdn_prefill_patched = True

    # Also rebind already-imported reference inside gdn_310.py
    gdn_mod = sys.modules.get("vllm_ascend._310p.attention.gdn_310")
    if gdn_mod is not None and hasattr(gdn_mod, "chunk_gated_delta_rule_310"):
        gdn_mod.chunk_gated_delta_rule_310 = _wrapped
    logger.info("[gdn_ascendc_27b] Patched chunk_gated_delta_rule_310 with Ascend C++ WY + Cube FwdH/FwdO.")


class _GdnPostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped: Any, callbacks: list[Callable[[types.ModuleType], None]]) -> None:
        self._wrapped = wrapped
        self._callbacks = callbacks

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        self._wrapped.exec_module(module)
        for cb in list(self._callbacks):
            try:
                cb(module)
            except Exception as exc:
                logger.warning("[gdn_ascendc_27b] Post-import hook failed for %s: %s", module.__name__, exc)


class _GdnPostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._hooks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
        self._in_find: set[str] = set()

    def register(self, fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
        existing = sys.modules.get(fullname)
        if existing is not None:
            try:
                cb(existing)
            except Exception as exc:
                logger.warning("[gdn_ascendc_27b] Immediate hook failed for %s: %s", fullname, exc)
            return
        cbs = self._hooks.setdefault(fullname, [])
        if cb not in cbs:
            cbs.append(cb)

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self._hooks or fullname in self._in_find:
            return None
        self._in_find.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _GdnPostImportLoader(spec.loader, self._hooks[fullname])
                        return spec
            return None
        finally:
            self._in_find.discard(fullname)


def _on_module_imported(fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
    global _HOOK_FINDER
    if _HOOK_FINDER is None:
        _HOOK_FINDER = _GdnPostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


def install_gdn_ascendc_27b_patches(eager: bool = False) -> bool:
    """Plugin entrypoint expected by ``register_qwen38_27b_310p.py`` (idempotent).

    When ``eager=False`` (default, safe for ``sitecustomize.py`` / parent API
    processes before ``multiprocessing.spawn``), registers lightweight
    ``sys.meta_path`` post-import hooks without importing ``torch``,
    ``torch_npu``, or ``vllm``. When ``eager=True``, imports and patches all
    4 target modules immediately.
    """
    global _INSTALLED, _INSTALLED_HOOKS
    if not is_enabled():
        logger.info("[gdn_ascendc_27b] Disabled via QWEN38_GDN_ASCENDC=0.")
        return False

    if not eager:
        if _INSTALLED_HOOKS:
            return True
        if _find_lib_path() is None:
            logger.debug("[gdn_ascendc_27b] libgdn_27b_ascendc_310p.so not found yet; hooks will check lazily.")
        _on_module_imported("vllm_ascend._310p.ops.fla.chunk_gated_delta_rule", _patch_310p_prefill_chunk_gdr)
        _on_module_imported("vllm_ascend._310p.attention.gdn_310", _patch_310p_gdn_module)
        _on_module_imported("vllm_ascend._310p.ops.layernorm", _patch_310p_layernorm_module)
        _on_module_imported("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", _patch_qwen_gdn_output_projection)
        _INSTALLED_HOOKS = True
        logger.info(
            "[gdn_ascendc_27b] Registered lazy Ascend C++ GDN post-import hooks "
            "(conv_prep=%d, rgdr=%d, norm_quant=%d, prefill=%d, quant_nz=%s).",
            int(_env_flag("QWEN38_GDN_CONV_PREP_ASCENDC", "1")),
            int(_env_flag("QWEN38_GDN_RECURRENT_ASCENDC", "1")),
            int(_env_flag("QWEN38_GDN_NORM_QUANT_ASCENDC", "1")),
            int(_env_flag("QWEN38_GDN_PREFILL_ASCENDC", "1")),
            os.environ.get("QWEN38_QUANT_NZ", "auto"),
        )
        return True

    if _INSTALLED:
        return True
    if get_gdn_27b_lib() is None:
        logger.warning("[gdn_ascendc_27b] libgdn_27b_ascendc_310p.so unavailable; skipping install.")
        return False

    try:
        import vllm_ascend._310p.ops.fla.chunk_gated_delta_rule as chunk_mod
        _patch_310p_prefill_chunk_gdr(chunk_mod)
    except Exception as exc:
        logger.warning("[gdn_ascendc_27b] Could not patch chunk_gated_delta_rule: %s", exc)

    try:
        import vllm_ascend._310p.attention.gdn_310 as gdn_mod
        _patch_310p_gdn_module(gdn_mod)
    except Exception as exc:
        logger.warning("[gdn_ascendc_27b] Could not patch gdn_310: %s", exc)

    try:
        import vllm_ascend._310p.ops.layernorm as ln_mod
        _patch_310p_layernorm_module(ln_mod)
    except Exception as exc:
        logger.warning("[gdn_ascendc_27b] Could not patch layernorm: %s", exc)

    try:
        import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn_mod
        _patch_qwen_gdn_output_projection(qwen_gdn_mod)
    except Exception as exc:
        logger.warning("[gdn_ascendc_27b] Could not patch qwen_gdn_linear_attn: %s", exc)

    _INSTALLED = True
    _INSTALLED_HOOKS = True
    return True


def install(eager: bool = True) -> bool:
    """Backward-compatible alias for ``install_gdn_ascendc_27b_patches``."""
    return install_gdn_ascendc_27b_patches(eager=eager)


__all__ = [
    "is_enabled",
    "get_gdn_27b_lib",
    "gdn_conv1d_prep_decode_ascendc",
    "gdn_post_conv_prep_ascendc",
    "gdn_recurrent_decode_ascendc",
    "gdn_rmsnorm_gated_quant_int8_ascendc",
    "gdn_rmsnorm_gated_fp16_ascendc",
    "chunk_gated_delta_rule_27b_fast",
    "install_gdn_ascendc_27b_patches",
    "install",
]
