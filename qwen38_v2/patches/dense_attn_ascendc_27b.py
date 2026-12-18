# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Contributors to the Qwen3.8-27B 310P v2 optimization effort.
"""Native Ascend C++ (dav-m200 / Atlas 300I Pro 310P3) fused dense backbone and
full-attention kernels for Qwen3.8-27B on ``vllm-ascend:v0.34.0rc1-310p``.

Loads ``libdense_attn_27b_310p.so`` (built from
``qwen38_v2/csrc/dense_attn_27b_ascendc_310p.cpp``) and wires 4 UB-resident
single-launch kernels cleanly into vLLM / vLLM-Ascend with full
``direct_register_custom_op`` (``mutates_args=[]``) & ACLGraph safety:

1. **Fused Add + GemmaRMSNorm(1+w) + INT8 DynamicQuant** (128x/step + final norm):
   - Eliminates ``x + residual``, ``1.0 + weight``, ``npu_rms_norm``, and
     ``npu_dynamic_quant`` across all 64 ``input_layernorm`` and 64
     ``post_attention_layernorm`` calls (plus fixes CANN 310P ``npu_add_rms_norm``
     silent zero-output bug on ``[8, 5120]`` and missing ``AddRmsNormDynamicQuant``
     binary on ``dav-m200``!).
   - On the 48 ``linear_attention`` (GDN) layers, emits BOTH FP16 ``norm_fp16``
     (fed into unquantized FP16 ``in_proj_ba`` — NEVER quantized!) AND INT8
     ``QuantizedActivation`` (fed into W8A8_DYNAMIC ``in_proj_qkvz``).
   - On the 16 ``full_attention`` layers and all 64 MLP ``post_attention_layernorm``
     layers, skips writing the unused FP16 norm buffer completely.
2. **Fused SwiGLU (SiLU_and_Mul) + INT8 DynamicQuant** (64x/step):
   - Replaces ``npu_swiglu([T, 8704])`` + ``npu_dynamic_quant([T, 4352])`` with
     ONE UB-resident FP32-accumulated kernel feeding W8A8_DYNAMIC ``down_proj``.
3. **Fused Full-Attention QKV+Gate Split + Q/K GemmaRMSNorm + Partial MRoPE**
   (16x/step):
   - Replaces 9+ ops in ``Qwen3NextAttention._project_qkv_gate`` (QKV split,
     Q/gate chunk/reshape, Q/K GemmaRMSNorm with ``1+w``, partial 64/256 RoPE
     slice/contiguous/``npu_apply_rotary_pos_emb``/cat) with ONE single launch.
   - Supports 1D RoPE and 3D interleaved/contiguous MRoPE (fast-pathing
     text-only ``pos0==pos1==pos2`` to 1x cos/sin DMA).
4. **Fused Full-Attention Output Gate + INT8 DynamicQuant** (16x/step):
   - Replaces ``attn_output * torch.sigmoid(gate)`` + ``npu_dynamic_quant`` with
     ONE UB-resident kernel feeding W8A8_DYNAMIC ``o_proj``.

Also exposes a shared zero-copy ``QuantizedActivation`` contract
(``QWEN38_INT8_PERTOKEN_KEY`` / ``make_prequant_int8_activation``) consumed by
``AscendW8A8DynamicLinearMethod310.apply`` so peer tracks (such as Track 2 GDN
``gdn_rmsnorm_gated + quant -> out_proj``) can bypass ``npu_dynamic_quant`` with
zero code duplication.

Environment flags:
  - ``QWEN38_DENSE_ATTN_ASCENDC=1`` (master toggle, default ``1``)
  - ``QWEN38_DENSE_ATTN_LIB`` (explicit path to ``libdense_attn_27b_310p.so``)
  - ``QWEN38_FUSE_NORM_QUANT=1``
  - ``QWEN38_FUSE_SWIGLU_QUANT=1``
  - ``QWEN38_FUSE_QKV_MROPE=1``
  - ``QWEN38_V11_ROPE_LIB`` (optional absolute path to the v11 prefill Q/K DSO)
  - ``QWEN38_MROPE_BULK_STAGE=1`` (opt-in: bulk CPU MRoPE staging for text prompts)
  - ``QWEN38_FUSE_ATTN_OUT_GATE_QUANT=1``
  - ``QWEN38_V11_ATTN_GATE_LIB`` (optional absolute path to v11 prefill gate DSO)
  - ``QWEN38_QUANT_NZ=auto`` (default ``auto``: FRACTAL_NZ INT8 for decode ``T<=64``,
    ND INT8 for prefill ``T>64``; set ``0`` or ``1`` to force ND or NZ)
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import importlib.abc
import logging
import os
import sys
import types
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

logger = logging.getLogger(__name__)

_QWEN38_INT8_PERTOKEN_KEY: Any = None


def get_qwen38_int8_pertoken_key() -> Any:
    """Lazily construct the shared per-token symmetric INT8 ``QuantKey``."""
    global _QWEN38_INT8_PERTOKEN_KEY
    if _QWEN38_INT8_PERTOKEN_KEY is None:
        import torch
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            GroupShape,
            QuantKey,
            ScaleDesc,
        )

        _QWEN38_INT8_PERTOKEN_KEY = QuantKey(
            dtype=torch.int8,
            scale=ScaleDesc(dtype=torch.float32, static=False, group_shape=GroupShape.PER_TOKEN),
            symmetric=True,
        )
    return _QWEN38_INT8_PERTOKEN_KEY


def __getattr__(name: str) -> Any:
    if name == "QWEN38_INT8_PERTOKEN_KEY":
        return get_qwen38_int8_pertoken_key()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_MAX_NORM_DIM = 8192
_MAX_SWIGLU_INTER_DIM = 8192
_MAX_ATTN_GATE_DIM = 4096
_SCALE_STRIDE8_MAX_ROWS = 63  # Use 8-core row-parallel scale_stride=8 for T < 64, grouped scale_stride=1 for T >= 64
_AUTO_NZ_MAX_ROWS = 64  # FRACTAL_NZ saves -1.76ms/step at T=8 & -0.87ms/step at T=32 inside npu_quant_matmul; ND is faster at T=4096 prefill

# quant_nz_mode constants passed into opaque custom ops (avoiding SymInt branching in traced Python):
_QUANT_NZ_MODE_ND = 0
_QUANT_NZ_MODE_NZ = 1
_QUANT_NZ_MODE_AUTO = 2

_INSTALLED_HOOKS = False
_INSTALLED = False
_OPS_REGISTERED = False
_PRIMED = False
_HOOK_FINDER: "_DenseAttnPostImportFinder | None" = None

# Pre-resolved runtime state populated by _prime_runtime_state() inside post-import hooks
# (BEFORE torch.compile / aot_compile_fullgraph), so traced forward() never touches
# os.environ, os.path, ctypes, or importlib.
_TORCH: Any = None
_TORCH_NPU: Any = None
_QUANT_ACT_CLS: Any = None
_DENSE_ATTN_LIB: ctypes.CDLL | None = None
_V11_ROPE_LIB: ctypes.CDLL | None = None
_V11_GATE: Any = None
_DENSE_ATTN_ACTIVE: bool = False
_FUSE_NORM_QUANT: bool = True
_FUSE_SWIGLU_QUANT: bool = True
_FUSE_QKV_MROPE: bool = True
_FUSE_ATTN_OUT_GATE_QUANT: bool = True
_QUANT_NZ_MODE: int = _QUANT_NZ_MODE_AUTO
_COS_SIN_FP16_CACHE: dict[tuple[int, tuple[int, ...], Any, Any, Any], Any] = {}


def _get_torch():
    global _TORCH
    if _TORCH is None:
        import torch

        _TORCH = torch
    return _TORCH


def _get_torch_npu():
    global _TORCH_NPU
    if _TORCH_NPU is None:
        try:
            import torch_npu

            _TORCH_NPU = torch_npu
        except ImportError:
            return None
    return _TORCH_NPU


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "off", "no")


def _parse_quant_nz_mode() -> int:
    mode = os.environ.get("QWEN38_QUANT_NZ", "auto").strip().lower()
    if mode in ("0", "false", "off", "no", "nd"):
        return _QUANT_NZ_MODE_ND
    if mode in ("1", "true", "on", "yes", "nz"):
        return _QUANT_NZ_MODE_NZ
    return _QUANT_NZ_MODE_AUTO


def _resolve_quant_nz_from_mode(rows: int, quant_nz_mode: int) -> bool:
    if quant_nz_mode == _QUANT_NZ_MODE_ND:
        return False
    if quant_nz_mode == _QUANT_NZ_MODE_NZ:
        return True
    return rows <= _AUTO_NZ_MAX_ROWS


def is_dense_attn_ascendc_enabled() -> bool:
    return _env_flag("QWEN38_DENSE_ATTN_ASCENDC", "1")


def _candidate_so_paths() -> list[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    csrc_dir = os.environ.get("QWEN38_CSRC_DIR", "").strip()
    candidates = [
        os.environ.get("QWEN38_DENSE_ATTN_LIB", "").strip(),
        os.path.join(csrc_dir, "libdense_attn_27b_310p.so") if csrc_dir else "",
        os.path.normpath(os.path.join(here, "..", "csrc", "libdense_attn_27b_310p.so")),
        os.path.join(here, "libdense_attn_27b_310p.so"),
        "/home/models/qwen38_v2_work/csrc/libdense_attn_27b_310p.so",
        "/home/models/qwen38_v2_work/libdense_attn_27b_310p.so",
        "/home/models/qwen38_v2_dense/csrc/libdense_attn_27b_310p.so",
        "/home/models/qwen38_v2_dense/libdense_attn_27b_310p.so",
    ]
    seen: set[str] = set()
    out: list[str] = []
    for p in candidates:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


@cache
def get_dense_attn_lib() -> ctypes.CDLL | None:
    """Lazily load and bind ``libdense_attn_27b_310p.so`` (spawn-safe)."""
    if not is_dense_attn_ascendc_enabled():
        return None
    for path in _candidate_so_paths():
        if not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.launch_dense_add_rmsnorm_quant_fp16.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # residual
                ctypes.c_void_p,  # weight
                ctypes.c_void_p,  # res_out
                ctypes.c_void_p,  # norm_fp16_out
                ctypes.c_void_p,  # quant_out
                ctypes.c_void_p,  # scale_out
                ctypes.c_uint32,  # rows
                ctypes.c_uint32,  # dim
                ctypes.c_float,   # eps
                ctypes.c_uint32,  # has_residual
                ctypes.c_uint32,  # add_one
                ctypes.c_uint32,  # emit_fp16
                ctypes.c_uint32,  # emit_quant
                ctypes.c_uint32,  # quant_nz
                ctypes.c_uint32,  # scale_stride
            ]
            lib.launch_dense_add_rmsnorm_quant_fp16.restype = ctypes.c_int

            lib.launch_dense_swiglu_quant_fp16.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # gate_up
                ctypes.c_void_p,  # quant_out
                ctypes.c_void_p,  # scale_out
                ctypes.c_uint32,  # rows
                ctypes.c_uint32,  # inter_dim
                ctypes.c_uint32,  # quant_nz
                ctypes.c_uint32,  # scale_stride
            ]
            lib.launch_dense_swiglu_quant_fp16.restype = ctypes.c_int

            lib.launch_full_attn_qkv_rmsnorm_mrope_fp16.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # qkv
                ctypes.c_void_p,  # q_weight
                ctypes.c_void_p,  # k_weight
                ctypes.c_void_p,  # cos_sin_cache
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # q_out
                ctypes.c_void_p,  # k_out
                ctypes.c_void_p,  # v_out
                ctypes.c_void_p,  # gate_out
                ctypes.c_uint32,  # rows
                ctypes.c_uint32,  # num_q_heads
                ctypes.c_uint32,  # num_kv_heads
                ctypes.c_uint32,  # head_dim
                ctypes.c_uint32,  # rope_dim
                ctypes.c_uint32,  # max_pos
                ctypes.c_float,   # q_eps
                ctypes.c_float,   # k_eps
                ctypes.c_uint32,  # has_gate
                ctypes.c_uint32,  # is_mrope
                ctypes.c_uint32,  # mrope_interleaved
                ctypes.c_uint32,  # sec0
                ctypes.c_uint32,  # sec1
                ctypes.c_uint32,  # sec2
            ]
            lib.launch_full_attn_qkv_rmsnorm_mrope_fp16.restype = ctypes.c_int

            lib.launch_full_attn_out_gate_quant_fp16.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # attn_out
                ctypes.c_void_p,  # gate
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # scale_out
                ctypes.c_uint32,  # rows
                ctypes.c_uint32,  # dim
                ctypes.c_uint32,  # emit_quant
                ctypes.c_uint32,  # quant_nz
                ctypes.c_uint32,  # scale_stride
            ]
            lib.launch_full_attn_out_gate_quant_fp16.restype = ctypes.c_int

            logger.info("[qwen38_v2] Loaded Ascend C++ dense/full-attn library: %s", path)
            return lib
        except OSError as exc:
            logger.warning("[qwen38_v2] Failed loading %s: %s", path, exc)
    return None


def _load_v11_rope_lib(baseline):
    path = os.environ.get('QWEN38_V11_ROPE_LIB', '')
    if not path or baseline is None or not _FUSE_QKV_MROPE:
        return None
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_ROPE_LIB requires an absolute path')
    lib = ctypes.CDLL(path)
    if not hasattr(lib, 'launch_full_attn_qkv_rmsnorm_mrope_v5'):
        raise RuntimeError('QWEN38_V11_ROPE_LIB does not contain the v11 RoPE wrapper')
    op = lib.launch_full_attn_qkv_rmsnorm_mrope_fp16
    op.argtypes = baseline.launch_full_attn_qkv_rmsnorm_mrope_fp16.argtypes
    op.restype = ctypes.c_int
    logger.warning('[V11-ROPE] armed 4096/3584 rows lib=%s', path)
    return lib


def _load_v11_gate(baseline):
    path = os.environ.get('QWEN38_V11_ATTN_GATE_LIB', '')
    if not path or baseline is None or not _FUSE_ATTN_OUT_GATE_QUANT:
        return None
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_ATTN_GATE_LIB requires an absolute path')
    op = ctypes.CDLL(path).launch_full_attn_v11_gate
    op.argtypes = baseline.launch_full_attn_out_gate_quant_fp16.argtypes
    op.restype = ctypes.c_int
    logger.warning('[V11-GATE] armed large prefill rows lib=%s', path)
    return op


def _prime_runtime_state(*, refresh_flags: bool = False) -> None:
    """Eagerly preload torch/torch_npu/QuantizedActivation/.so/env flags and
    register custom ops BEFORE ``torch.compile`` / ``aot_compile_fullgraph``."""
    global _PRIMED, _TORCH, _TORCH_NPU, _QUANT_ACT_CLS, _DENSE_ATTN_LIB, _V11_ROPE_LIB, _V11_GATE
    global _DENSE_ATTN_ACTIVE, _FUSE_NORM_QUANT, _FUSE_SWIGLU_QUANT
    global _FUSE_QKV_MROPE, _FUSE_ATTN_OUT_GATE_QUANT, _QUANT_NZ_MODE

    if _PRIMED and not refresh_flags:
        return

    _FUSE_NORM_QUANT = _env_flag("QWEN38_FUSE_NORM_QUANT", "1")
    _FUSE_SWIGLU_QUANT = _env_flag("QWEN38_FUSE_SWIGLU_QUANT", "1")
    _FUSE_QKV_MROPE = _env_flag("QWEN38_FUSE_QKV_MROPE", "1")
    _FUSE_ATTN_OUT_GATE_QUANT = _env_flag("QWEN38_FUSE_ATTN_OUT_GATE_QUANT", "1")
    _QUANT_NZ_MODE = _parse_quant_nz_mode()

    if not _PRIMED:
        _TORCH = _get_torch()
        _TORCH_NPU = _get_torch_npu()
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

        _QUANT_ACT_CLS = QuantizedActivation
        get_qwen38_int8_pertoken_key()
        _DENSE_ATTN_LIB = get_dense_attn_lib()
        _V11_ROPE_LIB = _load_v11_rope_lib(_DENSE_ATTN_LIB)
        _V11_GATE = _load_v11_gate(_DENSE_ATTN_LIB)
        _DENSE_ATTN_ACTIVE = _TORCH_NPU is not None and _DENSE_ATTN_LIB is not None
        _register_custom_ops()
        _PRIMED = True


def is_dense_attn_ascendc_active() -> bool:
    if _PRIMED:
        return _DENSE_ATTN_ACTIVE
    return _get_torch_npu() is not None and get_dense_attn_lib() is not None


def _current_stream_ptr() -> int:
    return int(_TORCH.npu.current_stream().npu_stream)


def _alloc_quant_out(rows: int, dim: int, device: torch.device, quant_nz: bool) -> torch.Tensor:
    if quant_nz and _TORCH_NPU is not None:
        return _TORCH_NPU.empty_with_format(
            (rows, dim), dtype=_TORCH.int8, device=device, acl_format=29
        )
    return _TORCH.empty((rows, dim), dtype=_TORCH.int8, device=device)


def _scale_params(rows: int) -> tuple[int, tuple[int, ...]]:
    if rows <= _SCALE_STRIDE8_MAX_ROWS:
        return 8, (rows, 8)
    return 1, (((rows + 7) // 8) * 8,)


def _extract_scale_view(scale_pad: torch.Tensor, rows: int) -> torch.Tensor:
    if scale_pad.ndim == 2:
        return scale_pad[:, 0]
    return scale_pad[:rows]


def make_prequant_int8_activation(
    q_int8: torch.Tensor,
    pertoken_scale: torch.Tensor,
    orig_dtype: torch.dtype,
    orig_shape: torch.Size | tuple[int, ...],
) -> QuantizedActivation:
    """Wrap pre-quantized INT8 data + FP32 per-token scale for W8A8_DYNAMIC linear."""
    if not _PRIMED:
        _prime_runtime_state()
    return _QUANT_ACT_CLS(
        data=q_int8,
        scale=pertoken_scale,
        orig_dtype=orig_dtype,
        orig_shape=_TORCH.Size(orig_shape),
        quant_key=_QWEN38_INT8_PERTOKEN_KEY,
    )


def _get_cached_fp16_cos_sin(cos_sin_cache: torch.Tensor, target_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Opaque-op helper: convert & cache cos_sin_cache without mutating nn.Module."""
    if cos_sin_cache.dtype == target_dtype and cos_sin_cache.device == device and cos_sin_cache.is_contiguous():
        return cos_sin_cache
    key = (cos_sin_cache.data_ptr(), tuple(cos_sin_cache.shape), cos_sin_cache.dtype, target_dtype, device)
    cached = _COS_SIN_FP16_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_COS_SIN_FP16_CACHE) >= 32:
        _COS_SIN_FP16_CACHE.clear()
    cs_c = cos_sin_cache.to(device=device, dtype=target_dtype).contiguous()
    _COS_SIN_FP16_CACHE[key] = cs_c
    return cs_c


# ---------------------------------------------------------------------------
# Custom-op registration (ACLGraph & torch.compile(fullgraph=True, dynamic=True) safe)
# ---------------------------------------------------------------------------


def _register_custom_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    import torch
    from vllm.utils.torch_utils import direct_register_custom_op

    # Make `torch` visible in module globals for PEP 563 schema inference inside
    # direct_register_custom_op without importing torch at module import time.
    globals()["torch"] = torch

    def _fake_rows(t: torch.Tensor):
        return t.shape[0] if t.ndim == 2 else (t.numel() // t.shape[-1])

    # 1A: Add + RMSNorm + Quant (no FP16 norm output)
    def _op_add_rmsnorm_quant(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        x_c = x.contiguous()
        r_c = residual.contiguous()
        w_c = weight.contiguous()
        rows = x_c.numel() // x_c.shape[-1]
        dim = x_c.shape[-1]
        use_nz = _resolve_quant_nz_from_mode(rows, quant_nz_mode)
        ss, sc_shape = _scale_params(rows)
        res_out = torch.empty_like(x_c)
        q_out = _alloc_quant_out(rows, dim, x_c.device, use_nz)
        sc_pad = torch.empty(sc_shape, dtype=torch.float32, device=x_c.device)
        if rows > 0:
            lib.launch_dense_add_rmsnorm_quant_fp16(
                _current_stream_ptr(),
                x_c.data_ptr(),
                r_c.data_ptr(),
                w_c.data_ptr(),
                res_out.data_ptr(),
                0,
                q_out.data_ptr(),
                sc_pad.data_ptr(),
                rows,
                dim,
                float(eps),
                1,
                1 if add_one else 0,
                0,
                1,
                1 if use_nz else 0,
                ss,
            )
        return res_out, q_out, _extract_scale_view(sc_pad, rows)

    def _fake_add_rmsnorm_quant(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = _fake_rows(x)
        dim = x.shape[-1]
        return (
            torch.empty_like(x),
            torch.empty((rows, dim), dtype=torch.int8, device=x.device),
            torch.empty((rows,), dtype=torch.float32, device=x.device),
        )

    direct_register_custom_op(
        op_name="qwen38_add_rmsnorm_quant_fp16",
        op_func=_op_add_rmsnorm_quant,
        mutates_args=[],
        fake_impl=_fake_add_rmsnorm_quant,
    )

    # 1B: Add + RMSNorm + FP16 + Quant (for GDN layers feeding FP16 in_proj_ba + W8A8 in_proj_qkvz)
    def _op_add_rmsnorm_fp16_quant(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        x_c = x.contiguous()
        r_c = residual.contiguous()
        w_c = weight.contiguous()
        rows = x_c.numel() // x_c.shape[-1]
        dim = x_c.shape[-1]
        use_nz = _resolve_quant_nz_from_mode(rows, quant_nz_mode)
        ss, sc_shape = _scale_params(rows)
        res_out = torch.empty_like(x_c)
        norm_fp16 = torch.empty_like(x_c)
        q_out = _alloc_quant_out(rows, dim, x_c.device, use_nz)
        sc_pad = torch.empty(sc_shape, dtype=torch.float32, device=x_c.device)
        if rows > 0:
            lib.launch_dense_add_rmsnorm_quant_fp16(
                _current_stream_ptr(),
                x_c.data_ptr(),
                r_c.data_ptr(),
                w_c.data_ptr(),
                res_out.data_ptr(),
                norm_fp16.data_ptr(),
                q_out.data_ptr(),
                sc_pad.data_ptr(),
                rows,
                dim,
                float(eps),
                1,
                1 if add_one else 0,
                1,
                1,
                1 if use_nz else 0,
                ss,
            )
        return res_out, norm_fp16, q_out, _extract_scale_view(sc_pad, rows)

    def _fake_add_rmsnorm_fp16_quant(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = _fake_rows(x)
        dim = x.shape[-1]
        return (
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty((rows, dim), dtype=torch.int8, device=x.device),
            torch.empty((rows,), dtype=torch.float32, device=x.device),
        )

    direct_register_custom_op(
        op_name="qwen38_add_rmsnorm_fp16_quant_fp16",
        op_func=_op_add_rmsnorm_fp16_quant,
        mutates_args=[],
        fake_impl=_fake_add_rmsnorm_fp16_quant,
    )

    # 1C: Standalone RMSNorm + Quant (layer 0 when residual is None)
    def _op_rmsnorm_quant(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        x_c = x.contiguous()
        w_c = weight.contiguous()
        rows = x_c.numel() // x_c.shape[-1]
        dim = x_c.shape[-1]
        use_nz = _resolve_quant_nz_from_mode(rows, quant_nz_mode)
        ss, sc_shape = _scale_params(rows)
        q_out = _alloc_quant_out(rows, dim, x_c.device, use_nz)
        sc_pad = torch.empty(sc_shape, dtype=torch.float32, device=x_c.device)
        if rows > 0:
            lib.launch_dense_add_rmsnorm_quant_fp16(
                _current_stream_ptr(),
                x_c.data_ptr(),
                0,
                w_c.data_ptr(),
                0,
                0,
                q_out.data_ptr(),
                sc_pad.data_ptr(),
                rows,
                dim,
                float(eps),
                0,
                1 if add_one else 0,
                0,
                1,
                1 if use_nz else 0,
                ss,
            )
        return q_out, _extract_scale_view(sc_pad, rows)

    def _fake_rmsnorm_quant(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = _fake_rows(x)
        dim = x.shape[-1]
        return (
            torch.empty((rows, dim), dtype=torch.int8, device=x.device),
            torch.empty((rows,), dtype=torch.float32, device=x.device),
        )

    direct_register_custom_op(
        op_name="qwen38_rmsnorm_quant_fp16",
        op_func=_op_rmsnorm_quant,
        mutates_args=[],
        fake_impl=_fake_rmsnorm_quant,
    )

    # 1D: Standalone RMSNorm + FP16 + Quant (layer 0 GDN when residual is None)
    def _op_rmsnorm_fp16_quant(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        x_c = x.contiguous()
        w_c = weight.contiguous()
        rows = x_c.numel() // x_c.shape[-1]
        dim = x_c.shape[-1]
        use_nz = _resolve_quant_nz_from_mode(rows, quant_nz_mode)
        ss, sc_shape = _scale_params(rows)
        norm_fp16 = torch.empty_like(x_c)
        q_out = _alloc_quant_out(rows, dim, x_c.device, use_nz)
        sc_pad = torch.empty(sc_shape, dtype=torch.float32, device=x_c.device)
        if rows > 0:
            lib.launch_dense_add_rmsnorm_quant_fp16(
                _current_stream_ptr(),
                x_c.data_ptr(),
                0,
                w_c.data_ptr(),
                0,
                norm_fp16.data_ptr(),
                q_out.data_ptr(),
                sc_pad.data_ptr(),
                rows,
                dim,
                float(eps),
                0,
                1 if add_one else 0,
                1,
                1,
                1 if use_nz else 0,
                ss,
            )
        return norm_fp16, q_out, _extract_scale_view(sc_pad, rows)

    def _fake_rmsnorm_fp16_quant(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = _fake_rows(x)
        dim = x.shape[-1]
        return (
            torch.empty_like(x),
            torch.empty((rows, dim), dtype=torch.int8, device=x.device),
            torch.empty((rows,), dtype=torch.float32, device=x.device),
        )

    direct_register_custom_op(
        op_name="qwen38_rmsnorm_fp16_quant_fp16",
        op_func=_op_rmsnorm_fp16_quant,
        mutates_args=[],
        fake_impl=_fake_rmsnorm_fp16_quant,
    )

    # 1E: Add + RMSNorm FP16 only (for model.norm & generic GemmaRMSNorm310)
    def _op_add_rmsnorm_fp16(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        x_c = x.contiguous()
        r_c = residual.contiguous()
        w_c = weight.contiguous()
        rows = x_c.numel() // x_c.shape[-1]
        dim = x_c.shape[-1]
        norm_out = torch.empty_like(x_c)
        res_out = torch.empty_like(x_c)
        if rows > 0:
            lib.launch_dense_add_rmsnorm_quant_fp16(
                _current_stream_ptr(),
                x_c.data_ptr(),
                r_c.data_ptr(),
                w_c.data_ptr(),
                res_out.data_ptr(),
                norm_out.data_ptr(),
                0,
                0,
                rows,
                dim,
                float(eps),
                1,
                1 if add_one else 0,
                1,
                0,
                0,
                8,
            )
        return norm_out, res_out

    def _fake_add_rmsnorm_fp16(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x), torch.empty_like(x)

    direct_register_custom_op(
        op_name="qwen38_add_rmsnorm_fp16",
        op_func=_op_add_rmsnorm_fp16,
        mutates_args=[],
        fake_impl=_fake_add_rmsnorm_fp16,
    )

    # 1F: Standalone RMSNorm FP16 only
    def _op_rmsnorm_fp16(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
    ) -> torch.Tensor:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        x_c = x.contiguous()
        w_c = weight.contiguous()
        rows = x_c.numel() // x_c.shape[-1]
        dim = x_c.shape[-1]
        norm_out = torch.empty_like(x_c)
        if rows > 0:
            lib.launch_dense_add_rmsnorm_quant_fp16(
                _current_stream_ptr(),
                x_c.data_ptr(),
                0,
                w_c.data_ptr(),
                0,
                norm_out.data_ptr(),
                0,
                0,
                rows,
                dim,
                float(eps),
                0,
                1 if add_one else 0,
                1,
                0,
                0,
                8,
            )
        return norm_out

    def _fake_rmsnorm_fp16(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_one: bool,
    ) -> torch.Tensor:
        return torch.empty_like(x)

    direct_register_custom_op(
        op_name="qwen38_rmsnorm_fp16",
        op_func=_op_rmsnorm_fp16,
        mutates_args=[],
        fake_impl=_fake_rmsnorm_fp16,
    )

    # 2: SwiGLU + INT8 DynamicQuant
    def _op_swiglu_quant(
        gate_up: torch.Tensor,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        gu_c = gate_up.contiguous()
        rows = gu_c.numel() // gu_c.shape[-1]
        inter_dim = gu_c.shape[-1] // 2
        use_nz = _resolve_quant_nz_from_mode(rows, quant_nz_mode)
        ss, sc_shape = _scale_params(rows)
        q_out = _alloc_quant_out(rows, inter_dim, gu_c.device, use_nz)
        sc_pad = torch.empty(sc_shape, dtype=torch.float32, device=gu_c.device)
        if rows > 0:
            lib.launch_dense_swiglu_quant_fp16(
                _current_stream_ptr(),
                gu_c.data_ptr(),
                q_out.data_ptr(),
                sc_pad.data_ptr(),
                rows,
                inter_dim,
                1 if use_nz else 0,
                ss,
            )
        return q_out, _extract_scale_view(sc_pad, rows)

    def _fake_swiglu_quant(
        gate_up: torch.Tensor,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = _fake_rows(gate_up)
        inter_dim = gate_up.shape[-1] // 2
        return (
            torch.empty((rows, inter_dim), dtype=torch.int8, device=gate_up.device),
            torch.empty((rows,), dtype=torch.float32, device=gate_up.device),
        )

    direct_register_custom_op(
        op_name="qwen38_swiglu_quant_fp16",
        op_func=_op_swiglu_quant,
        mutates_args=[],
        fake_impl=_fake_swiglu_quant,
    )

    # 3: Full-Attention QKV+Gate Split + Q/K GemmaRMSNorm + Partial MRoPE
    def _op_full_attn_qkv_rmsnorm_mrope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_dim: int,
        q_eps: float,
        k_eps: float,
        has_gate: bool,
        mrope_interleaved: bool,
        sec0: int,
        sec1: int,
        sec2: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        qkv_c = qkv.contiguous()
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()
        cs_c = _get_cached_fp16_cos_sin(cos_sin_cache, qkv_c.dtype, qkv_c.device)
        pos_c = positions.contiguous()
        if pos_c.dtype != torch.int64:
            pos_c = pos_c.to(torch.int64)
        rows = qkv_c.shape[0]
        is_mrope = 1 if pos_c.ndim == 2 else 0
        q_out = torch.empty((rows, num_q_heads * head_dim), dtype=qkv_c.dtype, device=qkv_c.device)
        k_out = torch.empty((rows, num_kv_heads * head_dim), dtype=qkv_c.dtype, device=qkv_c.device)
        v_out = torch.empty((rows, num_kv_heads * head_dim), dtype=qkv_c.dtype, device=qkv_c.device)
        g_out = (
            torch.empty((rows, num_q_heads * head_dim), dtype=qkv_c.dtype, device=qkv_c.device)
            if has_gate
            else torch.empty((0,), dtype=qkv_c.dtype, device=qkv_c.device)
        )
        if rows > 0:
            if (_V11_ROPE_LIB is not None and 32 <= rows <= 4096 and (rows % 32) == 0
                    and not torch.npu.is_current_stream_capturing()):
                lib = _V11_ROPE_LIB
            # Fresh stream access flushes TASK_QUEUE_ENABLE=1 just before ctypes.
            lib.launch_full_attn_qkv_rmsnorm_mrope_fp16(
                _current_stream_ptr(),
                qkv_c.data_ptr(),
                qw_c.data_ptr(),
                kw_c.data_ptr(),
                cs_c.data_ptr(),
                pos_c.data_ptr(),
                q_out.data_ptr(),
                k_out.data_ptr(),
                v_out.data_ptr(),
                g_out.data_ptr() if has_gate else 0,
                rows,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rope_dim,
                cs_c.shape[0],
                float(q_eps),
                float(k_eps),
                1 if has_gate else 0,
                is_mrope,
                1 if mrope_interleaved else 0,
                sec0,
                sec1,
                sec2,
            )
        return q_out, k_out, v_out, g_out

    def _fake_full_attn_qkv_rmsnorm_mrope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_dim: int,
        q_eps: float,
        k_eps: float,
        has_gate: bool,
        mrope_interleaved: bool,
        sec0: int,
        sec1: int,
        sec2: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = qkv.shape[0]
        return (
            torch.empty((rows, num_q_heads * head_dim), dtype=qkv.dtype, device=qkv.device),
            torch.empty((rows, num_kv_heads * head_dim), dtype=qkv.dtype, device=qkv.device),
            torch.empty((rows, num_kv_heads * head_dim), dtype=qkv.dtype, device=qkv.device),
            torch.empty((rows, num_q_heads * head_dim), dtype=qkv.dtype, device=qkv.device)
            if has_gate
            else torch.empty((0,), dtype=qkv.dtype, device=qkv.device),
        )

    direct_register_custom_op(
        op_name="qwen38_full_attn_qkv_rmsnorm_mrope_fp16",
        op_func=_op_full_attn_qkv_rmsnorm_mrope,
        mutates_args=[],
        fake_impl=_fake_full_attn_qkv_rmsnorm_mrope,
    )

    # 4: Full-Attention Output Gate + INT8 DynamicQuant
    def _op_full_attn_out_gate_quant(
        attn_out: torch.Tensor,
        gate: torch.Tensor,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lib = _DENSE_ATTN_LIB or get_dense_attn_lib()
        assert lib is not None
        a_c = attn_out.contiguous()
        g_c = gate.contiguous()
        rows = a_c.numel() // a_c.shape[-1]
        dim = a_c.shape[-1]
        use_nz = _resolve_quant_nz_from_mode(rows, quant_nz_mode)
        ss, sc_shape = _scale_params(rows)
        q_out = _alloc_quant_out(rows, dim, a_c.device, use_nz)
        sc_pad = torch.empty(sc_shape, dtype=torch.float32, device=a_c.device)
        if rows > 0:
            op = lib.launch_full_attn_out_gate_quant_fp16
            if (_V11_GATE is not None and dim == 1536 and 64 <= rows <= 4096 and (rows % 64) == 0
                    and ss == 1 and not torch.npu.is_current_stream_capturing()):
                op = _V11_GATE
            rc = op(
                _current_stream_ptr(),
                a_c.data_ptr(),
                g_c.data_ptr(),
                q_out.data_ptr(),
                sc_pad.data_ptr(),
                rows,
                dim,
                1,
                1 if use_nz else 0,
                ss,
            )
            if rc:
                raise RuntimeError(f'full attention gate launch failed: {rc}')
        return q_out, _extract_scale_view(sc_pad, rows)

    def _fake_full_attn_out_gate_quant(
        attn_out: torch.Tensor,
        gate: torch.Tensor,
        quant_nz_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = _fake_rows(attn_out)
        dim = attn_out.shape[-1]
        return (
            torch.empty((rows, dim), dtype=torch.int8, device=attn_out.device),
            torch.empty((rows,), dtype=torch.float32, device=attn_out.device),
        )

    direct_register_custom_op(
        op_name="qwen38_full_attn_out_gate_quant_fp16",
        op_func=_op_full_attn_out_gate_quant,
        mutates_args=[],
        fake_impl=_fake_full_attn_out_gate_quant,
    )

    _OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# High-level Python helpers (usable standalone in unit tests and model patches)
# ---------------------------------------------------------------------------


def _can_use_norm_kernel(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None = None) -> bool:
    if (
        not _DENSE_ATTN_ACTIVE
        or x.device.type != "npu"
        or x.dtype != _TORCH.float16
        or weight.dtype != _TORCH.float16
    ):
        return False
    dim = x.shape[-1]
    if dim == 0 or (dim % 32) != 0 or dim > _MAX_NORM_DIM:
        return False
    if residual is not None and (residual.dtype != _TORCH.float16 or residual.shape != x.shape):
        return False
    return True


def dense_add_rmsnorm_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    *,
    add_one: bool = True,
    emit_fp16: bool = False,
    quant_nz: bool | None = None,
) -> tuple[torch.Tensor | None, QuantizedActivation, torch.Tensor]:
    """Run fused Add + (Gemma)RMSNorm + INT8 DynamicQuant.

    Returns ``(norm_fp16_or_none, quantized_activation, updated_residual)``.
    Zero SymInt branching: ``quant_nz_mode`` (0=ND, 1=NZ, 2=auto) is resolved
    inside the opaque custom op.
    """
    if not _PRIMED:
        _prime_runtime_state()
    q_nz_mode = _QUANT_NZ_MODE if quant_nz is None else (_QUANT_NZ_MODE_NZ if quant_nz else _QUANT_NZ_MODE_ND)
    if residual is None:
        if emit_fp16:
            norm_fp16, q_out, scale_1d = _TORCH.ops.vllm.qwen38_rmsnorm_fp16_quant_fp16(
                x, weight, float(eps), bool(add_one), q_nz_mode
            )
        else:
            norm_fp16 = None
            q_out, scale_1d = _TORCH.ops.vllm.qwen38_rmsnorm_quant_fp16(
                x, weight, float(eps), bool(add_one), q_nz_mode
            )
        res_out = x
    else:
        if emit_fp16:
            res_out, norm_fp16, q_out, scale_1d = _TORCH.ops.vllm.qwen38_add_rmsnorm_fp16_quant_fp16(
                x, residual, weight, float(eps), bool(add_one), q_nz_mode
            )
        else:
            norm_fp16 = None
            res_out, q_out, scale_1d = _TORCH.ops.vllm.qwen38_add_rmsnorm_quant_fp16(
                x, residual, weight, float(eps), bool(add_one), q_nz_mode
            )
    q_act = make_prequant_int8_activation(q_out, scale_1d, x.dtype, x.shape)
    return norm_fp16, q_act, res_out


def dense_swiglu_quant(
    gate_up: torch.Tensor,
    *,
    quant_nz: bool | None = None,
) -> QuantizedActivation:
    """Run fused SwiGLU (silu(gate) * up) + INT8 DynamicQuant."""
    if not _PRIMED:
        _prime_runtime_state()
    q_nz_mode = _QUANT_NZ_MODE if quant_nz is None else (_QUANT_NZ_MODE_NZ if quant_nz else _QUANT_NZ_MODE_ND)
    inter_dim = gate_up.shape[-1] // 2
    q_out, scale_1d = _TORCH.ops.vllm.qwen38_swiglu_quant_fp16(gate_up, q_nz_mode)
    out_shape = gate_up.shape[:-1] + (inter_dim,)
    return make_prequant_int8_activation(q_out, scale_1d, gate_up.dtype, out_shape)


def full_attn_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_dim: int,
    q_eps: float,
    k_eps: float,
    has_gate: bool = True,
    mrope_interleaved: bool = True,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused QKV+Gate split + Q/K GemmaRMSNorm + Partial 1D/3D MRoPE."""
    if not _PRIMED:
        _prime_runtime_state()
    q_out, k_out, v_out, g_out = _TORCH.ops.vllm.qwen38_full_attn_qkv_rmsnorm_mrope_fp16(
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(rope_dim),
        float(q_eps),
        float(k_eps),
        bool(has_gate),
        bool(mrope_interleaved),
        int(mrope_section[0]),
        int(mrope_section[1]),
        int(mrope_section[2]),
    )
    return q_out, k_out, v_out, (g_out if has_gate else None)


def full_attn_out_gate_quant(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    quant_nz: bool | None = None,
) -> QuantizedActivation:
    """Run fused Attn Output Gate (attn_out * sigmoid(gate)) + INT8 DynamicQuant."""
    if not _PRIMED:
        _prime_runtime_state()
    q_nz_mode = _QUANT_NZ_MODE if quant_nz is None else (_QUANT_NZ_MODE_NZ if quant_nz else _QUANT_NZ_MODE_ND)
    q_out, scale_1d = _TORCH.ops.vllm.qwen38_full_attn_out_gate_quant_fp16(attn_out, gate, q_nz_mode)
    return make_prequant_int8_activation(q_out, scale_1d, attn_out.dtype, attn_out.shape)


# ---------------------------------------------------------------------------
# Re-entrancy-safe post-import hook manager (zero premature torch/NPU init!)
# ---------------------------------------------------------------------------


class _DenseAttnPostImportLoader(importlib.abc.Loader):
    def __init__(
        self,
        orig_loader: Any,
        fullname: str,
        finder: "_DenseAttnPostImportFinder",
    ) -> None:
        self._orig_loader = orig_loader
        self._fullname = fullname
        self._finder = finder

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        self._orig_loader.exec_module(module)
        for cb in self._finder.consume(self._fullname):
            cb(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_loader, name)


class _DenseAttnPostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
        self._in_progress: set[str] = set()

    def register(self, fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
        self._callbacks.setdefault(fullname, []).append(cb)

    def consume(self, fullname: str) -> list[Callable[[types.ModuleType], None]]:
        return self._callbacks.pop(fullname, [])

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in self._callbacks or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _DenseAttnPostImportLoader(spec.loader, fullname, self)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def _on_module_imported(fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
    global _HOOK_FINDER
    mod = sys.modules.get(fullname)
    if mod is not None:
        cb(mod)
        return
    if _HOOK_FINDER is None:
        _HOOK_FINDER = _DenseAttnPostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


# ---------------------------------------------------------------------------
# vLLM / vLLM-Ascend v0.34.0rc1-310p Model & Linear Patchers
# ---------------------------------------------------------------------------


def _is_w8a8_dynamic_310_linear(linear_mod: Any) -> bool:
    qm = getattr(linear_mod, "quant_method", None)
    if qm is None:
        return False
    # AscendLinearMethod wraps quant_scheme = AscendW8A8DynamicLinearMethod310
    scheme = getattr(qm, "quant_method", None) or getattr(qm, "quant_scheme", None) or qm
    return type(scheme).__name__ == "AscendW8A8DynamicLinearMethod310"


def _patch_w8a8_dynamic_linear(mod: types.ModuleType | None = None) -> None:
    """Allow AscendW8A8DynamicLinearMethod310.apply to consume pre-quantized INT8."""
    if mod is None:
        from vllm_ascend._310p.quantization.methods import w8a8_dynamic as mod

    cls = getattr(mod, "AscendW8A8DynamicLinearMethod310", None)
    if cls is None or getattr(cls, "_qwen38_prequant_patched", False):
        return

    _prime_runtime_state()
    torch = _TORCH
    torch_npu = _TORCH_NPU
    QuantizedActivation = _QUANT_ACT_CLS
    key = _QWEN38_INT8_PERTOKEN_KEY
    orig_apply = cls.apply
    use_v5_mm = os.getenv('QWEN38_V5_MM') == '1'
    if use_v5_mm:
        if __package__:
            from . import v5_mm
        else:
            import v5_mm
        v5_mm.install(_on_module_imported)

    @functools.wraps(orig_apply)
    def _patched_apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        if isinstance(x, QuantizedActivation) and x.quant_key == key:
            del tp_rank
            quantized_x = x.data
            pertoken_scale = x.scale
            out_dtype = x.orig_dtype
            # Only guard zero-row in eager concrete-int mode; avoid SymInt s0==0 guard in fullgraph compile.
            q_rows = quantized_x.shape[0]
            if isinstance(q_rows, int) and q_rows == 0:
                return torch.empty(
                    (*x.orig_shape[:-1], layer.weight_scale.shape[0]),
                    dtype=out_dtype,
                    device=quantized_x.device,
                )
            need_unsqz = False
            if pertoken_scale.dim() == 2:
                need_unsqz = True
                quantized_x = quantized_x.squeeze(dim=1)
                pertoken_scale = pertoken_scale.squeeze(dim=1)
            if (use_v5_mm and bias is None and out_dtype == torch.float16
                    and quantized_x.ndim == 2 and layer.weight.ndim == 2
                    and layer.weight.shape[1] != 3584):
                # Runtime shapes/layout checked inside opaque op, never on SymInt rows.
                output = torch.ops.vllm.qwen38_v5_mm(
                    quantized_x, layer.weight.data, layer.weight_scale, pertoken_scale,
                )
            else:
                output = torch_npu.npu_quant_matmul(
                    quantized_x,
                    layer.weight.data,
                    layer.weight_scale,
                    pertoken_scale=pertoken_scale,
                    bias=bias,
                    output_dtype=out_dtype,
                )
            if need_unsqz:
                output = output.unsqueeze(dim=1)
            if len(x.orig_shape) > 2:
                output = output.view(*x.orig_shape[:-1], output.shape[-1])
            return output
        return orig_apply(self, layer, x, bias=bias, tp_rank=tp_rank)

    cls.apply = _patched_apply
    cls._qwen38_prequant_patched = True


def _patch_gemma_rmsnorm_310(mod: types.ModuleType | None = None) -> None:
    """Use fused Ascend C++ Add+GemmaRMSNorm for standalone/final GemmaRMSNorm calls."""
    if mod is None:
        from vllm_ascend._310p.ops import layernorm as mod

    cls = getattr(mod, "AscendGemmaRMSNorm310", None)
    if cls is None or getattr(cls, "_qwen38_ascendc_patched", False):
        return

    _prime_runtime_state()
    torch = _TORCH
    torch_npu = _TORCH_NPU
    orig_forward_oot = cls.forward_oot

    @functools.wraps(orig_forward_oot)
    def _patched_forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if _FUSE_NORM_QUANT and _can_use_norm_kernel(x, self.weight, residual):
            if residual is not None:
                return torch.ops.vllm.qwen38_add_rmsnorm_fp16(
                    x, residual, self.weight, float(self.variance_epsilon), True
                )
            return torch.ops.vllm.qwen38_rmsnorm_fp16(
                x, self.weight, float(self.variance_epsilon), True
            )
        # Fallback: compute (1.0 + weight) without mutating module state under torch.compile
        w1 = getattr(self, "_qwen38_weight_plus_one", None)
        if w1 is None or w1.device != self.weight.device or w1.dtype != self.weight.dtype:
            w1 = (self.weight.data.to(torch.float32) + 1.0).to(self.weight.dtype).contiguous()
            if not torch.compiler.is_compiling():
                self._qwen38_weight_plus_one = w1
        if residual is not None:
            orig_dtype = residual.dtype
            x = x + residual.to(x.dtype)
            residual = x.to(orig_dtype)
            x, _ = torch_npu.npu_rms_norm(x, w1, self.variance_epsilon)
            return x, residual
        x, _ = torch_npu.npu_rms_norm(x, w1, self.variance_epsilon)
        return x

    cls.forward_oot = _patched_forward_oot
    cls._qwen38_ascendc_patched = True


def _patch_qwen_gdn_forward_qkvz_arg(mod: types.ModuleType | None = None) -> None:
    """Allow QwenGatedDeltaNetAttention.forward to accept optional pre-quantized qkvz_input."""
    if mod is None:
        try:
            from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as mod
        except ImportError:
            return

    cls = getattr(mod, "QwenGatedDeltaNetAttention", None)
    if cls is None or getattr(cls, "_qwen38_qkvz_arg_patched", False):
        return

    _prime_runtime_state()
    orig_init = cls.__init__
    orig_forward = cls.forward

    @functools.wraps(orig_init)
    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        fm = getattr(self, "_forward_method", None)
        self._qwen38_use_forward_cuda = fm is not None and getattr(fm, "__name__", "") == "forward_cuda"

    @functools.wraps(orig_forward)
    def _patched_forward(
        self,
        hidden_states: torch.Tensor,
        qkvz_input: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        if qkvz_input is not None and getattr(self, "_qwen38_use_forward_cuda", True):
            return self.forward_cuda(hidden_states, qkvz_input=qkvz_input)
        return orig_forward(self, hidden_states)

    cls.__init__ = _patched_init
    cls.forward = _patched_forward
    cls._qwen38_qkvz_arg_patched = True


def _patch_qwen3_next_decoder_layer(mod: types.ModuleType | None = None) -> None:
    """Fuse input_layernorm & post_attention_layernorm with downstream INT8 dynamic quant."""
    if mod is None:
        from vllm.model_executor.models import qwen3_next as mod
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

    cls = getattr(mod, "Qwen3NextDecoderLayer", None)
    if cls is None or getattr(cls, "_qwen38_ascendc_patched", False):
        return

    _prime_runtime_state()
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def _patched_forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ):
        if (
            not _FUSE_NORM_QUANT
            or getattr(self, "use_attn_reduce_scatter_for_moe", False)
            or getattr(self, "layer_scale", False)
            or not _can_use_norm_kernel(hidden_states, self.input_layernorm.weight, residual)
        ):
            return orig_forward(self, hidden_states, residual, positions, **kwargs)

        # 1. Input LayerNorm + Attention (Linear GDN or Full Attention)
        in_eps = float(self.input_layernorm.variance_epsilon)
        if self.layer_type == "full_attention":
            if _is_w8a8_dynamic_310_linear(self.self_attn.qkv_proj):
                _, q_act, residual = dense_add_rmsnorm_quant(
                    hidden_states,
                    residual,
                    self.input_layernorm.weight,
                    in_eps,
                    add_one=True,
                    emit_fp16=False,
                )
                hidden_states = self.self_attn(hidden_states=q_act, positions=positions)
            else:
                if residual is None:
                    residual = hidden_states
                    hidden_states = self.input_layernorm(hidden_states)
                else:
                    hidden_states, residual = self.input_layernorm(hidden_states, residual)
                hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions)
        elif self.layer_type == "linear_attention":
            # CRITICAL: in_proj_ba MUST stay FP16 (never quantized); only in_proj_qkvz uses q_act!
            in_proj_qkvz = getattr(self.linear_attn, "in_proj_qkvz", None)
            can_prequant_qkvz = (
                in_proj_qkvz is not None
                and _is_w8a8_dynamic_310_linear(in_proj_qkvz)
                and getattr(self.linear_attn, "_qwen38_use_forward_cuda", True)
                and hasattr(self.linear_attn, "forward_cuda")
            )
            if can_prequant_qkvz:
                norm_fp16, q_act, residual = dense_add_rmsnorm_quant(
                    hidden_states,
                    residual,
                    self.input_layernorm.weight,
                    in_eps,
                    add_one=True,
                    emit_fp16=True,
                )
                assert norm_fp16 is not None
                hidden_states = self.linear_attn(hidden_states=norm_fp16, qkvz_input=q_act)
            else:
                if residual is None:
                    residual = hidden_states
                    hidden_states = self.input_layernorm(hidden_states)
                else:
                    hidden_states, residual = self.input_layernorm(hidden_states, residual)
                hidden_states = self.linear_attn(hidden_states=hidden_states)
        else:
            raise ValueError(f"Invalid layer_type: {self.layer_type}")

        # 2. Post-Attention LayerNorm + Dense MLP
        post_eps = float(self.post_attention_layernorm.variance_epsilon)
        if (
            isinstance(self.mlp, Qwen2MoeMLP)
            and _is_w8a8_dynamic_310_linear(self.mlp.gate_up_proj)
            and _can_use_norm_kernel(hidden_states, self.post_attention_layernorm.weight, residual)
        ):
            _, q_mlp, residual = dense_add_rmsnorm_quant(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                post_eps,
                add_one=True,
                emit_fp16=False,
            )
            hidden_states = self.mlp(q_mlp)
        else:
            hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
            hidden_states = self.mlp(hidden_states)

        return hidden_states, residual

    cls.forward = _patched_forward
    cls._qwen38_ascendc_patched = True


def _patch_qwen2_moe_mlp(mod: types.ModuleType | None = None) -> None:
    """Fuse SwiGLU (silu(gate) * up) + INT8 DynamicQuant feeding down_proj."""
    if mod is None:
        from vllm.model_executor.models import qwen2_moe as mod

    cls = getattr(mod, "Qwen2MoeMLP", None)
    if cls is None or getattr(cls, "_qwen38_ascendc_patched", False):
        return

    _prime_runtime_state()
    torch = _TORCH
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def _patched_forward(self, x: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        if (
            not _FUSE_SWIGLU_QUANT
            or not _DENSE_ATTN_ACTIVE
            or not _is_w8a8_dynamic_310_linear(self.down_proj)
        ):
            return orig_forward(self, x)
        gate_up, _ = self.gate_up_proj(x)
        inter_dim = gate_up.shape[-1] // 2
        if (
            gate_up.device.type == "npu"
            and gate_up.dtype == torch.float16
            and (gate_up.shape[-1] % 64) == 0
            and inter_dim <= _MAX_SWIGLU_INTER_DIM
        ):
            q_act = dense_swiglu_quant(gate_up)
            out, _ = self.down_proj(q_act)
            if self.expert_gate is not None:
                # Never reached for dense Qwen3.8-27B MLP (expert_gate is None).
                src_fp16 = x if isinstance(x, torch.Tensor) else None
                if src_fp16 is not None:
                    out = torch.nn.functional.sigmoid(self.expert_gate(src_fp16)) * out
            return out
        # Fallback
        out = self.act_fn(gate_up)
        out, _ = self.down_proj(out)
        return out

    cls.forward = _patched_forward
    cls._qwen38_ascendc_patched = True


def _patch_qwen3_next_attention(mod: types.ModuleType | None = None) -> None:
    """Fuse Full-Attention _project_qkv_gate (QKV split + QK-Norm + Partial MRoPE)
    and post-attention Output Gate + INT8 DynamicQuant feeding o_proj."""
    if mod is None:
        from vllm.model_executor.models import qwen3_next as mod

    cls = getattr(mod, "Qwen3NextAttention", None)
    if cls is None or getattr(cls, "_qwen38_ascendc_patched", False):
        return

    _prime_runtime_state()
    torch = _TORCH
    orig_project = cls._project_qkv_gate
    orig_forward = cls.forward

    @functools.wraps(orig_project)
    def _patched_project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        rope = self.rotary_emb
        rope_dim = int(getattr(rope, "rotary_dim", self.head_dim))
        if (
            _FUSE_QKV_MROPE
            and _DENSE_ATTN_ACTIVE
            and qkv.device.type == "npu"
            and qkv.dtype == torch.float16
            and qkv.ndim == 2
            and self.q_norm.weight.dtype == torch.float16
            and self.k_norm.weight.dtype == torch.float16
            and getattr(rope, "is_neox_style", True)
            and (self.head_dim % 32) == 0
            and (rope_dim % 32) == 0
            and rope_dim <= self.head_dim
            and hasattr(rope, "cos_sin_cache")
        ):
            mrope_sec = getattr(rope, "mrope_section", None)
            if mrope_sec is not None and len(mrope_sec) == 3:
                sec = (int(mrope_sec[0]), int(mrope_sec[1]), int(mrope_sec[2]))
            else:
                sec = (rope_dim // 2, 0, 0)
            mrope_interleaved = bool(getattr(rope, "mrope_interleaved", True))
            return full_attn_qkv_rmsnorm_mrope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                rope.cos_sin_cache,
                positions,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rope_dim=rope_dim,
                q_eps=float(self.q_norm.variance_epsilon),
                k_eps=float(self.k_norm.variance_epsilon),
                has_gate=bool(self.attn_output_gate),
                mrope_interleaved=mrope_interleaved,
                mrope_section=sec,
            )
        return orig_project(self, qkv, positions)

    @functools.wraps(orig_forward)
    def _patched_forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        attn_output = self.attn(q, k, v)
        if gate is not None:
            if (
                _FUSE_ATTN_OUT_GATE_QUANT
                and _DENSE_ATTN_ACTIVE
                and _is_w8a8_dynamic_310_linear(self.o_proj)
                and attn_output.device.type == "npu"
                and attn_output.dtype == torch.float16
                and gate.dtype == torch.float16
                and (attn_output.shape[-1] % 32) == 0
                and attn_output.shape[-1] <= _MAX_ATTN_GATE_DIM
            ):
                attn_output = full_attn_out_gate_quant(attn_output, gate)
            else:
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    cls._project_qkv_gate = _patched_project_qkv_gate
    cls.forward = _patched_forward
    cls._qwen38_ascendc_patched = True


def _patch_mrope_bulk_stage(mod: types.ModuleType) -> None:
    """Avoid three tensor -> Python list -> list -> NumPy copies on request admission."""
    cls = getattr(mod, "Ascend310PRopeState", None)
    orig = getattr(cls, "init_prefill_positions", None)
    if orig is None or getattr(cls, "_qwen38_bulk_stage", False):
        return

    import numpy as np
    import torch

    @functools.wraps(orig)
    def _bulk_stage(self, req_idx, model, prefill_token_ids, mm_features):
        if mm_features or not prefill_token_ids or getattr(self, "num_dims", None) != 3:
            return orig(self, req_idx, model, prefill_token_ids, mm_features)

        staged = getattr(self, "prefill_positions", None)
        dest = getattr(staged, "np", None)
        dirty = getattr(staged, "_dirty_indices", None)
        length = len(prefill_token_ids)
        start = self.num_dims * int(req_idx)
        end = start + self.num_dims
        # Only target the CPU-owned, UVA-backed staging buffer in v0.34.0rc1-310p.
        if (
            not getattr(staged, "uva_instead_of_gpu", False)
            or not isinstance(dirty, set)
            or not isinstance(dest, np.ndarray)
            or dest.ndim != 2
            or dest.dtype != np.int32
            or not dest.flags.writeable
            or start < 0
            or end > dest.shape[0]
            or length > dest.shape[1]
        ):
            return orig(self, req_idx, model, prefill_token_ids, mm_features)

        positions, delta = model.get_mrope_input_positions(prefill_token_ids, mm_features)
        self.prefill_delta.np[req_idx] = delta
        if (
            isinstance(positions, torch.Tensor)
            and positions.device.type == "cpu"
            and positions.layout == torch.strided
            and not positions.is_neg()
            and positions.shape == (self.num_dims, length)
            and positions.dtype in (torch.int32, torch.int64)
        ):
            src = positions.numpy()
            # Do not silently truncate values that list-based int32 assignment rejects.
            if src.dtype == np.int32 or (src.min() >= -(2**31) and src.max() < 2**31):
                dest[start:end, :length] = src
                dirty.update(range(start, end))
                return
        # Keep the upstream fallback without calling the model twice.
        for dim in range(self.num_dims):
            staged.stage_write(start + dim, 0, positions[dim].tolist())

    cls.init_prefill_positions = _bulk_stage
    cls._qwen38_bulk_stage = True


def _patch_qwen3_next_module(mod: types.ModuleType) -> None:
    _patch_qwen3_next_decoder_layer(mod)
    _patch_qwen3_next_attention(mod)


def _apply_shm_hccl_27b_env_if_enabled() -> None:
    if not _env_flag("QWEN38_SHM_HCCL_27B_AUTO_ENV", "1"):
        return
    try:
        candidates = [
            f"{__package__}.shm_hccl_27b_config" if __package__ else "",
            "qwen38_v2.patches.shm_hccl_27b_config",
            "shm_hccl_27b_config",
        ]
        for mod_name in candidates:
            if not mod_name:
                continue
            try:
                cfg_mod = importlib.import_module(mod_name)
                cfg_mod.apply_shm_hccl_27b_env(override=False)
                return
            except ModuleNotFoundError:
                continue
    except Exception as exc:
        logger.debug("[qwen38_v2] Skipping auto shm_hccl_27b_config env setup: %s", exc)


def install_dense_attn_ascendc_27b_patches(eager: bool = False) -> bool:
    """Install Qwen3.8-27B Ascend C++ dense backbone & full-attention patches.

    When ``eager=False`` (default, safe for ``sitecustomize.py`` / parent API
    processes), registers lightweight ``sys.meta_path`` post-import hooks without
    importing ``torch``, ``torch_npu``, or ``vllm``. When ``eager=True``, imports
    and patches all target modules immediately.
    """
    global _INSTALLED_HOOKS, _INSTALLED
    if not is_dense_attn_ascendc_enabled():
        logger.info("[qwen38_v2] QWEN38_DENSE_ATTN_ASCENDC=0; skipping dense/attn Ascend C++ patches.")
        return False

    _apply_shm_hccl_27b_env_if_enabled()
    if not _INSTALLED_HOOKS and os.environ.get("QWEN38_MROPE_BULK_STAGE") == "1":
        _on_module_imported("vllm_ascend._310p.worker.v2.rope", _patch_mrope_bulk_stage)

    if not eager:
        if _INSTALLED_HOOKS:
            return True
        _on_module_imported("vllm_ascend._310p.quantization.methods.w8a8_dynamic", _patch_w8a8_dynamic_linear)
        _on_module_imported("vllm_ascend._310p.ops.layernorm", _patch_gemma_rmsnorm_310)
        _on_module_imported("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", _patch_qwen_gdn_forward_qkvz_arg)
        _on_module_imported("vllm.model_executor.models.qwen3_next", _patch_qwen3_next_module)
        _on_module_imported("vllm.model_executor.models.qwen2_moe", _patch_qwen2_moe_mlp)
        _INSTALLED_HOOKS = True
        logger.info(
            "[qwen38_v2] Registered lazy Ascend C++ dense/full-attn post-import hooks "
            "(norm_quant=%d, swiglu_quant=%d, qkv_mrope=%d, out_gate_quant=%d, quant_nz=%s).",
            int(_env_flag("QWEN38_FUSE_NORM_QUANT", "1")),
            int(_env_flag("QWEN38_FUSE_SWIGLU_QUANT", "1")),
            int(_env_flag("QWEN38_FUSE_QKV_MROPE", "1")),
            int(_env_flag("QWEN38_FUSE_ATTN_OUT_GATE_QUANT", "1")),
            os.environ.get("QWEN38_QUANT_NZ", "auto"),
        )
        return True

    if _INSTALLED:
        return True
    _prime_runtime_state(refresh_flags=True)
    if not _DENSE_ATTN_ACTIVE:
        logger.warning(
            "[qwen38_v2] libdense_attn_27b_310p.so not found; installing GemmaRMSNorm w+1 cache only."
        )
        _patch_gemma_rmsnorm_310()
        return False

    _patch_w8a8_dynamic_linear()
    _patch_gemma_rmsnorm_310()
    _patch_qwen_gdn_forward_qkvz_arg()
    _patch_qwen3_next_decoder_layer()
    _patch_qwen2_moe_mlp()
    _patch_qwen3_next_attention()
    _INSTALLED = True
    _INSTALLED_HOOKS = True
    logger.info(
        "[qwen38_v2] Installed Ascend C++ dense/full-attn patches "
        "(norm_quant=%d, swiglu_quant=%d, qkv_mrope=%d, out_gate_quant=%d, quant_nz=%s).",
        int(_FUSE_NORM_QUANT),
        int(_FUSE_SWIGLU_QUANT),
        int(_FUSE_QKV_MROPE),
        int(_FUSE_ATTN_OUT_GATE_QUANT),
        os.environ.get("QWEN38_QUANT_NZ", "auto"),
    )
    return True


def install_dense_attn_ascendc_27b(eager: bool = True) -> bool:
    """Backward-compatible alias for ``install_dense_attn_ascendc_27b_patches``."""
    return install_dense_attn_ascendc_27b_patches(eager=eager)


__all__ = [
    "QWEN38_INT8_PERTOKEN_KEY",
    "get_qwen38_int8_pertoken_key",
    "get_dense_attn_lib",
    "is_dense_attn_ascendc_enabled",
    "is_dense_attn_ascendc_active",
    "make_prequant_int8_activation",
    "dense_add_rmsnorm_quant",
    "dense_swiglu_quant",
    "full_attn_qkv_rmsnorm_mrope",
    "full_attn_out_gate_quant",
    "install_dense_attn_ascendc_27b_patches",
    "install_dense_attn_ascendc_27b",
]
