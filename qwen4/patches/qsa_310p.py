# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 Triton-free & GBSA-free replacement for Qwen4Exp QSA.

Hardware invariants for Ascend 310P3 (Atlas 300I Pro):
- Compute & KV cache dtype is ``torch.float16`` (with ``torch.float32``
  accumulation for RMSNorm, RoPE, indexer scoring, and attention softmax).
- No Triton / Triton-Ascend (``HAS_TRITON=False``).
- No ``cann_ops_transformer.lightning_indexer`` or
  ``npu_generic_block_sparse_attention`` / ``_C_ascend.qsa_union_inputs``.
- Never pass negative or out-of-range indices to NPU Gather/Index kernels
  (clamped to valid bounds with explicit masks so GatherV2 never faults).
- Decode path is static-shape and zero-host-sync so ``FULL_DECODE_ONLY``
  ACLGraph capture and replay work cleanly.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import types
from typing import Any

import torch

GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = GBSA_COMPRESS_RATIO - 1
GBSA_PAGE_SIZE = 128

_FUSED_INDEX_HEAD_DIM = 128
_FUSED_ROPE_DIM = 64
_WEIGHT_FRACTION_BITS = 11

# Memory-bounded chunk sizes for long prefill / long context on 310P3 (21.5 GB HBM).
# Up to 8,192 compressed blocks (= 256 pages at comp_page_size=32 = 32,768 tokens)
# in ONE pass (eliminates 150 topk + 140 cat + 70 gather streaming merges/step!).
_INDEXER_SINGLE_PASS_MAX_BLOCKS = 8192
_INDEXER_PAGE_CHUNK = 128  # used only when total_blocks > 8192 (64K-128K context)
_INDEXER_PREFILL_Q_CHUNK = 256
_INDEXER_DECODE_R_CHUNK = 32
_ATTN_SPARSE_Q_CHUNK = 32
_ATTN_DENSE_Q_CHUNK = 256
_SOFTMAX_MASK_VALUE = -1e9

_ARANGE_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}
_QSA_GAMMA_P1_CACHE: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}

# ---------------------------------------------------------------------------
# 0. Native Ascend C++ (dav-m200) Fused QSA Kernel Library Loader & Workspaces
# ---------------------------------------------------------------------------

_QSA_ASCENDC_LIB: Any = None
_QSA_ASCENDC_TRIED: bool = False
_QSA_ASCENDC_IDX_WS: dict[int, torch.Tensor] = {}
_QSA_ASCENDC_ATTN_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _qsa_ascendc_enabled() -> bool:
    val = os.environ.get("QWEN4_QSA_ASCENDC", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _qsa_idx_grouped_k_enabled() -> bool:
    val = os.environ.get("QWEN4_QSA_IDX_GROUPED_K", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _qsa_merge_proj_enabled() -> bool:
    val = os.environ.get("QWEN4_QSA_MERGE_PROJ", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _load_qsa_ascendc_lib() -> Any:
    """Lazily load ``libqsa_ascendc_310p.so`` (spawn-safe, env-toggleable)."""
    global _QSA_ASCENDC_LIB, _QSA_ASCENDC_TRIED
    if _is_torch_compiling():
        return _QSA_ASCENDC_LIB
    if not _qsa_ascendc_enabled():
        return None
    if _QSA_ASCENDC_TRIED:
        return _QSA_ASCENDC_LIB
    _QSA_ASCENDC_TRIED = True

    candidates: list[str] = []
    env_path = os.environ.get("QWEN4_QSA_ASCENDC_LIB", "").strip()
    if env_path:
        candidates.append(env_path)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(os.path.dirname(here), "csrc", "libqsa_ascendc_310p.so"))
    candidates.append("/home/models/qwen4_work/csrc/libqsa_ascendc_310p.so")

    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            c_vp = ctypes.c_void_p
            c_u32 = ctypes.c_uint32
            c_u64 = ctypes.c_uint64
            c_f32 = ctypes.c_float
            c_i32 = ctypes.c_int

            lib.launch_qsa_rmsnorm_rope_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_f32, c_u32, c_u32, c_u32,
            ]
            lib.launch_qsa_rmsnorm_rope_fp16.restype = c_i32

            if hasattr(lib, "launch_qsa_rmsnorm_rope_strided_fp16"):
                lib.launch_qsa_rmsnorm_rope_strided_fp16.argtypes = [
                    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                    c_u32, c_u32, c_u32, c_u32, c_u32, c_f32, c_u32, c_u32, c_u32, c_u32,
                ]
                lib.launch_qsa_rmsnorm_rope_strided_fp16.restype = c_i32

            lib.launch_qsa_split_qkv_rmsnorm_rope_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_f32, c_f32, c_u32, c_u32, c_u32,
            ]
            lib.launch_qsa_split_qkv_rmsnorm_rope_fp16.restype = c_i32

            if hasattr(lib, "launch_qsa_split_qkv_rmsnorm_rope_strided_fp16"):
                lib.launch_qsa_split_qkv_rmsnorm_rope_strided_fp16.argtypes = [
                    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                    c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_f32, c_f32, c_u32, c_u32, c_u32, c_u32,
                ]
                lib.launch_qsa_split_qkv_rmsnorm_rope_strided_fp16.restype = c_i32

            lib.launch_qsa_compress_groups_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u64, c_u64, c_u32,
                c_u32, c_u64, c_u64, c_u32, c_u32, c_u32, c_u64, c_u64,
                c_u32, c_u32, c_f32, c_u32, c_u32,
            ]
            lib.launch_qsa_compress_groups_fp16.restype = c_i32

            lib.launch_qsa_store_cache_rows_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_u32, c_u32, c_u64, c_u64,
            ]
            lib.launch_qsa_store_cache_rows_fp16.restype = c_i32

            lib.launch_qsa_store_kv_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u64, c_u64, c_u64, c_u64,
            ]
            lib.launch_qsa_store_kv_fp16.restype = c_i32

            lib.launch_qsa_store_int64_rows.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_u32, c_u32, c_u64, c_u64,
            ]
            lib.launch_qsa_store_int64_rows.restype = c_i32

            lib.launch_qsa_indexer_select_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u64, c_u64, c_u32, c_u32, c_u32, c_u32,
            ]
            lib.launch_qsa_indexer_select_fp16.restype = c_i32

            if hasattr(lib, "launch_qsa_indexer_select_v2_fp16"):
                lib.launch_qsa_indexer_select_v2_fp16.argtypes = [
                    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                    c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u64, c_u64, c_u32, c_u32, c_u32, c_u32, c_u32,
                ]
                lib.launch_qsa_indexer_select_v2_fp16.restype = c_i32

            lib.launch_qsa_sparse_gqa_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
                c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_f32,
            ]
            lib.launch_qsa_sparse_gqa_fp16.restype = c_i32

            if hasattr(lib, "launch_qsa_build_metadata_310p"):
                lib.launch_qsa_build_metadata_310p.argtypes = [
                    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                    c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
                ]
                lib.launch_qsa_build_metadata_310p.restype = c_i32

            _QSA_ASCENDC_LIB = lib
            break
        except Exception:
            continue
    return _QSA_ASCENDC_LIB


def _current_npu_stream_ptr() -> int:
    return int(torch.npu.current_stream().npu_stream)


def _is_32b_aligned(t: torch.Tensor) -> bool:
    return (int(t.data_ptr()) & 31) == 0


def _get_qsa_indexer_ws(device: torch.device) -> torch.Tensor:
    dev_idx = 0 if device.index is None else int(device.index)
    ws = _QSA_ASCENDC_IDX_WS.get(dev_idx)
    if ws is None:
        with torch.inference_mode(False):
            ws = torch.empty((4, 8, 512, 8), dtype=torch.float32, device=device)
        if not _is_npu_graph_capturing():
            _QSA_ASCENDC_IDX_WS[dev_idx] = ws
    return ws


def _get_qsa_attn_ws(device: torch.device, rows: int, num_q_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    pair = _QSA_ASCENDC_ATTN_WS.get(dev_idx)
    need_r = max(8, int(rows))
    need_h = max(16, int(num_q_heads))
    if pair is None or pair[0].shape[0] < need_r or pair[0].shape[1] < need_h:
        with torch.inference_mode(False):
            ws_o = torch.empty((need_r, need_h, 8, 256), dtype=torch.float32, device=device)
            ws_ml = torch.empty((need_r, need_h, 8, 8), dtype=torch.float32, device=device)
        pair = (ws_o, ws_ml)
        if not _is_npu_graph_capturing():
            _QSA_ASCENDC_ATTN_WS[dev_idx] = pair
    return pair


def _qsa_split_qkv_norm_rope_impl(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_dim: int,
    q_eps: float,
    k_eps: float,
    mrope_section: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV+Gate split + GemmaRMSNorm + 1D/3D Interleaved MRoPE."""
    rows = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    lib = _load_qsa_ascendc_lib()
    has_mrope = positions.ndim == 2
    if (
        lib is not None
        and not _is_torch_compiling()
        and qkv.device.type == "npu"
        and qkv.dtype == torch.float16
        and q_weight.dtype == torch.float16
        and k_weight.dtype == torch.float16
        and cos_sin.dtype == torch.float16
        and head_dim % 16 == 0
        and head_dim <= 512
        and rope_dim % 32 == 0
        and rope_dim <= head_dim
        and (not has_mrope or len(mrope_section) == 3)
    ):
        # Zero-copy strided qkv support (e.g. merged qkv+index_qk [T, 3200] slice!)
        min_qkv_w = (2 * num_q_heads + 2 * num_kv_heads) * head_dim
        use_strided_qkv = (
            hasattr(lib, "launch_qsa_split_qkv_rmsnorm_rope_strided_fp16")
            and qkv.ndim == 2
            and qkv.stride(1) == 1
            and _is_32b_aligned(qkv)
            and (rows == 1 or (qkv.stride(0) >= min_qkv_w and (qkv.stride(0) % 16) == 0))
        )
        if use_strided_qkv:
            qkv_c = qkv
            qkv_row_stride = int(qkv.stride(0)) if rows > 1 else min_qkv_w
        else:
            qkv_c = qkv.contiguous()
            qkv_row_stride = 0
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()
        cs_c = cos_sin.contiguous()
        pos_c = positions.to(torch.int64).contiguous()
        q_out = torch.empty((rows, num_q_heads, head_dim), dtype=torch.float16, device=qkv.device)
        k_out = torch.empty((rows, num_kv_heads, head_dim), dtype=torch.float16, device=qkv.device)
        v_out = torch.empty((rows, kv_size), dtype=torch.float16, device=qkv.device)
        gate_out = torch.empty((rows, q_size), dtype=torch.float16, device=qkv.device)
        sec1 = int(mrope_section[1]) * 3 if has_mrope else 0
        sec2 = int(mrope_section[2]) * 3 if has_mrope else 0
        if use_strided_qkv:
            lib.launch_qsa_split_qkv_rmsnorm_rope_strided_fp16(
                _current_npu_stream_ptr(),
                qkv_c.data_ptr(),
                qw_c.data_ptr(),
                kw_c.data_ptr(),
                cs_c.data_ptr(),
                pos_c.data_ptr(),
                q_out.data_ptr(),
                k_out.data_ptr(),
                v_out.data_ptr(),
                gate_out.data_ptr(),
                rows,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rope_dim,
                cs_c.shape[0],
                float(q_eps),
                float(k_eps),
                1 if has_mrope else 0,
                sec1,
                sec2,
                qkv_row_stride,
            )
        else:
            lib.launch_qsa_split_qkv_rmsnorm_rope_fp16(
                _current_npu_stream_ptr(),
                qkv_c.data_ptr(),
                qw_c.data_ptr(),
                kw_c.data_ptr(),
                cs_c.data_ptr(),
                pos_c.data_ptr(),
                q_out.data_ptr(),
                k_out.data_ptr(),
                v_out.data_ptr(),
                gate_out.data_ptr(),
                rows,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rope_dim,
                cs_c.shape[0],
                float(q_eps),
                float(k_eps),
                1 if has_mrope else 0,
                sec1,
                sec2,
            )
        return q_out.view(rows, q_size), k_out.view(rows, kv_size), v_out, gate_out

    # Pure-PyTorch fallback
    q_gate, k, v = qkv.split([q_size * 2, kv_size, kv_size], dim=-1)
    q_gate = q_gate.view(rows, num_q_heads, 2 * head_dim)
    q_raw, gate = torch.chunk(q_gate, 2, dim=-1)
    q = qsa_rmsnorm_mrope_310p(
        q_raw.reshape(rows, num_q_heads, head_dim), q_weight, cos_sin, q_eps, mrope_section, rope_dim, positions
    ).reshape(rows, q_size)
    k = qsa_rmsnorm_mrope_310p(
        k.reshape(rows, num_kv_heads, head_dim), k_weight, cos_sin, k_eps, mrope_section, rope_dim, positions
    ).reshape(rows, kv_size)
    return q, k, v, gate.reshape(rows, q_size)


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None:
        is_comp = getattr(compiler, "is_compiling", None)
        if is_comp is not None:
            return bool(is_comp())
    return False


def _get_arange(device: torch.device, n: int, dtype: torch.dtype = torch.int64) -> torch.Tensor:
    """Return a cached immutable ``torch.arange(n)`` tensor (ACLGraph-safe & Dynamo-safe)."""
    if _is_torch_compiling():
        return torch.arange(n, dtype=dtype, device=device)
    key = (str(device), int(n), dtype)
    t = _ARANGE_CACHE.get(key)
    if t is None:
        t = torch.arange(int(n), dtype=dtype, device=device)
        if not _is_npu_graph_capturing():
            _ARANGE_CACHE[key] = t
    return t


def _gemma_gamma_plus_1_weight(w: torch.Tensor) -> torch.Tensor:
    """Cache ``(w + 1.0)`` in weight dtype, invalidated on weight change (runtime only)."""
    sig = (id(w), int(getattr(w, "_version", -1)), w.dtype, w.device)
    cached = _QSA_GAMMA_P1_CACHE.get(sig)
    if cached is not None:
        return cached
    gp1 = (w.detach().float() + 1.0).to(w.dtype).contiguous()
    if not _is_npu_graph_capturing():
        if len(_QSA_GAMMA_P1_CACHE) >= 256:
            _QSA_GAMMA_P1_CACHE.clear()
        _QSA_GAMMA_P1_CACHE[sig] = gp1
    return gp1


def _gemma_gamma_plus_1(norm: torch.nn.Module) -> torch.Tensor:
    """Cache ``(norm.weight + 1.0)`` in weight dtype, invalidated on weight change."""
    return _gemma_gamma_plus_1_weight(norm.weight)


def _is_npu_graph_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    fn = getattr(npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _try_flat_token_2d_view(cache: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Zero-copy 2-D ``[flat_tokens, H*W]`` view for 1-D ``index_select`` / ``index_copy_``.

    Avoids Ascend 310P3 AICPU fallback on 2-tensor ``cache[b, t]`` / ``cache[b, t] = rows``.
    Works for contiguous caches, dim-0-strided interleaved K/V caches, and MRoPE packed
    ``raw_key_cache`` / ``rope_cache`` slabs where ``stride(0) == page_size * stride(1)``.
    """
    if _is_torch_compiling() or cache.ndim != 4:
        return None
    num_pages, page_size, num_heads, width = cache.shape
    if num_pages == 0 or page_size == 0 or num_heads == 0 or width == 0:
        return None
    if cache.stride(3) != 1:
        return None
    if num_heads > 1 and cache.stride(2) != width:
        return None
    row_elems = num_heads * width
    s1 = cache.stride(1)
    if page_size > 1 and s1 < row_elems:
        return None
    if page_size == 1:
        s1 = max(s1, row_elems)
    if num_pages == 1:
        flat_2d = torch.as_strided(cache, (page_size, row_elems), (s1, 1), cache.storage_offset())
        return flat_2d, page_size
    s0 = cache.stride(0)
    if s0 < page_size * s1 or s0 % s1 != 0:
        return None
    stride_tokens = s0 // s1
    flat_rows = (num_pages - 1) * stride_tokens + page_size
    flat_2d = torch.as_strided(cache, (flat_rows, row_elems), (s1, 1), cache.storage_offset())
    return flat_2d, stride_tokens


def _try_flat_group_2d_view(cache: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int] | None:
    """Zero-copy 2-D ``[flat_groups, group_size*H*W]`` view for 1-D 4-token group gather."""
    if _is_torch_compiling() or cache.ndim != 4:
        return None
    num_pages, page_size, num_heads, width = cache.shape
    if num_pages == 0 or page_size == 0 or page_size % group_size != 0 or num_heads == 0 or width == 0:
        return None
    if cache.stride(3) != 1 or (num_heads > 1 and cache.stride(2) != width):
        return None
    row_elems = num_heads * width
    if page_size > 1 and cache.stride(1) != row_elems:
        return None
    group_elems = group_size * row_elems
    groups_per_page = page_size // group_size
    if num_pages == 1:
        flat_2d = torch.as_strided(
            cache, (groups_per_page, group_elems), (group_elems, 1), cache.storage_offset()
        )
        return flat_2d, groups_per_page
    s0 = cache.stride(0)
    if s0 < groups_per_page * group_elems or s0 % group_elems != 0:
        return None
    stride_groups = s0 // group_elems
    flat_rows = (num_pages - 1) * stride_groups + groups_per_page
    flat_2d = torch.as_strided(cache, (flat_rows, group_elems), (group_elems, 1), cache.storage_offset())
    return flat_2d, stride_groups


def _try_page_2d_view(cache: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy 2-D ``[num_pages, page_size*H*W]`` view for 1-D page gather."""
    if _is_torch_compiling() or cache.ndim != 4:
        return None
    num_pages, page_size, num_heads, width = cache.shape
    if num_pages == 0 or page_size == 0 or num_heads == 0 or width == 0:
        return None
    if cache.stride(3) != 1 or (num_heads > 1 and cache.stride(2) != width):
        return None
    row_elems = num_heads * width
    if page_size > 1 and cache.stride(1) != row_elems:
        return None
    page_elems = page_size * row_elems
    if num_pages == 1:
        return torch.as_strided(cache, (1, page_elems), (page_elems, 1), cache.storage_offset())
    s0 = cache.stride(0)
    if s0 < page_elems:
        return None
    return torch.as_strided(cache, (num_pages, page_elems), (s0, 1), cache.storage_offset())


# ---------------------------------------------------------------------------
# 1. RMSNorm + MRoPE (FP32-safe, zero Triton)
# ---------------------------------------------------------------------------


def _qsa_gemma_rmsnorm_impl(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if tensor.device.type == "npu" and tensor.dtype == torch.float16:
        try:
            import torch_npu

            gp1 = _gemma_gamma_plus_1_weight(weight)
            flat = tensor.reshape(-1, tensor.shape[-1])
            out = torch_npu.npu_rms_norm(flat, gp1, epsilon=float(eps))[0]
            return out.reshape_as(tensor)
        except Exception:
            pass
    x = tensor.float()
    variance = (x * x).mean(dim=-1, keepdim=True)
    out = x * torch.rsqrt(variance + float(eps)) * (weight.float() + 1.0)
    return out.to(tensor.dtype)


def apply_qsa_rmsnorm_310p(
    norm: torch.nn.Module,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """FP32-safe GemmaRMSNorm for QSA indexer/main Q/K on Ascend 310P3.

    Uses fused hardware ``torch_npu.npu_rms_norm`` on NPU (which accumulates
    variance in FP32 internally in a single kernel) with cached ``weight + 1``.
    """
    eps = float(getattr(norm, "variance_epsilon", 1e-6))
    if _is_torch_compiling():
        op = getattr(getattr(torch.ops, "vllm", None), "qsa_310p_gemma_rmsnorm", None)
        if op is not None:
            return op(tensor, norm.weight, eps)
    return _qsa_gemma_rmsnorm_impl(tensor, norm.weight, eps)


def apply_qsa_rope_310p(
    rotary_emb: torch.nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D RoPE or interleaved/contiguous MRoPE in FP32 and cast back.

    Clamps out-of-range / negative padding positions to ``[0, cache_rows - 1]``
    so 310P3 GatherV2 never faults on padded rows.
    """
    if tensor.shape[0] == 0:
        return tensor
    rotary_dim = int(rotary_emb.rotary_dim)
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    sections = list(getattr(rotary_emb, "mrope_section", None) or ())

    safe_positions = positions.clamp(0, cache.shape[0] - 1).long().contiguous()
    cos_sin = cache.index_select(0, safe_positions.reshape(-1)).view(*safe_positions.shape, cache.shape[-1]).float()
    cos, sin = cos_sin.chunk(2, dim=-1)

    if positions.ndim == 2:
        if getattr(rotary_emb, "mrope_interleaved", False):
            half = cos.shape[-1]
            offsets = _get_arange(tensor.device, half, torch.int64)
            h_mask = (offsets % 3 == 1) & (offsets < sections[1] * 3)
            w_mask = (offsets % 3 == 2) & (offsets < sections[2] * 3)
            cos = torch.where(h_mask, cos[1], torch.where(w_mask, cos[2], cos[0]))
            sin = torch.where(h_mask, sin[1], torch.where(w_mask, sin[2], sin[0]))
        else:
            cos = torch.cat(
                [part[i] for i, part in enumerate(cos.split(sections, dim=-1))],
                dim=-1,
            )
            sin = torch.cat(
                [part[i] for i, part in enumerate(sin.split(sections, dim=-1))],
                dim=-1,
            )

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary = tensor[..., :rotary_dim].float()
    if getattr(rotary_emb, "is_neox_style", False):
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin),
            dim=-1,
        )
    else:
        even = rotary[..., ::2]
        odd = rotary[..., 1::2]
        rotated = torch.stack(
            (even * cos - odd * sin, odd * cos + even * sin),
            dim=-1,
        ).flatten(-2)
    rotated = rotated.to(tensor.dtype)
    if rotary_dim == tensor.shape[-1]:
        return rotated
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


def qsa_rmsnorm_mrope_310p(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-torch FP32-safe GemmaRMSNorm + NeoX 1D/MRoPE replacement.

    Matches ``vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope`` semantics
    for both FP16 and BF16 inputs.
    """
    if tensor.ndim != 3:
        raise ValueError("QSA norm+RoPE input must be [tokens, heads, head_dim]")
    num_tokens, _, head_dim = tensor.shape
    if weight.ndim != 1 or weight.shape[0] != head_dim:
        raise ValueError("QSA norm+RoPE requires matching 1-D weight")
    if rope_dim <= 0 or rope_dim > head_dim or rope_dim % 2:
        raise ValueError("QSA norm+RoPE requires an even rotary width")
    if num_tokens == 0:
        return torch.empty_like(tensor)

    has_mrope = cos_sin.ndim == 3 if positions is None else positions.ndim == 2
    lib = _load_qsa_ascendc_lib()
    if (
        lib is not None
        and not _is_torch_compiling()
        and positions is not None
        and tensor.device.type == "npu"
        and tensor.dtype == torch.float16
        and weight.dtype == torch.float16
        and cos_sin.dtype == torch.float16
        and head_dim % 16 == 0
        and head_dim <= 512
        and rope_dim % 32 == 0
        and rope_dim <= head_dim
        and (not has_mrope or len(mrope_section) == 3)
    ):
        num_h = int(tensor.shape[1])
        use_strided_x = (
            hasattr(lib, "launch_qsa_rmsnorm_rope_strided_fp16")
            and tensor.stride(2) == 1
            and (num_h == 1 or tensor.stride(1) == head_dim)
            and _is_32b_aligned(tensor)
            and (num_tokens == 1 or (tensor.stride(0) >= num_h * head_dim and (tensor.stride(0) % 16) == 0))
        )
        if use_strided_x:
            x_c = tensor
            x_row_stride = int(tensor.stride(0)) if num_tokens > 1 else num_h * head_dim
        else:
            x_c = tensor.contiguous()
            x_row_stride = 0
        w_c = weight.contiguous()
        cs_c = cos_sin.contiguous()
        pos_c = positions.to(torch.int64).contiguous()
        out_t = torch.empty((num_tokens, num_h, head_dim), dtype=torch.float16, device=tensor.device)
        sec1 = int(mrope_section[1]) * 3 if has_mrope else 0
        sec2 = int(mrope_section[2]) * 3 if has_mrope else 0
        if use_strided_x:
            lib.launch_qsa_rmsnorm_rope_strided_fp16(
                _current_npu_stream_ptr(),
                x_c.data_ptr(),
                w_c.data_ptr(),
                cs_c.data_ptr(),
                pos_c.data_ptr(),
                out_t.data_ptr(),
                num_tokens,
                num_h,
                head_dim,
                rope_dim,
                cs_c.shape[0],
                float(eps),
                1 if has_mrope else 0,
                sec1,
                sec2,
                x_row_stride,
            )
        else:
            lib.launch_qsa_rmsnorm_rope_fp16(
                _current_npu_stream_ptr(),
                x_c.data_ptr(),
                w_c.data_ptr(),
                cs_c.data_ptr(),
                pos_c.data_ptr(),
                out_t.data_ptr(),
                num_tokens,
                num_h,
                head_dim,
                rope_dim,
                cs_c.shape[0],
                float(eps),
                1 if has_mrope else 0,
                sec1,
                sec2,
            )
        return out_t

    x = tensor.float()
    variance = (x * x).mean(dim=-1, keepdim=True)
    # GemmaRMSNorm uses (weight + 1.0)
    normed = x * torch.rsqrt(variance + float(eps)) * (weight.float() + 1.0)

    half_rope = rope_dim // 2
    if positions is not None:
        safe_pos = positions.clamp(0, cos_sin.shape[0] - 1).long().contiguous()
        cs = cos_sin.index_select(0, safe_pos.reshape(-1)).view(*safe_pos.shape, rope_dim).float()
    else:
        cs = cos_sin.float()

    cos, sin = cs.chunk(2, dim=-1)
    if has_mrope:
        if len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three mrope_section values")
        offsets = torch.arange(half_rope, device=tensor.device)
        h_mask = (offsets % 3 == 1) & (offsets < int(mrope_section[1]) * 3)
        w_mask = (offsets % 3 == 2) & (offsets < int(mrope_section[2]) * 3)
        cos = torch.where(h_mask, cos[1], torch.where(w_mask, cos[2], cos[0]))
        sin = torch.where(h_mask, sin[1], torch.where(w_mask, sin[2], sin[0]))

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    first = normed[..., :half_rope]
    second = normed[..., half_rope:rope_dim]
    rot_first = first * cos - second * sin
    rot_second = second * cos + first * sin
    if rope_dim == head_dim:
        out = torch.cat((rot_first, rot_second), dim=-1)
    else:
        out = torch.cat((rot_first, rot_second, normed[..., rope_dim:]), dim=-1)
    return out.to(tensor.dtype)


# ---------------------------------------------------------------------------
# 2. Strided QSA cache row store (zero host sync, negative-slot safe)
# ---------------------------------------------------------------------------


def qsa_store_cache_rows_310p(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    *,
    preserve_slot0: bool = True,
) -> None:
    """Store rows into a (possibly dim-0/dim-1 strided) 4-D QSA cache.

    Supports both ``[pages, page_size, 1, width]`` and
    ``[pages, page_size, num_kv_heads, head_dim]`` caches, and both float16
    and int64 (``rope_position_cache``) dtypes.

    When ``preserve_slot0=False`` (used by vLLM runtime where ``BlockPool``
    permanently pops physical block 0 as ``null_block``), invalid ``< 0`` slots
    clamp directly to unused null-block slot ``(0, 0)`` in just 4 kernels
    instead of 16 kernels, saving ~480 kernels/step across 10 QSA layers.
    When ``preserve_slot0=True`` (standalone/unit-test default), ``cache[0, 0]``
    is preserved on-device with zero host sync and zero 32B DMA spill.
    """
    if cache.ndim != 4:
        raise ValueError("QSA cache must be 4-D [pages, page_size, heads, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    num_blocks, page_size, num_heads, width = cache.shape

    if rows.ndim == 2:
        if num_heads != 1 or rows.shape[1] != width:
            if rows.shape[1] == num_heads * width:
                rows = rows.view(rows.shape[0], num_heads, width)
            else:
                raise ValueError("QSA cache rows have an incompatible width")
        else:
            rows = rows.unsqueeze(1)
    elif rows.ndim == 3:
        if rows.shape[1] != num_heads or rows.shape[2] != width:
            if num_heads == 1 and rows.shape[1] * rows.shape[2] == width:
                rows = rows.reshape(rows.shape[0], 1, width)
            else:
                raise ValueError("QSA cache rows have an incompatible shape")
    else:
        raise ValueError("QSA cache rows must be 2-D or 3-D")

    slots = slot_mapping.reshape(-1)
    num_updates = min(slots.shape[0], rows.shape[0])
    if num_updates == 0:
        return
    slots = slots[:num_updates]
    rows = rows[:num_updates]
    if rows.dtype != cache.dtype:
        rows = rows.to(cache.dtype)

    capacity = num_blocks * page_size
    row_width = num_heads * width
    lib = _load_qsa_ascendc_lib()
    inner_contig = cache.stride(3) == 1 and (num_heads == 1 or cache.stride(2) == width)
    if (
        lib is not None
        and not _is_torch_compiling()
        and cache.device.type == "npu"
        and inner_contig
    ):
        slots_i64 = slots.to(torch.int64).contiguous()
        rows_c = rows.reshape(num_updates, row_width).contiguous()
        if cache.dtype == torch.float16 and row_width % 16 == 0 and _is_32b_aligned(cache):
            lib.launch_qsa_store_cache_rows_fp16(
                _current_npu_stream_ptr(),
                cache.data_ptr(),
                slots_i64.data_ptr(),
                rows_c.data_ptr(),
                num_updates,
                num_blocks,
                page_size,
                row_width,
                cache.stride(0),
                cache.stride(1),
            )
            return
        if cache.dtype == torch.int64 and row_width <= 8:
            lib.launch_qsa_store_int64_rows(
                _current_npu_stream_ptr(),
                cache.data_ptr(),
                slots_i64.data_ptr(),
                rows_c.data_ptr(),
                num_updates,
                num_blocks,
                page_size,
                row_width,
                cache.stride(0),
                cache.stride(1),
            )
            return

    flat_view = _try_flat_token_2d_view(cache)

    if not preserve_slot0:
        safe_slots = slots.clamp(0, capacity - 1).long()
        if flat_view is not None:
            flat_2d, stride_tokens = flat_view
            if stride_tokens == page_size:
                flat_idx = safe_slots
            else:
                safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
                safe_tokens = safe_slots.remainder(page_size)
                flat_idx = safe_blocks * stride_tokens + safe_tokens
            flat_2d.index_copy_(0, flat_idx, rows.reshape(num_updates, row_width))
            return
        safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
        safe_tokens = safe_slots.remainder(page_size)
        cache[safe_blocks, safe_tokens] = rows
        return

    valid = (slots >= 0) & (slots < capacity)

    # Save slot (0, 0) before clamping invalid writes to (0, 0), then restore
    # slot (0, 0) on-device to either its valid written row or its original value.
    orig_zero = cache[0, 0].clone()
    safe_slots = torch.where(valid, slots, 0).long()

    if flat_view is not None:
        flat_2d, stride_tokens = flat_view
        if stride_tokens == page_size:
            flat_idx = safe_slots
        else:
            safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
            safe_tokens = safe_slots.remainder(page_size)
            flat_idx = safe_blocks * stride_tokens + safe_tokens
        flat_2d.index_copy_(0, flat_idx, rows.reshape(num_updates, row_width))
    else:
        safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
        safe_tokens = safe_slots.remainder(page_size)
        cache[safe_blocks, safe_tokens] = rows

    is_valid_zero = valid & (slots == 0)
    has_valid_zero = is_valid_zero.any()
    # Use 1-D index_select + 1-element index_copy_ so:
    # (1) 0-D indexing never triggers LocalScalarDenseNpu D2H sync during NPUGraph capture,
    # (2) 310P3's 32B-rounded DMA copy cannot spill past a 24B rope_position_cache[0, 0] row.
    zero_row_idx = is_valid_zero.to(torch.int32).argmax().reshape(1)
    zero_row = rows.index_select(0, zero_row_idx)  # [1, H, D]
    z0 = _get_arange(cache.device, 1, torch.long)
    restored_zero = torch.where(has_valid_zero, zero_row, orig_zero.unsqueeze(0))
    if flat_view is not None:
        flat_view[0].index_copy_(0, z0, restored_zero.reshape(1, row_width))
    else:
        cache[z0, z0] = restored_zero


def qsa_store_cache_rows_vllm_310p(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Fast vLLM-runtime cache store assuming BlockPool reserves block 0 as null_block."""
    qsa_store_cache_rows_310p(cache, slot_mapping, rows, preserve_slot0=False)


# ---------------------------------------------------------------------------
# 3. Compressed-key 4-token block averaging (zero Triton, zero host sync)
# ---------------------------------------------------------------------------


def can_fuse_qsa_compress_norm_store_310p(
    raw_keys: torch.Tensor,
    norm_weight: torch.Tensor,
    compressed_cache: torch.Tensor,
) -> bool:
    """Enable fused compress+norm+MRoPE+store when native Ascend C++ lib is loaded."""
    if _is_torch_compiling() or _load_qsa_ascendc_lib() is None:
        return False
    return bool(
        raw_keys.device.type == "npu"
        and raw_keys.dtype == torch.float16
        and norm_weight.dtype == torch.float16
        and compressed_cache.dtype == torch.float16
        and raw_keys.ndim == 3
        and raw_keys.shape[-1] == _FUSED_INDEX_HEAD_DIM
        and compressed_cache.ndim == 4
        and compressed_cache.stride(3) == 1
    )


def qsa_compress_groups_with_ratio_310p(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
    *,
    norm_weight: torch.Tensor | None = None,
    rotary_cache: torch.Tensor | None = None,
    compressed_cache: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pool ``compress_ratio`` consecutive raw index keys per closing token.

    Mirrors ``vllm_ascend.ops.triton.qwen4_exp.qsa.qsa_compress_groups_with_ratio``
    using pure FP32-accumulated PyTorch tensor operations (zero host sync,
    clamped indices, static shape).
    """
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError("QSA compressor-state cache does not match the compression layout")
    if compressor_state_block_table.ndim != 2 or compressor_state_block_table.shape[1] < 1:
        raise ValueError("QSA compressor-state block table must contain one block per request")
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")

    fuse_norm_store = compressed_cache is not None
    device = raw_keys.device
    head_dim = raw_keys.shape[2]
    if rows == 0:
        if fuse_norm_store:
            return None
        return (
            torch.empty((0, 1, head_dim), dtype=raw_keys.dtype, device=device),
            torch.empty((0, 3), dtype=torch.int64, device=device),
        )

    num_ring_blocks = compressor_state_cache.shape[0]
    ring_size = compressor_state_cache.shape[1]

    lib = _load_qsa_ascendc_lib()
    if (
        lib is not None
        and not _is_torch_compiling()
        and device.type == "npu"
        and raw_keys.dtype == torch.float16
        and head_dim % 16 == 0
        and head_dim <= 256
        and compressor_state_cache.stride(3) == 1
        and (rope_cache is None or rope_cache.stride(3) == 1)
        and (
            not fuse_norm_store
            or (
                norm_weight is not None
                and rotary_cache is not None
                and compressed_cache is not None
                and norm_weight.dtype == torch.float16
                and rotary_cache.dtype == torch.float16
                and compressed_cache.dtype == torch.float16
                and compressed_cache.stride(3) == 1
                and rotary_cache.shape[-1] % 32 == 0
                and rotary_cache.shape[-1] <= head_dim
            )
        )
    ):
        rk_c = raw_keys.contiguous()
        rp_c = raw_positions.to(torch.int64).contiguous()
        rbt_c = compressor_state_block_table.to(torch.int32).contiguous()
        t2r_c = token_to_req.to(torch.int32).contiguous()
        qsl_c = query_start_loc.to(torch.int32).contiguous()
        lpos_c = logical_positions.to(torch.int64).contiguous()
        cslots_c = compressed_slots.to(torch.int64).contiguous()
        has_rope = 1 if rope_cache is not None else 0
        rope_ptr = rope_cache.data_ptr() if rope_cache is not None else 0
        rope_s0 = rope_cache.stride(0) if rope_cache is not None else 0
        rope_s1 = rope_cache.stride(1) if rope_cache is not None else 0

        if fuse_norm_store:
            assert norm_weight is not None and rotary_cache is not None and compressed_cache is not None
            nw_c = norm_weight.contiguous()
            rc_c = rotary_cache.contiguous()
            lib.launch_qsa_compress_groups_fp16(
                _current_npu_stream_ptr(),
                rk_c.data_ptr(),
                rp_c.data_ptr(),
                compressor_state_cache.data_ptr(),
                rbt_c.data_ptr(),
                t2r_c.data_ptr(),
                qsl_c.data_ptr(),
                lpos_c.data_ptr(),
                cslots_c.data_ptr(),
                rope_ptr,
                nw_c.data_ptr(),
                rc_c.data_ptr(),
                compressed_cache.data_ptr(),
                0,
                0,
                rows,
                num_requests,
                head_dim,
                compress_ratio,
                num_ring_blocks,
                ring_size,
                compressor_state_cache.stride(0),
                compressor_state_cache.stride(1),
                rbt_c.stride(0),
                has_rope,
                rope_s0,
                rope_s1,
                1,
                compressed_cache.shape[0],
                compressed_cache.shape[1],
                compressed_cache.stride(0),
                compressed_cache.stride(1),
                rc_c.shape[-1],
                rc_c.shape[0],
                float(norm_eps),
                33 if has_rope else 0,
                30 if has_rope else 0,
            )
            return None

        pooled_out = torch.empty((rows, 1, head_dim), dtype=torch.float16, device=device)
        first_pos_out = torch.empty((rows, 3), dtype=torch.int64, device=device)
        lib.launch_qsa_compress_groups_fp16(
            _current_npu_stream_ptr(),
            rk_c.data_ptr(),
            rp_c.data_ptr(),
            compressor_state_cache.data_ptr(),
            rbt_c.data_ptr(),
            t2r_c.data_ptr(),
            qsl_c.data_ptr(),
            lpos_c.data_ptr(),
            cslots_c.data_ptr(),
            rope_ptr,
            0,
            0,
            0,
            pooled_out.data_ptr(),
            first_pos_out.data_ptr(),
            rows,
            num_requests,
            head_dim,
            compress_ratio,
            num_ring_blocks,
            ring_size,
            compressor_state_cache.stride(0),
            compressor_state_cache.stride(1),
            rbt_c.stride(0),
            has_rope,
            rope_s0,
            rope_s1,
            0,
            0,
            0,
            0,
            0,
            64,
            1,
            float(norm_eps),
            0,
            0,
        )
        return pooled_out, first_pos_out

    row_idx = _get_arange(device, rows, torch.int64)
    req = token_to_req.to(torch.int64)
    valid_req = (req >= 0) & (req < num_requests)
    safe_req = req.clamp(0, max(num_requests - 1, 0))

    q_start = query_start_loc.index_select(0, safe_req).to(torch.int64)
    q_end = query_start_loc.index_select(0, safe_req + 1).to(torch.int64)
    q_start = torch.where(valid_req, q_start, 0)
    q_end = torch.where(valid_req, q_end, 0)

    end_pos = logical_positions.to(torch.int64)
    chunk_start_pos = end_pos - (row_idx - q_start)

    ring_block = compressor_state_block_table.index_select(0, safe_req)[:, 0].to(torch.int64)
    ring_block = torch.where(valid_req, ring_block, -1)
    valid_ring_block = (ring_block >= 0) & (ring_block < num_ring_blocks)
    safe_ring_block = ring_block.clamp(0, max(num_ring_blocks - 1, 0))

    valid_row = (
        valid_req
        & (row_idx >= q_start)
        & (row_idx < q_end)
        & (end_pos >= compress_ratio - 1)
        & (compressed_slots >= 0)
    )

    # Vectorized [rows, compress_ratio] pooling (replaces 4-iter Python loop -> 4x fewer kernels)
    raw_keys_2d = raw_keys[:, 0, :]  # [rows, D]
    g_offsets = _get_arange(device, compress_ratio, torch.int64).unsqueeze(0)  # [1, R_c]
    pos = (end_pos - (compress_ratio - 1)).unsqueeze(1) + g_offsets  # [rows, R_c]
    use_raw = pos >= chunk_start_pos.unsqueeze(1)
    raw_row = q_start.unsqueeze(1) + (pos - chunk_start_pos.unsqueeze(1))
    valid_row_2d = valid_row.unsqueeze(1)
    valid_raw = (
        valid_row_2d
        & use_raw
        & (raw_row >= q_start.unsqueeze(1))
        & (raw_row < q_end.unsqueeze(1))
        & (raw_row >= 0)
        & (raw_row < rows)
    )
    safe_raw_row = raw_row.clamp(0, rows - 1)
    raw_vals = raw_keys_2d.index_select(0, safe_raw_row.reshape(-1)).view(rows, compress_ratio, head_dim)

    valid_ring = valid_row_2d & (~use_raw) & valid_ring_block.unsqueeze(1) & (pos >= 0)
    ring_slot = pos.clamp_min(0).remainder(ring_size)
    ring_view = _try_flat_token_2d_view(compressor_state_cache)
    if ring_view is not None:
        ring_2d, ring_stride = ring_view
        ring_flat_idx = (safe_ring_block.unsqueeze(1) * ring_stride + ring_slot).reshape(-1)
        ring_vals = ring_2d.index_select(0, ring_flat_idx).view(rows, compress_ratio, head_dim)
    else:
        ring_vals = compressor_state_cache[safe_ring_block.unsqueeze(1), ring_slot, 0]

    # Select in native dtype (FP16) before FP32 reduction to halve elementwise bandwidth.
    vals = torch.where(
        valid_raw.unsqueeze(-1),
        raw_vals,
        torch.where(valid_ring.unsqueeze(-1), ring_vals, raw_vals.new_zeros(())),
    )
    pooled = (vals.sum(dim=1, dtype=torch.float32) * (1.0 / float(compress_ratio))).to(raw_keys.dtype).unsqueeze(1)

    first_pos = end_pos - (compress_ratio - 1)
    if rope_cache is not None:
        first_from_raw = first_pos >= chunk_start_pos
        raw_first_row = q_start + (first_pos - chunk_start_pos)
        valid_raw_first = (
            valid_row
            & first_from_raw
            & (raw_first_row >= q_start)
            & (raw_first_row < q_end)
            & (raw_first_row >= 0)
            & (raw_first_row < rows)
        )
        safe_raw_first = raw_first_row.clamp(0, rows - 1)
        raw_pos_vals = raw_positions[:, 0, :].index_select(0, safe_raw_first)

        valid_ring_first = valid_row & (~first_from_raw) & valid_ring_block & (first_pos >= 0)
        ring_first_slot = first_pos.clamp_min(0).remainder(ring_size)
        rope_view = _try_flat_token_2d_view(rope_cache)
        if rope_view is not None:
            rope_2d, rope_stride = rope_view
            ring_pos_vals = rope_2d.index_select(0, safe_ring_block * rope_stride + ring_first_slot)
        else:
            ring_pos_vals = rope_cache[safe_ring_block, ring_first_slot, 0]

        first_positions = torch.where(
            valid_raw_first.unsqueeze(-1),
            raw_pos_vals,
            torch.where(valid_ring_first.unsqueeze(-1), ring_pos_vals, 0),
        )
    else:
        first_positions = (
            torch.where(valid_row, first_pos, 0).to(torch.int64).unsqueeze(-1).expand(rows, 3).contiguous()
        )

    if not fuse_norm_store:
        return pooled, first_positions

    assert compressed_cache is not None and norm_weight is not None and rotary_cache is not None
    positions_arg = first_positions.transpose(0, 1) if rope_cache is not None else first_positions[:, 0]
    mrope_sec = [11, 11, 10] if rope_cache is not None else []
    normalized = qsa_rmsnorm_mrope_310p(
        tensor=pooled,
        weight=norm_weight,
        cos_sin=rotary_cache,
        eps=norm_eps,
        mrope_section=mrope_sec,
        rope_dim=rotary_cache.shape[-1],
        positions=positions_arg,
    )
    qsa_store_cache_rows_310p(compressed_cache, compressed_slots, normalized)
    return None


# ---------------------------------------------------------------------------
# 4. Compact index packing & metadata preparation (zero Triton, zero sync)
# ---------------------------------------------------------------------------


def pack_qsa_group_indices_310p(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack selected compressed group IDs + open-group tail token IDs into ``[R, block_topk + compress_ratio - 1]``."""
    if sequence_lengths.ndim != 1:
        raise ValueError("QSA group packing requires one-dimensional sequence lengths")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = block_topk + compress_ratio - 1
    rows = query_positions.numel()
    if block_indices.shape != (rows, block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")

    device = block_indices.device
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=device)
    elif out.shape != (rows, output_width):
        raise ValueError("QSA compact selection output has an invalid shape")
    if rows == 0:
        return out

    num_requests = sequence_lengths.shape[0]
    req = token_to_req.reshape(-1).to(torch.int64)
    valid_req = (req >= 0) & (req < num_requests)
    safe_req = req.clamp(0, max(num_requests - 1, 0))
    seq_len = torch.where(
        valid_req,
        sequence_lengths.index_select(0, safe_req).to(torch.int64),
        0,
    )
    q_pos = query_positions.reshape(-1).to(torch.int64)
    complete_groups = torch.minimum(
        torch.div(q_pos + 1, compress_ratio, rounding_mode="floor"),
        torch.div(seq_len, compress_ratio, rounding_mode="floor"),
    ).clamp(0, block_topk)

    cols = _get_arange(device, block_topk, torch.int64).unsqueeze(0)
    group_part = torch.where(
        cols < complete_groups.unsqueeze(1),
        block_indices.to(torch.int32),
        -1,
    )

    tail_width = compress_ratio - 1
    if tail_width > 0:
        tail_offsets = _get_arange(device, tail_width, torch.int64).unsqueeze(0)
        tail_start = torch.div(q_pos + 1, compress_ratio, rounding_mode="floor") * compress_ratio
        tail_count = ((q_pos + 1) - tail_start).clamp(0, tail_width)
        valid_tail_count = torch.minimum(tail_count, seq_len - tail_start).clamp_min(0)
        tail_vals = (tail_start.unsqueeze(1) + tail_offsets).to(torch.int32)
        tail_part = torch.where(
            tail_offsets < valid_tail_count.unsqueeze(1),
            tail_vals,
            -1,
        )
        packed = torch.cat((group_part, tail_part), dim=1)
    else:
        packed = group_part

    if out is None:
        return packed
    out.copy_(packed)
    return out


def prepare_qsa_visible_lengths_310p(
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
    rows: int,
) -> None:
    """Pure-torch replacement for ``prepare_qsa_visible_lengths``."""
    if rows < 0 or rows > logical_positions.shape[0] or rows > token_to_req.shape[0]:
        raise ValueError("QSA prepared row count exceeds input capacity")
    if visible_lengths.shape[0] < rows:
        raise ValueError("QSA visible-length buffer is too small")
    if rows == 0:
        return
    num_reqs = seq_lens.shape[0]
    req = token_to_req[:rows].to(torch.int64)
    req = torch.where(req < 0, req + num_reqs, req)
    valid_req = (req >= 0) & (req < num_reqs)
    safe_req = req.clamp(0, max(num_reqs - 1, 0))
    lengths = torch.where(valid_req, seq_lens.index_select(0, safe_req).to(torch.int32), 0)
    pos = logical_positions[:rows].to(torch.int32)
    vis = torch.minimum((pos + 1).clamp_min(0), lengths)
    # Avoid 310P3 32-byte rounded DMA overwrite on unaligned contiguous 1D slice copy.
    if (rows * 4) % 32 == 0 or rows == visible_lengths.shape[0]:
        visible_lengths[:rows].copy_(vis)
    else:
        idx = torch.arange(rows, dtype=torch.long, device=visible_lengths.device)
        visible_lengths.index_copy_(0, idx, vis)


def prepare_qsa_lightning_v2_inputs_310p(
    query: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-torch replacement for ``prepare_qsa_lightning_v2_inputs``."""
    if query.ndim != 3 or query.shape[2] != _FUSED_INDEX_HEAD_DIM or query.shape[1] == 0:
        raise ValueError("QSA LightningV2 preparation requires query [tokens, heads, 128]")
    if compress_ratio <= 0:
        raise ValueError("compress_ratio must be positive")
    requests = sequence_lengths.numel()
    rows, heads = query.shape[:2]
    score_weight = math.ldexp(
        round(math.ldexp(1.0 / math.sqrt(_FUSED_INDEX_HEAD_DIM), _WEIGHT_FRACTION_BITS)),
        -_WEIGHT_FRACTION_BITS,
    )
    weights = torch.full((rows, heads), score_weight, dtype=torch.float32, device=query.device)
    cu_query = query_start_loc[: requests + 1].clamp_max(rows).contiguous()
    compressed = torch.div(sequence_lengths, compress_ratio, rounding_mode="floor").contiguous()
    residual = (sequence_lengths - compressed * compress_ratio).contiguous()
    return weights, cu_query, compressed, residual


def prepare_qsa_gbsa_inputs_310p(
    compact_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-torch replacement for ``prepare_qsa_gbsa_inputs``."""
    device = compact_indices.device
    rows = compact_indices.shape[0]
    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    columns = block_table.shape[1]
    if rows == 0:
        return (
            torch.empty((num_kv_heads, 0, groups), dtype=torch.int32, device=device),
            torch.empty((num_kv_heads, 0), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int64, device=device),
            torch.empty((0, columns), dtype=block_table.dtype, device=device),
        )

    num_reqs = block_table.shape[0]
    req = token_to_req.to(torch.int64)
    req = torch.where(req < 0, req + num_reqs, req).clamp(0, max(num_reqs - 1, 0))
    lengths = seq_lens.index_select(0, req).to(torch.int32)
    pos = logical_positions.to(torch.int32)
    current_visible = torch.minimum((pos + 1).clamp_min(0), lengths)

    tail_tokens = compact_indices[:, groups : groups + GBSA_RESIDUAL_TOKENS].to(torch.int64)
    valid_tail = (tail_tokens >= 0) & (tail_tokens < lengths.to(torch.int64).unsqueeze(1))
    # aclnnMaxDim on 310P3 supports int64 (not int32).
    tail_end = torch.where(valid_tail, tail_tokens + 1, 0).max(dim=-1).values.to(torch.int32)
    visible = torch.where(
        valid_tail.any(dim=-1),
        tail_end,
        torch.div(current_visible, GBSA_COMPRESS_RATIO, rounding_mode="floor") * GBSA_COMPRESS_RATIO,
    )

    group_ids = compact_indices[:, :groups].to(torch.int32)
    valid_group = (group_ids >= 0) & (
        group_ids < torch.div(visible, GBSA_COMPRESS_RATIO, rounding_mode="floor").unsqueeze(1)
    )
    counts_1d = valid_group.sum(dim=-1).to(torch.int32)
    # Compact valid entries to prefix while preserving order.
    order = torch.arange(groups, device=device).unsqueeze(0).expand(rows, -1)
    sort_key = torch.where(valid_group, order, order + groups).float()
    packed_2d = group_ids.gather(1, torch.argsort(sort_key, dim=1))
    packed_2d = torch.where(order < counts_1d.unsqueeze(1), packed_2d, -1).to(torch.int32)

    sparse_idx = packed_2d.unsqueeze(0).expand(num_kv_heads, -1, -1).contiguous()
    sparse_count = counts_1d.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
    cu_query = torch.arange(rows + 1, dtype=torch.int64, device=device)
    row_table = block_table.index_select(0, req).contiguous()
    return sparse_idx, sparse_count, visible.contiguous(), cu_query, row_table


# ---------------------------------------------------------------------------
# 5. MQA Compressed-Block Indexer Selection (replaces LightningIndexerV2)
# ---------------------------------------------------------------------------


def _select_blocks_batched_static(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    block_table: torch.Tensor,
    safe_req: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    max_pages: int,
) -> torch.Tensor:
    """Zero-host-sync, static-shape paged MQA indexer selection.

    Safe for ``FULL_DECODE_ONLY`` ACLGraph capture and replay. Uses page-chunked
    streaming top-k so VRAM stays bounded even at 128K context.
    """
    rows, _, head_dim = query.shape
    num_pages, page_size = compressed_key_cache.shape[0], compressed_key_cache.shape[1]
    device = query.device
    scale = 1.0 / math.sqrt(head_dim)

    if max_pages == 0 or num_pages == 0:
        return torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)

    capturing = _is_npu_graph_capturing()
    total_blocks = max_pages * page_size
    r_chunk = rows if capturing else min(rows, _INDEXER_DECODE_R_CHUNK)
    ck_pages_2d = _try_page_2d_view(compressed_key_cache)

    # Single-pass fast path (up to 8,192 compressed blocks = 256 pages at comp_page_size=32
    # = 32K context): eliminates streaming topk/cat/gather merges (150 topk/step -> 10 topk/step!).
    if total_blocks <= _INDEXER_SINGLE_PASS_MAX_BLOCKS and rows <= r_chunk:
        raw_pages = block_table.index_select(0, safe_req)
        if max_pages < raw_pages.shape[1]:
            raw_pages = raw_pages[:, :max_pages]
        raw_pages = raw_pages.long()  # [R, P]
        page_valid = (raw_pages >= 0) & (raw_pages < num_pages)
        safe_pages = raw_pages.clamp(0, num_pages - 1)
        if ck_pages_2d is not None:
            k_all = ck_pages_2d.index_select(0, safe_pages.reshape(-1)).view(rows, total_blocks, head_dim)
        else:
            k_all = compressed_key_cache[safe_pages, :, 0, :].reshape(rows, total_blocks, head_dim)
        if k_all.dtype != query.dtype:
            k_all = k_all.to(query.dtype)
        # MQA scores: [R, H_idx, D] @ [R, D, M] -> [R, H_idx, M] (scale > 0 omits mul without altering topk).
        # ReLU in FP16 + FP32 sum avoids materializing an FP32 [R, H_idx, M] buffer while keeping exact FP32 logits.
        scores = torch.bmm(query, k_all.transpose(1, 2))
        logits = torch.relu(scores).sum(dim=1, dtype=torch.float32)  # [R, M]
        blk_pos = _get_arange(device, total_blocks, torch.int64).unsqueeze(0)
        blk_valid = page_valid.unsqueeze(-1).expand(rows, max_pages, page_size).reshape(rows, total_blocks)
        blk_valid = blk_valid & (blk_pos < visible_blocks.unsqueeze(1))
        logits = logits.masked_fill(~blk_valid, float("-inf"))
        k_take = min(block_topk, total_blocks)
        _, top_idx = torch.topk(logits, k=k_take, dim=-1)
        top_idx = top_idx.to(torch.int32)
        if k_take < block_topk:
            top_idx = torch.nn.functional.pad(top_idx, (0, block_topk - k_take), value=-1)
        return top_idx

    page_chunk = min(max_pages, max(1, _INDEXER_PAGE_CHUNK))
    all_block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)

    for r_start in range(0, rows, r_chunk):
        r_end = min(r_start + r_chunk, rows)
        q_sub = query[r_start:r_end]  # [rc, H_idx, D]
        req_sub = safe_req[r_start:r_end]  # [rc]
        vis_sub = visible_blocks[r_start:r_end]  # [rc]
        rc = r_end - r_start

        running_vals: torch.Tensor | None = None
        running_idx: torch.Tensor | None = None

        for p_start in range(0, max_pages, page_chunk):
            p_end = min(p_start + page_chunk, max_pages)
            p_cnt = p_end - p_start
            n_blk = p_cnt * page_size
            base_blk = p_start * page_size

            # [rc, p_cnt] physical page IDs
            raw_pages = block_table.index_select(0, req_sub)[:, p_start:p_end].long()
            page_valid = (raw_pages >= 0) & (raw_pages < num_pages)
            safe_pages = raw_pages.clamp(0, num_pages - 1)

            # Gather compressed keys: [rc, p_cnt, page_size, D] -> [rc, n_blk, D]
            if ck_pages_2d is not None:
                k_chunk = ck_pages_2d.index_select(0, safe_pages.reshape(-1)).view(rc, n_blk, head_dim)
            else:
                k_chunk = compressed_key_cache[safe_pages, :, 0, :].reshape(rc, n_blk, head_dim)
            if k_chunk.dtype != q_sub.dtype:
                k_chunk = k_chunk.to(q_sub.dtype)

            # MQA scores: [rc, H_idx, D] @ [rc, D, n_blk] -> [rc, H_idx, n_blk]
            scores = torch.bmm(q_sub, k_chunk.transpose(1, 2))
            logits = torch.relu(scores).sum(dim=1, dtype=torch.float32)  # [rc, n_blk]

            blk_pos = _get_arange(device, n_blk, torch.int64).unsqueeze(0) + base_blk
            blk_valid = page_valid.unsqueeze(-1).expand(rc, p_cnt, page_size).reshape(rc, n_blk)
            blk_valid = blk_valid & (blk_pos < vis_sub.unsqueeze(1))
            logits = logits.masked_fill(~blk_valid, float("-inf"))

            k_take = min(block_topk, n_blk)
            chunk_vals, local_idx = torch.topk(logits, k=k_take, dim=-1)
            chunk_idx = (local_idx + base_blk).to(torch.int64)

            if running_vals is None:
                running_vals = chunk_vals
                running_idx = chunk_idx
            else:
                assert running_idx is not None
                cand_vals = torch.cat((running_vals, chunk_vals), dim=-1)
                cand_idx = torch.cat((running_idx, chunk_idx), dim=-1)
                k_merge = min(block_topk, cand_vals.shape[-1])
                running_vals, merge_pos = torch.topk(cand_vals, k=k_merge, dim=-1)
                running_idx = cand_idx.gather(1, merge_pos)

        assert running_idx is not None
        k_final = running_idx.shape[1]
        if k_final < block_topk:
            running_idx = torch.nn.functional.pad(
                running_idx.to(torch.int32), (0, block_topk - k_final), value=-1
            )
        else:
            running_idx = running_idx.to(torch.int32)
        all_block_indices[r_start:r_end].copy_(running_idx)

    return all_block_indices


def _select_blocks_prefill_per_request(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    compress_ratio: int,
    skip_topk_when_all_visible: bool = True,
) -> torch.Tensor:
    """Request-batched eager prefill indexer sharing one K gather per request."""
    rows, num_heads, head_dim = query.shape
    num_pages, page_size = compressed_key_cache.shape[0], compressed_key_cache.shape[1]
    max_table_pages = block_table.shape[1]
    device = query.device
    scale = 1.0 / math.sqrt(head_dim)

    all_block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    if rows == 0 or max_table_pages == 0 or num_pages == 0:
        return all_block_indices

    num_reqs = seq_lens.shape[0]
    starts_cpu = query_start_loc[: num_reqs + 1].detach().cpu().tolist()
    lens_cpu = seq_lens.detach().cpu().tolist()

    for req_id in range(num_reqs):
        q_start = min(max(int(starts_cpu[req_id]), 0), rows)
        q_end = min(max(int(starts_cpu[req_id + 1]), q_start), rows)
        t_req = q_end - q_start
        if t_req <= 0:
            continue
        seq_len = max(int(lens_cpu[req_id]), 0)
        req_total_blocks = min(seq_len // compress_ratio, max_table_pages * page_size)
        if req_total_blocks <= 0:
            continue

        # Fast path: when every compressed block in the request fits inside
        # block_topk (seq_len <= 2048), all visible blocks 0..vis-1 are selected.
        if skip_topk_when_all_visible and req_total_blocks <= block_topk:
            ar = torch.arange(block_topk, dtype=torch.int32, device=device)
            ar = torch.where(ar < req_total_blocks, ar, -1).unsqueeze(0)
            all_block_indices[q_start:q_end].copy_(ar.expand(t_req, -1))
            continue

        req_pages_cnt = min(_cdiv(req_total_blocks, page_size), max_table_pages)
        raw_pages = block_table[req_id, :req_pages_cnt].long()
        page_valid = (raw_pages >= 0) & (raw_pages < num_pages)
        safe_pages = raw_pages.clamp(0, num_pages - 1)

        # Gather K ONCE for all t_req query tokens of this request!
        ck_pages_2d = _try_page_2d_view(compressed_key_cache)
        if ck_pages_2d is not None:
            k_req = ck_pages_2d.index_select(0, safe_pages).view(req_pages_cnt * page_size, head_dim)
        else:
            k_req = compressed_key_cache[safe_pages, :, 0, :].reshape(req_pages_cnt * page_size, head_dim)
        k_req = k_req[:req_total_blocks]  # [M, D]
        if k_req.dtype != query.dtype:
            k_req = k_req.to(query.dtype)
        blk_valid_req = (
            page_valid.unsqueeze(-1).expand(req_pages_cnt, page_size).reshape(-1)[:req_total_blocks]
        )

        # Chunk along query rows and (if M > 4096) along compressed blocks
        m_chunk = 4096
        k_t_full = k_req.transpose(0, 1)  # [D, M]
        for qs in range(q_start, q_end, _INDEXER_PREFILL_Q_CHUNK):
            qe = min(qs + _INDEXER_PREFILL_Q_CHUNK, q_end)
            qc = qe - qs
            q_flat = query[qs:qe].reshape(qc * num_heads, head_dim)
            vis_sub = visible_blocks[qs:qe]  # [qc]

            running_vals: torch.Tensor | None = None
            running_idx: torch.Tensor | None = None
            for ms in range(0, req_total_blocks, m_chunk):
                me = min(ms + m_chunk, req_total_blocks)
                mc = me - ms
                scores = torch.matmul(q_flat, k_t_full[:, ms:me]).view(qc, num_heads, mc).float()
                logits = torch.relu(scores).sum(dim=1) * scale
                blk_pos = torch.arange(ms, me, dtype=torch.int64, device=device).unsqueeze(0)
                mask = blk_valid_req[ms:me].unsqueeze(0) & (blk_pos < vis_sub.unsqueeze(1))
                logits = logits.masked_fill(~mask, float("-inf"))

                k_take = min(block_topk, mc)
                c_vals, c_local = torch.topk(logits, k=k_take, dim=-1)
                c_idx = (c_local + ms).to(torch.int64)
                if running_vals is None:
                    running_vals = c_vals
                    running_idx = c_idx
                else:
                    assert running_idx is not None
                    cand_vals = torch.cat((running_vals, c_vals), dim=-1)
                    cand_idx = torch.cat((running_idx, c_idx), dim=-1)
                    k_merge = min(block_topk, cand_vals.shape[-1])
                    running_vals, m_pos = torch.topk(cand_vals, k=k_merge, dim=-1)
                    running_idx = cand_idx.gather(1, m_pos)

            assert running_idx is not None
            k_final = running_idx.shape[1]
            if k_final < block_topk:
                running_idx = torch.nn.functional.pad(
                    running_idx.to(torch.int32), (0, block_topk - k_final), value=-1
                )
            else:
                running_idx = running_idx.to(torch.int32)
            all_block_indices[qs:qe].copy_(running_idx)

    return all_block_indices


def qsa_select_paged_tokens_310p(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: Any,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    skip_topk_when_all_visible: bool = True,
) -> torch.Tensor:
    """Select QSA compressed blocks + tail tokens on Ascend 310P3.

    Drop-in replacement for ``qsa_select_paged_tokens_lightning_v2``.
    Preserves the exact compact output contract:
    ``out[:rows, :block_topk]`` holds selected compressed group IDs (padded with ``-1``),
    ``out[:rows, block_topk : block_topk + compress_ratio - 1]`` holds trailing open-group
    token IDs (padded with ``-1``), and remaining columns are ``-1``.
    """
    rows = query.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    if rows == 0:
        out.fill_(-1)
        return out

    block_topk = token_topk // compress_ratio
    packed_width = block_topk + compress_ratio - 1
    num_reqs = attn_metadata.seq_lens.shape[0]
    lengths = attn_metadata.seq_lens[:num_reqs]
    block_table = attn_metadata.block_table[:num_reqs]
    token_to_req = attn_metadata.token_to_req[:rows]
    logical_positions = attn_metadata.logical_positions[:rows]

    capturing = _is_npu_graph_capturing()
    num_prefills = getattr(attn_metadata, "num_prefills", None)
    max_query_len = getattr(attn_metadata, "max_query_len", None)
    max_seq_len = getattr(attn_metadata, "max_seq_len", None)
    has_query_start_loc = getattr(attn_metadata, "query_start_loc", None) is not None

    use_prefill_path = (
        not capturing
        and has_query_start_loc
        and (
            (num_prefills is not None and num_prefills > 0)
            or (max_query_len is not None and max_query_len > 4)
            or (rows > num_reqs * 4)
        )
    )

    page_size = compressed_key_cache.shape[1]
    max_table_pages = block_table.shape[1]

    # Native Ascend C++ fast path: on-device dynamic vis_blocks skipping,
    # MTP shared-request K-load, hardware RpSort16/MrgSort4 FP32 Top-512!
    lib = _load_qsa_ascendc_lib()
    if (
        lib is not None
        and not _is_torch_compiling()
        and not use_prefill_path
        and query.device.type == "npu"
        and query.dtype == torch.float16
        and compressed_key_cache.dtype == torch.float16
        and 1 <= query.shape[1] <= 8
        and block_topk == 512
        and compress_ratio == 4
        and query.shape[2] == _FUSED_INDEX_HEAD_DIM
        and page_size >= 32
        and page_size % 32 == 0
        and compressed_key_cache.stride(3) == 1
        and compressed_key_cache.stride(1) == _FUSED_INDEX_HEAD_DIM
        and _is_32b_aligned(compressed_key_cache)
        and out.dtype == torch.int32
        and out.is_contiguous()
        and out.shape[1] >= packed_width
        and rows <= _INDEXER_DECODE_R_CHUNK
        and max_table_pages > 0
        and compressed_key_cache.shape[0] > 0
    ):
        q_c = query.contiguous()
        bt_c = block_table.to(torch.int32).contiguous()
        t2r_c = token_to_req.to(torch.int32).contiguous()
        lpos_c = logical_positions.to(torch.int64).contiguous()
        sl_c = lengths.to(torch.int32).contiguous()
        ws_props = _get_qsa_indexer_ws(query.device)
        # Multi-row 64B cacheline partitioning requires output_width >= 528 (or %16==0)
        # and 32B-aligned base pointer; stage through a 528-wide aligned buffer for
        # compact output_width=515 so row r+1 never touches row r's [512..514] tails!
        need_stage = (
            (rows > 1 and out.shape[1] < 528 and (out.shape[1] % 16) != 0)
            or not _is_32b_aligned(out)
        )
        stage_w = max(528, ((out.shape[1] + 15) // 16) * 16)
        dst = torch.empty((rows, stage_w), dtype=torch.int32, device=query.device) if need_stage else out
        if hasattr(lib, "launch_qsa_indexer_select_v2_fp16"):
            rc = lib.launch_qsa_indexer_select_v2_fp16(
                _current_npu_stream_ptr(),
                q_c.data_ptr(),
                compressed_key_cache.data_ptr(),
                bt_c.data_ptr(),
                t2r_c.data_ptr(),
                lpos_c.data_ptr(),
                sl_c.data_ptr(),
                dst.data_ptr(),
                ws_props.data_ptr(),
                rows,
                num_reqs,
                query.shape[1],
                compressed_key_cache.shape[0],
                page_size,
                max_table_pages,
                compressed_key_cache.stride(0),
                compressed_key_cache.stride(1),
                bt_c.stride(0),
                compress_ratio,
                dst.shape[1],
                1 if skip_topk_when_all_visible else 0,
                1 if _qsa_idx_grouped_k_enabled() else 0,
            )
        else:
            rc = lib.launch_qsa_indexer_select_fp16(
                _current_npu_stream_ptr(),
                q_c.data_ptr(),
                compressed_key_cache.data_ptr(),
                bt_c.data_ptr(),
                t2r_c.data_ptr(),
                lpos_c.data_ptr(),
                sl_c.data_ptr(),
                dst.data_ptr(),
                ws_props.data_ptr(),
                rows,
                num_reqs,
                query.shape[1],
                compressed_key_cache.shape[0],
                page_size,
                max_table_pages,
                compressed_key_cache.stride(0),
                compressed_key_cache.stride(1),
                bt_c.stride(0),
                compress_ratio,
                dst.shape[1],
                1 if skip_topk_when_all_visible else 0,
            )
        if rc == 0:
            if need_stage:
                src_slice = dst[:, : out.shape[1]].contiguous()
                if (out.numel() * 4) % 32 == 0 and _is_32b_aligned(out):
                    out.copy_(src_slice)
                else:
                    flat_n = out.numel()
                    idx = _get_arange(query.device, flat_n, torch.long)
                    out.reshape(-1).index_copy_(0, idx, src_slice.reshape(-1))
            return out

    out.fill_(-1)
    req = token_to_req.to(torch.int64)
    valid_req = (req >= 0) & (req < num_reqs)
    safe_req = req.clamp(0, max(num_reqs - 1, 0))
    row_seq_lens = torch.where(valid_req, lengths.index_select(0, safe_req).to(torch.int64), 0)
    visible_blocks = torch.minimum(
        torch.div(logical_positions.to(torch.int64) + 1, compress_ratio, rounding_mode="floor"),
        torch.div(row_seq_lens, compress_ratio, rounding_mode="floor"),
    ).clamp_min(0)

    if use_prefill_path:
        block_indices = _select_blocks_prefill_per_request(
            query,
            compressed_key_cache,
            block_table,
            attn_metadata.query_start_loc,
            lengths,
            visible_blocks,
            block_topk,
            compress_ratio,
            skip_topk_when_all_visible=skip_topk_when_all_visible,
        )
    else:
        # Static-shape, zero-host-sync path (safe for FULL_DECODE_ONLY ACLGraph).
        if not capturing and isinstance(max_seq_len, int) and max_seq_len >= 0:
            active_blocks = max_seq_len // compress_ratio
            if skip_topk_when_all_visible and active_blocks <= block_topk:
                block_indices = (
                    torch.arange(block_topk, dtype=torch.int32, device=query.device)
                    .unsqueeze(0)
                    .expand(rows, -1)
                    .contiguous()
                )
            else:
                active_pages = min(max_table_pages, _cdiv(max(active_blocks, 1), page_size))
                block_indices = _select_blocks_batched_static(
                    query,
                    compressed_key_cache,
                    block_table,
                    safe_req,
                    visible_blocks,
                    block_topk,
                    active_pages,
                )
        else:
            block_indices = _select_blocks_batched_static(
                query,
                compressed_key_cache,
                block_table,
                safe_req,
                visible_blocks,
                block_topk,
                max_table_pages,
            )

    packed_res = pack_qsa_group_indices_310p(
        block_indices,
        logical_positions,
        lengths,
        token_to_req,
        compress_ratio,
        token_topk,
    )
    # Pad packed width to a 32-byte boundary (multiple of 8 int32s) when writing
    # into a wider output buffer so 310P3's 32B-rounded DMA copy never clobbers
    # trailing -1 sentinel columns when rows == 1.
    aligned_width = ((packed_width + 7) // 8) * 8
    if out.shape[1] >= aligned_width and aligned_width > packed_width:
        padded = torch.nn.functional.pad(packed_res, (0, aligned_width - packed_width), value=-1)
        out[:rows, :aligned_width].copy_(padded)
    else:
        out[:rows, :packed_width].copy_(packed_res)
    return out


# ---------------------------------------------------------------------------
# 6. Paged Block-Sparse GQA Attention (replaces GBSA & Union GBSA)
# ---------------------------------------------------------------------------


def _sparse_gqa_chunk(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute exact QSA sparse paged GQA for a chunk of query rows.

    Zero host-device syncs, static shapes, clamped gather indices, FP32 softmax
    with ``-1e9`` mask + post-softmax zeroing (zero NaN even for all-masked rows).
    Uses 4-token group gather when ``page_size % 4 == 0`` and inner dims are
    contiguous (4x fewer gather indices and 4x wider contiguous loads).
    """
    rows, num_heads, head_dim = query.shape
    num_pages, page_size, num_kv_heads, _ = key_cache.shape
    num_groups = num_heads // num_kv_heads
    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    max_logical_pages = block_table.shape[1]
    num_reqs = block_table.shape[0]
    device = query.device

    req = token_to_req.to(torch.int64)
    req = torch.where(req < 0, req + num_reqs, req)
    valid_req = (req >= 0) & (req < num_reqs)
    safe_req = req.clamp(0, max(num_reqs - 1, 0))

    lengths = torch.where(valid_req, seq_lens.index_select(0, safe_req).to(torch.int64), 0)
    pos = logical_positions.to(torch.int64)
    current_visible = torch.minimum((pos + 1).clamp_min(0), lengths)

    # Exact GBSA / MTP skip-topk visibility rule from gbsa_input_preparation.py
    tail_tokens = compact_indices[:, groups : groups + GBSA_RESIDUAL_TOKENS].to(torch.int64)
    valid_tail = valid_req.unsqueeze(1) & (tail_tokens >= 0) & (tail_tokens < lengths.unsqueeze(1))
    tail_end = torch.where(valid_tail, tail_tokens + 1, 0).max(dim=-1).values
    visible = torch.where(
        valid_tail.any(dim=-1),
        tail_end,
        torch.div(current_visible, GBSA_COMPRESS_RATIO, rounding_mode="floor") * GBSA_COMPRESS_RATIO,
    )

    group_ids = compact_indices[:, :groups].to(torch.int64)
    valid_group = (
        valid_req.unsqueeze(1)
        & (group_ids >= 0)
        & (group_ids < torch.div(visible, GBSA_COMPRESS_RATIO, rounding_mode="floor").unsqueeze(1))
    )

    # Flatten block_table for 1-D AICore index_select (avoids AICPU 2-tensor aclnnIndex).
    bt_flat = (block_table if block_table.is_contiguous() else block_table.contiguous()).reshape(-1)
    req_page_base = (safe_req * max_logical_pages).unsqueeze(1)  # [rows, 1]

    # Check if 4-token group gather is eligible (dim 1..3 contiguous and page_size % 4 == 0)
    can_group_gather = (
        page_size % GBSA_COMPRESS_RATIO == 0
        and key_cache.stride(1) == num_kv_heads * head_dim
        and key_cache.stride(2) == head_dim
        and key_cache.stride(3) == 1
        and value_cache.stride(1) == num_kv_heads * head_dim
        and value_cache.stride(2) == head_dim
        and value_cache.stride(3) == 1
    )

    if can_group_gather:
        groups_per_page = page_size // GBSA_COMPRESS_RATIO
        safe_group = torch.where(valid_group, group_ids, 0)
        g_logical_page = torch.div(safe_group, groups_per_page, rounding_mode="floor")
        g_offset = safe_group.remainder(groups_per_page)
        valid_group = valid_group & (g_logical_page < max_logical_pages)
        safe_g_lpage = g_logical_page.clamp(0, max_logical_pages - 1)
        g_phys_page = (
            bt_flat.index_select(0, (req_page_base + safe_g_lpage).reshape(-1))
            .view(rows, groups)
            .long()
        )
        valid_group = valid_group & (g_phys_page >= 0) & (g_phys_page < num_pages)
        safe_g_ppage = g_phys_page.clamp(0, num_pages - 1)

        k_g_view = _try_flat_group_2d_view(key_cache, GBSA_COMPRESS_RATIO)
        v_g_view = _try_flat_group_2d_view(value_cache, GBSA_COMPRESS_RATIO)
        if k_g_view is not None and v_g_view is not None:
            k_flat_g, kg_stride = k_g_view
            v_flat_g, vg_stride = v_g_view
            kg_idx = (safe_g_ppage * kg_stride + g_offset).reshape(-1)
            vg_idx = kg_idx if vg_stride == kg_stride else (safe_g_ppage * vg_stride + g_offset).reshape(-1)
            k_groups = k_flat_g.index_select(0, kg_idx).view(
                rows, groups * GBSA_COMPRESS_RATIO, num_kv_heads, head_dim
            )
            v_groups = v_flat_g.index_select(0, vg_idx).view(
                rows, groups * GBSA_COMPRESS_RATIO, num_kv_heads, head_dim
            )
        else:
            k4 = key_cache.view(num_pages, groups_per_page, GBSA_COMPRESS_RATIO, num_kv_heads, head_dim)
            v4 = value_cache.view(num_pages, groups_per_page, GBSA_COMPRESS_RATIO, num_kv_heads, head_dim)
            k_groups = k4[safe_g_ppage, g_offset].reshape(
                rows, groups * GBSA_COMPRESS_RATIO, num_kv_heads, head_dim
            )
            v_groups = v4[safe_g_ppage, g_offset].reshape(
                rows, groups * GBSA_COMPRESS_RATIO, num_kv_heads, head_dim
            )
        group_tok_valid = (
            valid_group.unsqueeze(-1)
            .expand(rows, groups, GBSA_COMPRESS_RATIO)
            .reshape(rows, groups * GBSA_COMPRESS_RATIO)
        )

        # Gather the 3 residual tail tokens
        safe_tail = torch.where(valid_tail, tail_tokens, 0)
        t_logical_page = torch.div(safe_tail, page_size, rounding_mode="floor")
        t_offset = safe_tail.remainder(page_size)
        valid_tail = valid_tail & (t_logical_page < max_logical_pages)
        safe_t_lpage = t_logical_page.clamp(0, max_logical_pages - 1)
        t_phys_page = (
            bt_flat.index_select(0, (req_page_base + safe_t_lpage).reshape(-1))
            .view(rows, GBSA_RESIDUAL_TOKENS)
            .long()
        )
        valid_tail = valid_tail & (t_phys_page >= 0) & (t_phys_page < num_pages)
        safe_t_ppage = t_phys_page.clamp(0, num_pages - 1)

        k_t_view = _try_flat_token_2d_view(key_cache)
        v_t_view = _try_flat_token_2d_view(value_cache)
        if k_t_view is not None and v_t_view is not None:
            k_flat_t, kt_stride = k_t_view
            v_flat_t, vt_stride = v_t_view
            kt_idx = (safe_t_ppage * kt_stride + t_offset).reshape(-1)
            vt_idx = kt_idx if vt_stride == kt_stride else (safe_t_ppage * vt_stride + t_offset).reshape(-1)
            k_tail = k_flat_t.index_select(0, kt_idx).view(
                rows, GBSA_RESIDUAL_TOKENS, num_kv_heads, head_dim
            )
            v_tail = v_flat_t.index_select(0, vt_idx).view(
                rows, GBSA_RESIDUAL_TOKENS, num_kv_heads, head_dim
            )
        else:
            k_tail = key_cache[safe_t_ppage, t_offset]  # [rows, 3, H_kv, D]
            v_tail = value_cache[safe_t_ppage, t_offset]

        group_len = groups * GBSA_COMPRESS_RATIO
        tok_valid = torch.cat((group_tok_valid, valid_tail), dim=1)  # [rows, K_len]

        # Zero-copy split-BMM avoids copying full [rows, 2048, H_kv, D] K & V tensors
        # in torch.cat (saves ~40 MB/step HBM traffic at B=1, ~320 MB/step at B=8).
        q_scaled = (query.float() * scale).to(query.dtype)
        if num_kv_heads == 1:
            q_3d = q_scaled  # [rows, H_q, D]
            kg_3d = k_groups.view(rows, group_len, head_dim)
            kt_3d = k_tail.view(rows, GBSA_RESIDUAL_TOKENS, head_dim)
            vg_3d = v_groups.view(rows, group_len, head_dim)
            vt_3d = v_tail.view(rows, GBSA_RESIDUAL_TOKENS, head_dim)
            scores_g = torch.bmm(q_3d, kg_3d.transpose(1, 2)).float()
            scores_t = torch.bmm(q_3d, kt_3d.transpose(1, 2)).float()
            scores = torch.cat((scores_g, scores_t), dim=-1)  # [rows, H_q, K_len]
            mask = ~tok_valid.unsqueeze(1)
            scores = scores.masked_fill(mask, _SOFTMAX_MASK_VALUE)
            probs = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0).to(vg_3d.dtype)
            out = torch.bmm(probs[:, :, :group_len], vg_3d) + torch.bmm(probs[:, :, group_len:], vt_3d)
            return out.to(query.dtype)

        q_gqa = q_scaled.view(rows, num_kv_heads, num_groups, head_dim)
        kg_gqa = k_groups.transpose(1, 2)
        kt_gqa = k_tail.transpose(1, 2)
        vg_gqa = v_groups.transpose(1, 2)
        vt_gqa = v_tail.transpose(1, 2)
        scores_g = torch.matmul(q_gqa, kg_gqa.transpose(-1, -2)).float()
        scores_t = torch.matmul(q_gqa, kt_gqa.transpose(-1, -2)).float()
        scores = torch.cat((scores_g, scores_t), dim=-1)  # [rows, H_kv, G, K_len]
        mask = ~tok_valid[:, None, None, :]
        scores = scores.masked_fill(mask, _SOFTMAX_MASK_VALUE)
        probs = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0).to(vg_gqa.dtype)
        out = torch.matmul(probs[..., :group_len], vg_gqa) + torch.matmul(probs[..., group_len:], vt_gqa)
        return out.reshape(rows, num_heads, head_dim).to(query.dtype)
    else:
        g_offsets = _get_arange(device, GBSA_COMPRESS_RATIO, torch.int64)
        group_tokens = (group_ids.unsqueeze(-1) * GBSA_COMPRESS_RATIO + g_offsets).reshape(
            rows, groups * GBSA_COMPRESS_RATIO
        )
        group_tok_valid = (
            valid_group.unsqueeze(-1)
            .expand(rows, groups, GBSA_COMPRESS_RATIO)
            .reshape(rows, groups * GBSA_COMPRESS_RATIO)
        )
        all_tokens = torch.cat((group_tokens, tail_tokens), dim=1)
        tok_valid = torch.cat((group_tok_valid, valid_tail), dim=1)

        safe_tok = torch.where(tok_valid, all_tokens, 0)
        logical_page = torch.div(safe_tok, page_size, rounding_mode="floor")
        page_offset = safe_tok.remainder(page_size)
        tok_valid = tok_valid & (logical_page < max_logical_pages)
        safe_lpage = logical_page.clamp(0, max_logical_pages - 1)
        phys_page = (
            bt_flat.index_select(0, (req_page_base + safe_lpage).reshape(-1))
            .view_as(safe_lpage)
            .long()
        )
        tok_valid = tok_valid & (phys_page >= 0) & (phys_page < num_pages)
        safe_ppage = phys_page.clamp(0, num_pages - 1)

        k_t_view = _try_flat_token_2d_view(key_cache)
        v_t_view = _try_flat_token_2d_view(value_cache)
        if k_t_view is not None and v_t_view is not None:
            k_flat_t, kt_stride = k_t_view
            v_flat_t, vt_stride = v_t_view
            k_len = safe_ppage.shape[1]
            kt_idx = (safe_ppage * kt_stride + page_offset).reshape(-1)
            vt_idx = kt_idx if vt_stride == kt_stride else (safe_ppage * vt_stride + page_offset).reshape(-1)
            k_sel = k_flat_t.index_select(0, kt_idx).view(rows, k_len, num_kv_heads, head_dim)
            v_sel = v_flat_t.index_select(0, vt_idx).view(rows, k_len, num_kv_heads, head_dim)
        else:
            k_sel = key_cache[safe_ppage, page_offset]
            v_sel = value_cache[safe_ppage, page_offset]

    # GQA matmul without repeat_interleave (fallback when inner dims are strided):
    # Q: [rows, H_kv, G, D], K/V: [rows, H_kv, K_len, D]
    q_gqa = (query.float() * scale).to(query.dtype).view(rows, num_kv_heads, num_groups, head_dim)
    k_gqa = k_sel.transpose(1, 2)
    v_gqa = v_sel.transpose(1, 2)

    scores = torch.matmul(q_gqa, k_gqa.transpose(-1, -2)).float()  # [rows, H_kv, G, K_len]
    mask = ~tok_valid[:, None, None, :]
    scores = scores.masked_fill(mask, _SOFTMAX_MASK_VALUE)
    probs = torch.softmax(scores, dim=-1)
    probs = probs.masked_fill(mask, 0.0)
    out = torch.matmul(probs.to(v_gqa.dtype), v_gqa)  # [rows, H_kv, G, D]
    return out.reshape(rows, num_heads, head_dim).to(query.dtype)


def _dense_causal_request_gqa(
    query_req: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    logical_positions_req: torch.Tensor,
    seq_len: int,
    scale: float,
) -> torch.Tensor:
    """Shared-KV causal GQA for eager prefill requests with ``seq_len <= budget``.

    Gathers K and V ONCE for the entire request (``[seq_len, H_kv, D]``) instead
    of per query token, reducing HBM bandwidth by up to 2000x during prefill.
    """
    t_req, num_heads, head_dim = query_req.shape
    num_pages, page_size, num_kv_heads, _ = key_cache.shape
    num_groups = num_heads // num_kv_heads
    device = query_req.device

    if seq_len <= 0 or num_pages == 0 or block_table_row.numel() == 0:
        return torch.zeros_like(query_req)

    num_req_pages = min(_cdiv(seq_len, page_size), block_table_row.shape[0])
    raw_pages = block_table_row[:num_req_pages].long()
    page_valid = (raw_pages >= 0) & (raw_pages < num_pages)
    safe_pages = raw_pages.clamp(0, num_pages - 1)

    kv_cap = num_req_pages * page_size
    eff_len = min(seq_len, kv_cap)
    # Gather [num_req_pages, page_size, H_kv, D] -> [H_kv, eff_len, D]
    k_pages_2d = _try_page_2d_view(key_cache)
    v_pages_2d = _try_page_2d_view(value_cache)
    if k_pages_2d is not None and v_pages_2d is not None:
        k_req = (
            k_pages_2d.index_select(0, safe_pages)
            .view(kv_cap, num_kv_heads, head_dim)[:eff_len]
            .transpose(0, 1)
            .contiguous()
        )
        v_req = (
            v_pages_2d.index_select(0, safe_pages)
            .view(kv_cap, num_kv_heads, head_dim)[:eff_len]
            .transpose(0, 1)
            .contiguous()
        )
    else:
        k_req = key_cache[safe_pages].reshape(kv_cap, num_kv_heads, head_dim)[:eff_len].transpose(0, 1).contiguous()
        v_req = value_cache[safe_pages].reshape(kv_cap, num_kv_heads, head_dim)[:eff_len].transpose(0, 1).contiguous()
    kv_valid = page_valid.unsqueeze(-1).expand(num_req_pages, page_size).reshape(-1)[:eff_len]
    kv_pos = torch.arange(eff_len, dtype=torch.int64, device=device)

    out = torch.empty_like(query_req)
    k_t = k_req.transpose(-1, -2)  # [H_kv, D, eff_len]

    for qs in range(0, t_req, _ATTN_DENSE_Q_CHUNK):
        qe = min(qs + _ATTN_DENSE_Q_CHUNK, t_req)
        qc = qe - qs
        # [H_kv, qc * G, D] @ [H_kv, D, eff_len] -> [H_kv, qc, G, eff_len]
        q_sub = (
            (query_req[qs:qe].float() * scale)
            .to(query_req.dtype)
            .view(qc, num_kv_heads, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(num_kv_heads, qc * num_groups, head_dim)
        )
        scores = torch.bmm(q_sub, k_t).view(num_kv_heads, qc, num_groups, eff_len).float()
        q_pos = logical_positions_req[qs:qe].to(torch.int64)
        valid = kv_valid.unsqueeze(0) & (kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (q_pos.unsqueeze(1) >= 0)
        mask = ~valid[None, :, None, :]
        scores = scores.masked_fill(mask, _SOFTMAX_MASK_VALUE)
        probs = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)
        probs_flat = probs.to(v_req.dtype).reshape(num_kv_heads, qc * num_groups, eff_len)
        o_sub = (
            torch.bmm(probs_flat, v_req)
            .view(num_kv_heads, qc, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(qc, num_heads, head_dim)
        )
        out[qs:qe].copy_(o_sub.to(query_req.dtype))

    return out


def _try_ascendc_sparse_gqa(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    scale: float,
) -> bool:
    """Dispatch to native Ascend C++ online-softmax Split-KV paged sparse GQA if eligible."""
    lib = _load_qsa_ascendc_lib()
    if lib is None or _is_torch_compiling() or query.device.type != "npu":
        return False
    rows, num_q_heads, head_dim = query.shape
    num_pages, page_size, num_kv_heads, _ = key_cache.shape
    num_groups = num_q_heads // num_kv_heads
    if (
        query.dtype != torch.float16
        or head_dim != 256
        or num_groups > 8
        or page_size % GBSA_COMPRESS_RATIO != 0
        or key_cache.stride(3) != 1
        or value_cache.stride(3) != 1
        or not _is_32b_aligned(key_cache)
        or not _is_32b_aligned(value_cache)
        or compact_indices.stride(1) != 1
        or block_table.stride(1) != 1
    ):
        return False

    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    q_c = query.contiguous()
    ci_t = compact_indices if compact_indices.dtype == torch.int32 else compact_indices.to(torch.int32).contiguous()
    bt_t = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32).contiguous()
    t2r_c = token_to_req.to(torch.int32).contiguous()
    lpos_c = logical_positions.to(torch.int64).contiguous()
    sl_c = seq_lens.to(torch.int32).contiguous()
    out_direct = output.is_contiguous() and output.dtype == torch.float16
    out_buf = output if out_direct else torch.empty_like(q_c)
    ws_o, ws_ml = _get_qsa_attn_ws(query.device, rows, num_q_heads)

    lib.launch_qsa_sparse_gqa_fp16(
        _current_npu_stream_ptr(),
        q_c.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        ci_t.data_ptr(),
        bt_t.data_ptr(),
        t2r_c.data_ptr(),
        lpos_c.data_ptr(),
        sl_c.data_ptr(),
        out_buf.data_ptr(),
        ws_o.data_ptr(),
        ws_ml.data_ptr(),
        rows,
        num_q_heads,
        num_kv_heads,
        num_pages,
        page_size,
        groups,
        block_table.shape[0],
        block_table.shape[1],
        ci_t.stride(0),
        bt_t.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        float(scale),
    )
    if not out_direct:
        output.copy_(out_buf)
    return True


def qsa_gbsa_attention_310p(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    prepared_metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in 310P3 replacement for ``qsa_gbsa_attention`` (FP16/BF16, no GBSA)."""
    del prepared_metadata
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA attention requires 4-D K/V caches")
    if key_cache.shape != value_cache.shape:
        raise ValueError("QSA attention requires matching K/V cache shapes")
    num_kv_heads = key_cache.shape[2]
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA attention requires FP16/BF16 query")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError("QSA attention requires matching Q/K/V dtypes")
    if compact_indices.shape[1] <= GBSA_RESIDUAL_TOKENS:
        raise ValueError("QSA attention requires compact indices with residual tail slots")
    if min(key_cache.shape[:3]) == 0 or min(block_table.shape) == 0:
        raise ValueError("QSA attention requires nonempty KV cache and block table")
    if key_cache.shape[-1] != query.shape[-1]:
        raise ValueError("QSA attention requires matching Q/K head dimensions")
    if query.shape[1] % num_kv_heads:
        raise ValueError("QSA attention requires query heads divisible by KV heads")
    if seq_lens.shape != (block_table.shape[0],):
        raise ValueError("QSA attention sequence lengths must match block table rows")
    if token_to_req.shape != (query.shape[0],):
        raise ValueError("QSA attention request mapping must match query rows")
    if logical_positions.shape != (query.shape[0],):
        raise ValueError("QSA attention logical positions must match query rows")

    rows = query.shape[0]
    if rows == 0:
        return output

    scale = query.shape[-1] ** -0.5
    capturing = _is_npu_graph_capturing()

    # Decode / ACLGraph capture path: zero host sync, static shape!
    if capturing or rows <= _ATTN_SPARSE_Q_CHUNK:
        if _try_ascendc_sparse_gqa(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
            scale,
        ):
            return output
        res = _sparse_gqa_chunk(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            scale,
        )
        output.copy_(res)
        return output

    # Eager prefill / large mixed batch:
    # Check if rows are grouped by request so short/medium prefill requests
    # (seq_len <= budget and dense causal selection) can reuse a single K/V gather.
    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    token_budget = groups * GBSA_COMPRESS_RATIO
    req_cpu = token_to_req.detach().cpu().tolist()
    seq_lens_cpu = seq_lens.detach().cpu().tolist()
    num_reqs = block_table.shape[0]

    # Partition into contiguous same-request spans
    spans: list[tuple[int, int, int]] = []
    span_start = 0
    cur_req = int(req_cpu[0])
    for idx in range(1, rows):
        r = int(req_cpu[idx])
        if r != cur_req:
            spans.append((span_start, idx, cur_req))
            span_start = idx
            cur_req = r
    spans.append((span_start, rows, cur_req))

    for s_start, s_end, req_id in spans:
        norm_req = req_id + num_reqs if req_id < 0 else req_id
        s_len = s_end - s_start
        used_dense = False
        if 0 <= norm_req < num_reqs and s_len >= 16:
            req_seq_len = int(seq_lens_cpu[norm_req])
            if 0 < req_seq_len <= token_budget:
                # Verify via Pigeonhole check that compact_indices covers all causal tokens
                sub_pos = logical_positions[s_start:s_end].to(torch.int64)
                sub_ci = compact_indices[s_start:s_end]
                cur_vis = (sub_pos + 1).clamp(0, req_seq_len)
                t_toks = sub_ci[:, groups : groups + GBSA_RESIDUAL_TOKENS].to(torch.int64)
                v_tail = (t_toks >= 0) & (t_toks < req_seq_len)
                t_end = torch.where(v_tail, t_toks + 1, 0).max(dim=-1).values
                vis = torch.where(
                    v_tail.any(dim=-1),
                    t_end,
                    torch.div(cur_vis, GBSA_COMPRESS_RATIO, rounding_mode="floor") * GBSA_COMPRESS_RATIO,
                )
                exp_groups = torch.div(vis, GBSA_COMPRESS_RATIO, rounding_mode="floor")
                g_ids = sub_ci[:, :groups].to(torch.int64)
                act_groups = ((g_ids >= 0) & (g_ids < exp_groups.unsqueeze(1))).sum(dim=-1)
                if bool(((vis == cur_vis) & (act_groups == exp_groups)).all().item()):
                    res = _dense_causal_request_gqa(
                        query[s_start:s_end],
                        key_cache,
                        value_cache,
                        block_table[norm_req],
                        sub_pos,
                        req_seq_len,
                        scale,
                    )
                    output[s_start:s_end].copy_(res)
                    used_dense = True

        if not used_dense:
            for cs in range(s_start, s_end, _ATTN_SPARSE_Q_CHUNK):
                ce = min(cs + _ATTN_SPARSE_Q_CHUNK, s_end)
                if _try_ascendc_sparse_gqa(
                    query[cs:ce],
                    key_cache,
                    value_cache,
                    compact_indices[cs:ce],
                    block_table,
                    token_to_req[cs:ce],
                    logical_positions[cs:ce],
                    seq_lens,
                    output[cs:ce],
                    scale,
                ):
                    continue
                res = _sparse_gqa_chunk(
                    query[cs:ce],
                    key_cache,
                    value_cache,
                    compact_indices[cs:ce],
                    block_table,
                    token_to_req[cs:ce],
                    logical_positions[cs:ce],
                    seq_lens,
                    scale,
                )
                output[cs:ce].copy_(res)

    return output


def qsa_union_gbsa_attention_310p(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    request_index: int = 0,
    prepared: Any = None,
) -> torch.Tensor:
    del request_index, prepared
    return qsa_gbsa_attention_310p(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
    )


def qsa_union_gbsa_attention_batch_310p(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    query_starts: tuple[int, ...] = (),
    request_indices: tuple[int, ...] = (),
    prepared: Any = None,
) -> torch.Tensor:
    del query_starts, request_indices, prepared
    return qsa_gbsa_attention_310p(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
    )


def dispatch_qsa_attention_310p(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    request_plan: Any = None,
) -> torch.Tensor:
    del request_plan
    return qsa_gbsa_attention_310p(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
    )


# ---------------------------------------------------------------------------
# 7. Pre-import Triton module stubs & Post-import runtime patches
# ---------------------------------------------------------------------------

_STUBS_INSTALLED = False
_PATCHES_INSTALLED = False


def _ensure_parent_package(full_name: str) -> None:
    parts = full_name.split(".")
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            try:
                __import__(pkg_name)
            except Exception:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = []  # type: ignore[attr-defined]
                sys.modules[pkg_name] = pkg


def _qsa_w8a8_linear_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    import torch_npu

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


def _extract_or_quantize_w8a8_nd_310p(mod: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(w_i8_nd [out, in], scale_f32 [out])`` from an FP16 or W8A8 Linear module.

    Zeroes all temporary NPU buffers before returning them to ``NPUCachingAllocator``.
    """
    import torch_npu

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
            # runtime_opt_310p stores mod.weight = w_i8_nz.transpose(0, 1) -> shape [in, out].
            w_t = w.data.transpose(0, 1)
            w_nd = torch_npu.npu_format_cast(w_t, 2).contiguous()  # [out, in] ND INT8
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


def merge_qsa_qkv_indexer_w8a8_310p(attn_mod: Any) -> bool:
    """Merge ``qkv_proj`` + ``indexer.index_qk_proj`` into ONE W8A8 FRACTAL_NZ matmul (#24538).

    Eliminates duplicate ``hidden_states`` quantization/reads and 10 ``index_qk_proj``
    GEMM launches per decode/MTP step while freeing the original weight storage.
    """
    if getattr(attn_mod, "_qwen4_merged_qkv_idx_active", False):
        return False
    qkv_proj = getattr(attn_mod, "qkv_proj", None)
    indexer = getattr(attn_mod, "indexer", None)
    idx_proj = getattr(indexer, "index_qk_proj", None) if indexer is not None else None
    if qkv_proj is None or idx_proj is None:
        return False

    try:
        import torch_npu
        from vllm_ascend.utils import maybe_trans_nz
    except Exception:
        return False

    _register_qsa_rmsnorm_mrope_custom_op()

    pair_qkv = _extract_or_quantize_w8a8_nd_310p(qkv_proj)
    if pair_qkv is None:
        return False
    pair_idx = _extract_or_quantize_w8a8_nd_310p(idx_proj)
    if pair_idx is None:
        pair_qkv[0].zero_()
        del pair_qkv
        return False

    w_qkv_i8, s_qkv = pair_qkv
    w_idx_i8, s_idx = pair_idx
    qkv_out, in_qkv = int(w_qkv_i8.shape[0]), int(w_qkv_i8.shape[1])
    idx_out, in_idx = int(w_idx_i8.shape[0]), int(w_idx_i8.shape[1])
    if (
        in_qkv != in_idx
        or in_qkv <= 1
        or (in_qkv % 32) != 0
        or qkv_out <= 1
        or idx_out <= 1
        or (qkv_out % 16) != 0
        or (idx_out % 16) != 0
    ):
        w_qkv_i8.zero_()
        w_idx_i8.zero_()
        del w_qkv_i8, w_idx_i8
        return False

    with torch.no_grad():
        w_merged_i8 = torch.cat((w_qkv_i8, w_idx_i8), dim=0).contiguous()
        w_merged_nz = maybe_trans_nz(w_merged_i8)
        ok_nz = int(torch_npu.get_npu_format(w_merged_nz)) not in (0, 2)
        w_merged_nz_t = w_merged_nz.transpose(0, 1) if ok_nz else None
        s_merged = torch.cat((s_qkv, s_idx), dim=0).contiguous()

        # Zero ALL temporary NPU buffers before returning them to NPUCachingAllocator
        w_qkv_i8.zero_()
        w_idx_i8.zero_()
        if w_merged_i8 is not w_merged_nz:
            w_merged_i8.zero_()
        del w_qkv_i8, w_idx_i8, w_merged_i8

        if not ok_nz or w_merged_nz_t is None:
            return False

        old_tensors: list[torch.Tensor] = []
        for sub in (qkv_proj, idx_proj):
            for attr in ("weight", "weight_nz"):
                t = getattr(sub, attr, None)
                if isinstance(t, torch.Tensor) and t.device.type == "npu":
                    old_tensors.append(t.data)

        dev = w_merged_nz_t.device
        qkv_proj.weight = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.int8, device=dev), requires_grad=False)
        idx_proj.weight = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.int8, device=dev), requires_grad=False)
        for sub in (qkv_proj, idx_proj):
            if hasattr(sub, "weight_nz"):
                delattr(sub, "weight_nz")
        for t in old_tensors:
            try:
                t.zero_()
            except Exception:
                pass
        del old_tensors

    attn_mod.register_buffer("_qwen4_merged_qkv_idx_w", w_merged_nz_t, persistent=False)
    attn_mod.register_buffer("_qwen4_merged_qkv_idx_scale", s_merged, persistent=False)
    attn_mod._qwen4_merged_qkv_out_dim = qkv_out
    attn_mod._qwen4_merged_idx_out_dim = idx_out
    attn_mod._qwen4_merged_qkv_idx_active = True
    indexer._qwen4_preprojected_idx_dim = idx_out
    return True


def _apply_qsa_merged_proj_to_model(model: Any) -> int:
    if not _qsa_merge_proj_enabled():
        return 0
    merged_count = 0
    for _, module in model.named_modules():
        if hasattr(module, "qkv_proj") and hasattr(module, "indexer") and hasattr(module.indexer, "index_qk_proj"):
            if merge_qsa_qkv_indexer_w8a8_310p(module):
                merged_count += 1
    if merged_count > 0:
        torch.npu.empty_cache()
    return merged_count


def _register_qsa_rmsnorm_mrope_custom_op() -> None:
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return

    if not hasattr(getattr(torch.ops, "vllm", None), "qsa_310p_w8a8_linear"):
        def _w8a8_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
        ) -> torch.Tensor:
            del weight
            return x.new_empty((*x.shape[:-1], weight_scale.shape[0]))

        try:
            direct_register_custom_op(
                op_name="qsa_310p_w8a8_linear",
                op_func=_qsa_w8a8_linear_impl,
                fake_impl=_w8a8_fake,
                mutates_args=[],
                dispatch_key="PrivateUse1",
            )
        except Exception:
            pass

    if not hasattr(getattr(torch.ops, "vllm", None), "qsa_310p_gemma_rmsnorm"):
        def _rmsnorm_fake(
            tensor: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            del weight, eps
            return torch.empty_like(tensor)

        try:
            direct_register_custom_op(
                op_name="qsa_310p_gemma_rmsnorm",
                op_func=_qsa_gemma_rmsnorm_impl,
                fake_impl=_rmsnorm_fake,
                mutates_args=[],
                dispatch_key="PrivateUse1",
            )
        except Exception:
            pass

    if not hasattr(getattr(torch.ops, "vllm", None), "qsa_310p_split_qkv_norm_rope"):
        def _split_qkv_fake(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin: torch.Tensor,
            positions: torch.Tensor,
            num_q_heads: int,
            num_kv_heads: int,
            head_dim: int,
            rope_dim: int,
            q_eps: float,
            k_eps: float,
            mrope_section: list[int],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            del q_weight, k_weight, cos_sin, positions, rope_dim, q_eps, k_eps, mrope_section
            rows = qkv.shape[0]
            q_size = num_q_heads * head_dim
            kv_size = num_kv_heads * head_dim
            return (
                torch.empty((rows, q_size), dtype=qkv.dtype, device=qkv.device),
                torch.empty((rows, kv_size), dtype=qkv.dtype, device=qkv.device),
                torch.empty((rows, kv_size), dtype=qkv.dtype, device=qkv.device),
                torch.empty((rows, q_size), dtype=qkv.dtype, device=qkv.device),
            )

        try:
            direct_register_custom_op(
                op_name="qsa_310p_split_qkv_norm_rope",
                op_func=_qsa_split_qkv_norm_rope_impl,
                fake_impl=_split_qkv_fake,
                mutates_args=[],
                dispatch_key="PrivateUse1",
            )
        except Exception:
            pass

    if hasattr(getattr(torch.ops, "vllm", None), "triton_qsa_rmsnorm_mrope"):
        return

    def _fake(
        tensor: torch.Tensor,
        weight: torch.Tensor,
        cos_sin: torch.Tensor,
        eps: float,
        mrope_section: list[int],
        rope_dim: int,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del weight, cos_sin, eps, mrope_section, rope_dim, positions
        return torch.empty_like(tensor)

    try:
        direct_register_custom_op(
            op_name="triton_qsa_rmsnorm_mrope",
            op_func=qsa_rmsnorm_mrope_310p,
            fake_impl=_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )
    except Exception:
        pass


def install_qsa_triton_stubs() -> None:
    """Pre-install pure-torch replacement modules in ``sys.modules`` before
    ``vllm_ascend.models.qwen4_exp`` is imported (when ``HAS_TRITON=False``).
    """
    global _STUBS_INSTALLED
    if _STUBS_INSTALLED:
        return

    def _put_module(name: str, attrs: dict[str, Any]) -> None:
        _ensure_parent_package(name)
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            sys.modules[name] = mod
        for k, v in attrs.items():
            setattr(mod, k, v)

    _put_module(
        "vllm_ascend.ops.triton.qwen4_exp.qsa",
        {
            "can_fuse_qsa_compress_norm_store": can_fuse_qsa_compress_norm_store_310p,
            "pack_qsa_group_indices_npu": pack_qsa_group_indices_310p,
            "qsa_compress_groups_with_ratio": qsa_compress_groups_with_ratio_310p,
            "qsa_store_cache_rows": qsa_store_cache_rows_310p,
            "__all__": [
                "can_fuse_qsa_compress_norm_store",
                "pack_qsa_group_indices_npu",
                "qsa_compress_groups_with_ratio",
                "qsa_store_cache_rows",
            ],
        },
    )
    _put_module(
        "vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare",
        {
            "prepare_qsa_lightning_v2_inputs": prepare_qsa_lightning_v2_inputs_310p,
        },
    )
    _put_module(
        "vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation",
        {
            "prepare_qsa_gbsa_inputs": prepare_qsa_gbsa_inputs_310p,
        },
    )
    _put_module(
        "vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton",
        {
            "prepare_qsa_visible_lengths": prepare_qsa_visible_lengths_310p,
        },
    )
    _register_qsa_rmsnorm_mrope_custom_op()
    _put_module(
        "vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope",
        {
            "triton_qsa_rmsnorm_mrope": qsa_rmsnorm_mrope_310p,
        },
    )
    _STUBS_INSTALLED = True


def _add_fp16_to_dtype_list(cls_or_mod: Any, attr: str, extra: tuple[Any, ...]) -> None:
    cur = getattr(cls_or_mod, attr, None)
    if cur is None:
        return
    if isinstance(cur, tuple):
        updated = tuple(cur) + tuple(x for x in extra if x not in cur)
    else:
        updated = list(cur) + [x for x in extra if x not in cur]
    setattr(cls_or_mod, attr, updated)


def _patch_upstream_qsa_fp16() -> None:
    """Allow FP16 model & KV cache dtypes in upstream vLLM Qwen4Exp QSA."""
    try:
        import vllm.models.qwen4_exp.common.qsa_indexer as common_qsa_indexer
    except ImportError:
        return

    # 1. Common QSA indexer backend & Ascend C++ fused metadata builder
    _add_fp16_to_dtype_list(common_qsa_indexer.QSAIndexerBackend, "supported_dtypes", (torch.float16,))
    _add_fp16_to_dtype_list(
        common_qsa_indexer.QSAIndexerBackend,
        "supported_kv_cache_dtypes",
        ("float16", "fp16"),
    )
    _meta_ascendc_enabled = os.getenv("QWEN4_QSA_META_ASCENDC", "1") == "1"
    _fallback_build_qsa_metadata = common_qsa_indexer._build_qsa_metadata_torch

    def _build_qsa_metadata_310p(
        common_attn_metadata: Any,
        token_to_req_buffer: torch.Tensor,
        logical_positions_buffer: torch.Tensor,
        visible_blocks_buffer: torch.Tensor,
        slot_mapping_buffer: torch.Tensor,
        *,
        storage_block_size: int,
        compress_ratio: int,
        circular_buffer_size: int = 0,
        k_work_metadata_buffer: torch.Tensor | None = None,
        request_capacity: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _load_qsa_ascendc_lib() if (_meta_ascendc_enabled and not _is_torch_compiling()) else None
        if lib is not None and hasattr(lib, "launch_qsa_build_metadata_310p"):
            num_tokens = int(common_attn_metadata.num_actual_tokens)
            has_kw = k_work_metadata_buffer is not None and int(k_work_metadata_buffer.shape[0]) > 0
            if num_tokens == 0 and not has_kw:
                t2r = token_to_req_buffer[:0]
                lp = logical_positions_buffer[:0]
                vb = visible_blocks_buffer[:0]
                sm = (
                    common_attn_metadata.slot_mapping[:0]
                    if (circular_buffer_size == 0 and compress_ratio == 1)
                    else slot_mapping_buffer[:0]
                )
                return t2r, lp, vb, sm
            qsl = common_attn_metadata.query_start_loc
            seq_lens = common_attn_metadata.seq_lens
            bt = common_attn_metadata.block_table_tensor
            c_sm = common_attn_metadata.slot_mapping
            dev = qsl.device
            write_slot = 1 if (circular_buffer_size > 0 or compress_ratio != 1) else 0
            need_c_sm = bool(write_slot and circular_buffer_size == 0 and compress_ratio != 1)
            num_reqs = int(qsl.shape[0]) - 1
            qsl_cpu = common_attn_metadata.query_start_loc_cpu
            num_mapped = max(0, min(int(qsl_cpu[-1]) if qsl_cpu.numel() > 0 else 0, num_tokens))
            aligned_t32 = ((num_tokens + 7) // 8) * 8 if num_tokens > 0 else 0
            out_buf_cap = min(
                int(token_to_req_buffer.shape[0]),
                int(logical_positions_buffer.shape[0]),
                int(visible_blocks_buffer.shape[0]),
                int(slot_mapping_buffer.shape[0]) if write_slot else int(token_to_req_buffer.shape[0]),
            )
            max_k_work = int(k_work_metadata_buffer.shape[0]) if has_kw else 0
            kw_cap = 0
            kw_off_ok = True
            if has_kw:
                kw_off_ok = (int(k_work_metadata_buffer.storage_offset()) % 2) == 0
                kw_cap = (int(k_work_metadata_buffer.untyped_storage().nbytes()) // 8) - (
                    int(k_work_metadata_buffer.storage_offset()) // 2
                )
            aligned_w = ((max_k_work + 3) // 4) * 4 if has_kw else 0
            if (
                dev.type == "npu"
                and num_reqs >= 0
                and seq_lens.device == dev
                and bt.device == dev
                and token_to_req_buffer.device == dev
                and logical_positions_buffer.device == dev
                and visible_blocks_buffer.device == dev
                and (not write_slot or slot_mapping_buffer.device == dev)
                and qsl.dtype == torch.int32
                and seq_lens.dtype == torch.int32
                and bt.dtype == torch.int32
                and token_to_req_buffer.dtype == torch.int32
                and logical_positions_buffer.dtype == torch.int64
                and visible_blocks_buffer.dtype == torch.int32
                and (not write_slot or slot_mapping_buffer.dtype == torch.int64)
                and qsl.ndim == 1
                and qsl.is_contiguous()
                and seq_lens.ndim == 1
                and seq_lens.is_contiguous()
                and int(seq_lens.shape[0]) >= num_reqs
                and bt.ndim == 2
                and bt.stride(1) == 1
                and (bt.numel() == 0 or int(bt.shape[0]) >= num_reqs)
                and token_to_req_buffer.ndim == 1
                and token_to_req_buffer.is_contiguous()
                and logical_positions_buffer.ndim == 1
                and logical_positions_buffer.is_contiguous()
                and visible_blocks_buffer.ndim == 1
                and visible_blocks_buffer.is_contiguous()
                and (not write_slot or (slot_mapping_buffer.ndim == 1 and slot_mapping_buffer.is_contiguous()))
                and out_buf_cap >= aligned_t32
                and (num_tokens == 0 or _is_32b_aligned(token_to_req_buffer))
                and (num_tokens == 0 or _is_32b_aligned(logical_positions_buffer))
                and (num_tokens == 0 or _is_32b_aligned(visible_blocks_buffer))
                and (num_tokens == 0 or not write_slot or _is_32b_aligned(slot_mapping_buffer))
                and (
                    not need_c_sm
                    or (
                        c_sm.device == dev
                        and c_sm.dtype == torch.int64
                        and c_sm.ndim == 1
                        and c_sm.is_contiguous()
                        and int(c_sm.shape[0]) >= num_tokens
                    )
                )
                and (
                    not has_kw
                    or (
                        k_work_metadata_buffer.device == dev
                        and k_work_metadata_buffer.dtype == torch.int32
                        and k_work_metadata_buffer.ndim == 2
                        and int(k_work_metadata_buffer.shape[1]) == 2
                        and k_work_metadata_buffer.is_contiguous()
                        and kw_off_ok
                        and _is_32b_aligned(k_work_metadata_buffer)
                        and kw_cap >= aligned_w
                    )
                )
            ):
                c_sm_ptr = c_sm.data_ptr() if (need_c_sm and num_tokens > 0) else 0
                bt_valid = bt.numel() > 0 and int(bt.shape[0]) >= num_reqs and int(bt.shape[1]) > 0
                rc = lib.launch_qsa_build_metadata_310p(
                    _current_npu_stream_ptr(),
                    qsl.data_ptr() if num_reqs > 0 else 0,
                    seq_lens.data_ptr() if num_reqs > 0 else 0,
                    c_sm_ptr,
                    bt.data_ptr() if bt_valid else 0,
                    token_to_req_buffer.data_ptr() if num_tokens > 0 else 0,
                    logical_positions_buffer.data_ptr() if num_tokens > 0 else 0,
                    visible_blocks_buffer.data_ptr() if num_tokens > 0 else 0,
                    slot_mapping_buffer.data_ptr() if (write_slot and num_tokens > 0) else 0,
                    k_work_metadata_buffer.data_ptr() if has_kw else 0,
                    num_reqs,
                    num_mapped,
                    num_tokens,
                    out_buf_cap,
                    int(bt.stride(0)) if bt_valid else 0,
                    int(bt.shape[1]) if bt_valid else 0,
                    int(storage_block_size),
                    int(compress_ratio),
                    int(circular_buffer_size),
                    write_slot,
                    max_k_work,
                    kw_cap,
                )
                if rc == 0:
                    sm_out = (
                        slot_mapping_buffer[:num_tokens]
                        if write_slot
                        else common_attn_metadata.slot_mapping[:num_tokens]
                    )
                    return (
                        token_to_req_buffer[:num_tokens],
                        logical_positions_buffer[:num_tokens],
                        visible_blocks_buffer[:num_tokens],
                        sm_out,
                    )
        return _fallback_build_qsa_metadata(
            common_attn_metadata,
            token_to_req_buffer,
            logical_positions_buffer,
            visible_blocks_buffer,
            slot_mapping_buffer,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )

    if _meta_ascendc_enabled:
        common_qsa_indexer.build_qsa_metadata = _build_qsa_metadata_310p
        common_qsa_indexer._qwen4_310p_build_meta_fn = _build_qsa_metadata_310p
    else:
        common_qsa_indexer.build_qsa_metadata = _fallback_build_qsa_metadata
        common_qsa_indexer._qwen4_310p_build_meta_fn = None
    common_qsa_indexer.QSAIndexerMetadataBuilder.supports_draft_decode_metadata_update = False

    def _update_draft_decode_metadata_torch(self: Any, metadata: Any) -> None:
        if metadata.num_actual_tokens == 0:
            return
        num_tokens = metadata.num_actual_tokens
        token_to_req = metadata.token_to_req[:num_tokens]
        logical_positions = metadata.logical_positions[:num_tokens]
        req = token_to_req.long()
        query_lens = metadata.query_start_loc[1:] - metadata.query_start_loc[:-1]
        arange = torch.arange(num_tokens, device=metadata.query_start_loc.device)
        within_query = arange - metadata.query_start_loc.index_select(0, req)
        new_pos = (
            metadata.seq_lens.index_select(0, req).long()
            - query_lens.index_select(0, req).long()
            + within_query.long()
        )
        mapped = logical_positions >= 0
        idx = torch.arange(num_tokens, dtype=torch.long, device=logical_positions.device)
        metadata.logical_positions.index_copy_(0, idx, torch.where(mapped, new_pos, -1))
        row_seq_lens = metadata.seq_lens.index_select(0, req)
        vis_vals = (
            torch.minimum(
                torch.div(logical_positions + 1, self.compress_ratio, rounding_mode="floor"),
                torch.div(row_seq_lens, self.compress_ratio, rounding_mode="floor"),
            )
            .clamp_min_(0)
            .to(torch.int32)
        )
        metadata.visible_blocks.index_copy_(0, idx, vis_vals)
        if self.is_circular_buffer:
            common_qsa_indexer.circular_qsa_slot_mapping(
                metadata.block_table,
                token_to_req,
                logical_positions,
                self.kv_cache_spec.block_size,
                query_start_loc=metadata.query_start_loc,
                out=metadata.slot_mapping[:num_tokens],
            )
        elif self.compress_ratio != 1:
            slots = common_qsa_indexer.compressed_qsa_slot_mapping(
                metadata.block_table,
                token_to_req,
                logical_positions,
                self.storage_block_size,
                self.compress_ratio,
                out=metadata.slot_mapping[:num_tokens],
            )
            slots.masked_fill_(metadata.common_slot_mapping[:num_tokens] < 0, -1)

    common_qsa_indexer.QSAIndexerMetadataBuilder.update_draft_decode_metadata = _update_draft_decode_metadata_torch

    try:
        # Upstream amd.model and amd.qsa have a circular import; always import
        # amd.model before amd.qsa (mirroring vllm_ascend/models/qwen4_exp/qsa.py).
        import vllm.models.qwen4_exp.amd.model as _upstream_amd_model  # noqa: F401
        import vllm.models.qwen4_exp.amd.qsa_indexer as amd_qsa_indexer
        import vllm.models.qwen4_exp.amd.qsa as amd_qsa
    except ImportError:
        return

    # 2. Upstream AMD QSAIndexer: allow FP16 model & indexer caches, disable Triton RoPE/fused prepare
    amd_qsa_indexer.apply_qsa_rope = apply_qsa_rope_310p
    amd_qsa_indexer.apply_qsa_rmsnorm = apply_qsa_rmsnorm_310p
    orig_indexer_init = amd_qsa_indexer.QSAIndexer.__init__
    if not getattr(orig_indexer_init, "_qsa_310p_patched", False):
        def _indexer_init_310p(
            self: Any,
            *,
            vllm_config: Any,
            config: Any,
            layer_id: int,
            rotary_emb: torch.nn.Module,
            quant_config: Any = None,
            prefix: str = "",
        ) -> None:
            model_dtype = vllm_config.model_config.dtype
            if model_dtype != torch.float16:
                orig_indexer_init(
                    self,
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=layer_id,
                    rotary_emb=rotary_emb,
                    quant_config=quant_config,
                    prefix=prefix,
                )
                self.use_fused_pre_indexer = False
                return

            torch.nn.Module.__init__(self)
            if vllm_config.cache_config is None:
                raise ValueError("QSA requires a paged KV cache")
            self.layer_id = int(layer_id)
            self.index_n_heads = int(config.indexer_n_heads)
            self.index_kv_heads = int(config.indexer_kv_heads)
            self.index_head_dim = int(config.indexer_head_dim)
            self.token_topk = int(config.indexer_budget)
            self.compress_ratio = int(config.indexer_compress_ratio)
            self.rotary_emb = rotary_emb
            self.use_fused_pre_indexer = False
            self.prefix = prefix
            self.skip_topk = False

            from vllm.model_executor.layers.layernorm import GemmaRMSNorm
            from vllm.model_executor.layers.linear import ReplicatedLinear

            self.index_qk_proj = ReplicatedLinear(
                int(config.hidden_size),
                (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
            )
            self.q_layernorm = GemmaRMSNorm(
                self.index_head_dim,
                eps=float(getattr(config, "rms_norm_eps", 1e-6)),
            )
            self.k_layernorm = GemmaRMSNorm(
                self.index_head_dim,
                eps=float(getattr(config, "rms_norm_eps", 1e-6)),
            )

            cache_config = vllm_config.cache_config
            cache_prefix = f"{prefix}." if prefix else ""
            self.indexer_kv_dtype = "fp16"
            self.indexer_dtype = torch.float16
            self.raw_key_cache = amd_qsa_indexer.QSARawKeyCache(
                head_size=self.index_head_dim,
                dtype=torch.float16,
                cache_rope_positions=vllm_config.model_config.uses_mrope,
                prefix=f"{cache_prefix}raw_key_cache",
                cache_config=cache_config,
                compress_ratio=self.compress_ratio,
                vllm_config=vllm_config,
            )
            self.compressed_key_cache = amd_qsa_indexer.QSACompressedKeyCache(
                head_size=self.index_head_dim,
                dtype=torch.float16,
                compress_ratio=self.compress_ratio,
                prefix=f"{cache_prefix}compressed_key_cache",
                cache_config=cache_config,
                vllm_config=vllm_config,
            )

        _indexer_init_310p._qsa_310p_patched = True  # type: ignore[attr-defined]
        amd_qsa_indexer.QSAIndexer.__init__ = _indexer_init_310p  # type: ignore[method-assign]

    # 3. Upstream AMD QSA backend & attention: allow FP16 dtype & KV cache dtype
    _add_fp16_to_dtype_list(amd_qsa, "_QSA_CACHE_DTYPES", ("float16", "fp16"))
    _add_fp16_to_dtype_list(amd_qsa.Qwen4ExpQSABackend, "supported_dtypes", (torch.float16,))
    _add_fp16_to_dtype_list(
        amd_qsa.Qwen4ExpQSABackend,
        "supported_kv_cache_dtypes",
        ("float16", "fp16"),
    )

    orig_attn_init = amd_qsa.Qwen4ExpQSAAttention.__init__
    if not getattr(orig_attn_init, "_qsa_310p_patched", False):
        def _attn_init_310p(self: Any, *, vllm_config: Any, **kwargs: Any) -> None:
            model_config = vllm_config.model_config
            if model_config.dtype != torch.float16:
                orig_attn_init(self, vllm_config=vllm_config, **kwargs)
                self.use_fused_qsa_prepare = False
                return

            # Upstream checks `if model_config.dtype != torch.bfloat16: raise`.
            # Guard only around that check by wrapping with a proxy? No —
            # QKVParallelLinear & kv_cache_dtype_str_to_dtype also read
            # model_config.dtype, so we temporarily allow float16 by running
            # with a lightweight subclass or direct init that preserves float16.
            # Safest: patch model_config.dtype ONLY if needed? No, replicate the
            # compact upstream Qwen4ExpQSAAttention.__init__ cleanly for FP16!
            from vllm.distributed import get_tensor_model_parallel_world_size
            from vllm.model_executor.layers.attention.attention import set_default_quant_scales
            from vllm.model_executor.layers.layernorm import GemmaRMSNorm
            from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
            from vllm.model_executor.layers.rotary_embedding import get_rope
            from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
            from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
            from vllm.v1.attention.backend import AttentionType

            config = kwargs["config"]
            layer_id = kwargs["layer_id"]
            quant_config = kwargs.get("quant_config", None)
            reduce_results = kwargs.get("reduce_results", True)
            prefix = kwargs.get("prefix", "")

            torch.nn.Module.__init__(self)
            cache_config = vllm_config.cache_config
            if cache_config is None:
                raise ValueError("Qwen4Exp QSA requires a paged KV cache")
            cache_dtype = amd_qsa.qsa_kv_cache_dtype(cache_config, prefix)

            self.config = config
            self.hidden_size = int(config.hidden_size)
            tp_size = get_tensor_model_parallel_world_size()
            self.total_num_heads = int(config.num_attention_heads)
            if self.total_num_heads % tp_size:
                raise ValueError("QSA attention heads must be divisible by TP size")
            self.num_heads = self.total_num_heads // tp_size
            self.total_num_kv_heads = int(config.num_key_value_heads)
            if self.total_num_kv_heads >= tp_size:
                if self.total_num_kv_heads % tp_size:
                    raise ValueError("QSA KV heads must be divisible by TP size")
            elif tp_size % self.total_num_kv_heads:
                raise ValueError("TP size must be divisible by replicated QSA KV heads")
            self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
            self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim
            self.scaling = self.head_dim**-0.5
            self.attn_output_gate = True

            without_fp4 = getattr(amd_qsa.model, "without_modelopt_fp4", lambda qc: qc)
            self.qkv_proj = QKVParallelLinear(
                self.hidden_size,
                self.head_dim,
                self.total_num_heads * (1 + self.attn_output_gate),
                self.total_num_kv_heads,
                bias=False,
                quant_config=without_fp4(quant_config),
                prefix=f"{prefix}.qkv_proj",
            )
            self.o_proj = RowParallelLinear(
                self.total_num_heads * self.head_dim,
                self.hidden_size,
                bias=False,
                reduce_results=reduce_results,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
            self.rotary_emb = get_rope(
                head_size=self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=config.rope_parameters,
                mrope_positions_factor=mrope_positions_factor(vllm_config),
            )
            self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.use_fused_qk_norm_rope_gate = False

            self.layer_name = f"{prefix}.attn"
            self.attn_type = AttentionType.DECODER
            self.kv_cache_dtype = cache_dtype
            self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(self.kv_cache_dtype, model_config)
            self.kv_sharing_target_layer_name = None
            self.kv_cache = torch.tensor([])
            set_default_quant_scales(self, register_buffer=True)

            self.attn_backend = amd_qsa.Qwen4ExpQSABackend
            self.impl = amd_qsa.Qwen4ExpQSAImpl(
                self.num_heads,
                self.head_dim,
                self.scaling,
                self.num_kv_heads,
                self.kv_cache_dtype,
            )
            self.indexer = amd_qsa.QSAIndexer(
                vllm_config=vllm_config,
                config=config,
                layer_id=layer_id,
                rotary_emb=self.rotary_emb,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer",
            )
            self.use_fused_qsa_prepare = False
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.register_buffer(
                "topk_indices_buffer",
                torch.empty(max_tokens, self.indexer.output_width, dtype=torch.int32),
                persistent=False,
            )
            static_context = vllm_config.compilation_config.static_forward_context
            if self.layer_name in static_context:
                raise ValueError(f"Duplicate layer name: {self.layer_name}")
            static_context[self.layer_name] = self

        _attn_init_310p._qsa_310p_patched = True  # type: ignore[attr-defined]
        amd_qsa.Qwen4ExpQSAAttention.__init__ = _attn_init_310p  # type: ignore[method-assign]


def _patch_vllm_ascend_qsa() -> None:
    """Replace 910B LightningIndexerV2, GBSA, Union-GBSA, and Triton calls in ``vllm_ascend``."""
    try:
        import vllm_ascend.models.qwen4_exp.lightning_indexer as li_mod
        import vllm_ascend.models.qwen4_exp.gbsa as gbsa_mod
        import vllm_ascend.models.qwen4_exp.gbsa_union as union_mod
        import vllm_ascend.models.qwen4_exp.attention_dispatch as disp_mod
        import vllm_ascend.models.qwen4_exp.qsa as ascend_qsa
    except ImportError:
        return

    li_mod.qsa_select_paged_tokens_lightning_v2 = qsa_select_paged_tokens_310p
    gbsa_mod.qsa_gbsa_attention = qsa_gbsa_attention_310p
    union_mod.qsa_union_gbsa_attention = qsa_union_gbsa_attention_310p
    union_mod.qsa_union_gbsa_attention_batch = qsa_union_gbsa_attention_batch_310p
    disp_mod.qsa_gbsa_attention = qsa_gbsa_attention_310p
    disp_mod.qsa_union_gbsa_attention = qsa_union_gbsa_attention_310p
    disp_mod.qsa_union_gbsa_attention_batch = qsa_union_gbsa_attention_batch_310p
    disp_mod.dispatch_qsa_attention = dispatch_qsa_attention_310p

    ascend_qsa.apply_qsa_rope = apply_qsa_rope_310p
    # Inside vLLM runtime, BlockPool permanently reserves block 0 as null_block,
    # so invalid -1 slots safely clamp to (0, 0) with 4x fewer kernels/step.
    def _do_kv_cache_update_310p(
        self: Any,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        slot_mapping: torch.Tensor,
    ) -> None:
        del self, layer
        key_cache, value_cache = kv_cache
        slots = slot_mapping.reshape(-1)
        num_updates = min(slots.shape[0], key.shape[0])
        if num_updates == 0:
            return
        num_blocks, page_size = key_cache.shape[0], key_cache.shape[1]
        k_rows = key[:num_updates]
        v_rows = value[:num_updates]
        if k_rows.dtype != key_cache.dtype:
            k_rows = k_rows.to(key_cache.dtype)
        if v_rows.dtype != value_cache.dtype:
            v_rows = v_rows.to(value_cache.dtype)

        lib = _load_qsa_ascendc_lib()
        row_width = key_cache.shape[2] * key_cache.shape[3]
        inner_ok = (
            key_cache.stride(3) == 1
            and value_cache.stride(3) == 1
            and (key_cache.shape[2] == 1 or (key_cache.stride(2) == key_cache.shape[3] and value_cache.stride(2) == value_cache.shape[3]))
        )
        if (
            lib is not None
            and not _is_torch_compiling()
            and key_cache.device.type == "npu"
            and key_cache.dtype == torch.float16
            and value_cache.dtype == torch.float16
            and inner_ok
            and row_width % 16 == 0
        ):
            slots_i64 = slots[:num_updates].to(torch.int64).contiguous()
            k_c = k_rows.reshape(num_updates, row_width).contiguous()
            v_c = v_rows.reshape(num_updates, row_width).contiguous()
            lib.launch_qsa_store_kv_fp16(
                _current_npu_stream_ptr(),
                key_cache.data_ptr(),
                value_cache.data_ptr(),
                slots_i64.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                num_updates,
                num_blocks,
                page_size,
                row_width,
                key_cache.stride(0),
                key_cache.stride(1),
                value_cache.stride(0),
                value_cache.stride(1),
            )
            return

        safe_slots = slots[:num_updates].clamp(0, num_blocks * page_size - 1).long()
        k_view = _try_flat_token_2d_view(key_cache)
        v_view = _try_flat_token_2d_view(value_cache)
        if k_view is not None and v_view is not None:
            k_flat, k_stride = k_view
            v_flat, v_stride = v_view
            row_width = key_cache.shape[2] * key_cache.shape[3]
            if k_stride == page_size:
                k_idx = safe_slots
            else:
                safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
                safe_tokens = safe_slots.remainder(page_size)
                k_idx = safe_blocks * k_stride + safe_tokens
            if v_stride == k_stride:
                v_idx = k_idx
            elif v_stride == page_size:
                v_idx = safe_slots
            else:
                safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
                safe_tokens = safe_slots.remainder(page_size)
                v_idx = safe_blocks * v_stride + safe_tokens
            k_flat.index_copy_(0, k_idx, k_rows.reshape(num_updates, row_width))
            v_flat.index_copy_(0, v_idx, v_rows.reshape(num_updates, row_width))
            return
        safe_blocks = torch.div(safe_slots, page_size, rounding_mode="floor")
        safe_tokens = safe_slots.remainder(page_size)
        key_cache[safe_blocks, safe_tokens] = k_rows
        value_cache[safe_blocks, safe_tokens] = v_rows

    ascend_qsa.qsa_store_cache_rows = qsa_store_cache_rows_vllm_310p
    ascend_qsa._store_qsa_cache_rows = qsa_store_cache_rows_vllm_310p
    ascend_qsa.AscendQSAImpl.do_kv_cache_update = _do_kv_cache_update_310p
    ascend_qsa.qsa_compress_groups_with_ratio = qsa_compress_groups_with_ratio_310p
    ascend_qsa.can_fuse_qsa_compress_norm_store = can_fuse_qsa_compress_norm_store_310p
    ascend_qsa.qsa_select_paged_tokens_lightning_v2 = qsa_select_paged_tokens_310p
    ascend_qsa.qsa_gbsa_attention = qsa_gbsa_attention_310p
    ascend_qsa.dispatch_qsa_attention = dispatch_qsa_attention_310p

    # Re-bind upstream_indexer globals because importing ascend_qsa overrides them.
    try:
        import vllm.models.qwen4_exp.common.qsa_indexer as common_qsa_indexer
        import vllm.models.qwen4_exp.amd.qsa_indexer as amd_qsa_indexer

        amd_qsa_indexer.apply_qsa_rope = apply_qsa_rope_310p
        amd_qsa_indexer.apply_qsa_rmsnorm = apply_qsa_rmsnorm_310p
        meta_fn = getattr(common_qsa_indexer, "_qwen4_310p_build_meta_fn", None)
        if callable(meta_fn):
            common_qsa_indexer.build_qsa_metadata = meta_fn
            print("[qsa_310p] Bound Ascend C++ launch_qsa_build_metadata_310p on common_qsa_indexer.build_qsa_metadata", flush=True)
        else:
            print("[qsa_310p] QWEN4_QSA_META_ASCENDC=0: using PyTorch _build_qsa_metadata_torch", flush=True)
    except ImportError:
        pass

    _add_fp16_to_dtype_list(ascend_qsa.AscendQSABackend, "supported_dtypes", (torch.float16,))
    _add_fp16_to_dtype_list(
        ascend_qsa.AscendQSABackend,
        "supported_kv_cache_dtypes",
        ("float16", "fp16"),
    )

    # Pre-load native Ascend C++ library once outside torch.compile so traced
    # methods only check a plain bool constant (never calling os.path / ctypes).
    _has_qsa_ascendc_lib = _load_qsa_ascendc_lib() is not None

    # Enable FP16 Ascend C++ fused norm+RoPE & compress+norm+store in AscendQSAIndexer
    # when libqsa_ascendc_310p.so is loaded (never enters BF16 Triton path).
    def _indexer_fused_norm_rope_eligible_310p(
        self: Any,
        tensor: torch.Tensor,
        positions: torch.Tensor,
        compressed_cache: torch.Tensor | None = None,
    ) -> bool:
        if not _has_qsa_ascendc_lib or tensor.device.type != "npu" or tensor.dtype != torch.float16:
            return False
        if compressed_cache is not None:
            if not can_fuse_qsa_compress_norm_store_310p(tensor, self.k_layernorm.weight, compressed_cache):
                return False
        elif tensor.ndim != 3 or tensor.shape[-1] != _FUSED_INDEX_HEAD_DIM:
            return False
        return bool(
            self.index_head_dim == _FUSED_INDEX_HEAD_DIM
            and getattr(self.rotary_emb, "rotary_dim", None) == _FUSED_ROPE_DIM
            and getattr(self.rotary_emb, "is_neox_style", False)
            and (
                positions.ndim == 1
                or (
                    positions.ndim == 2
                    and positions.shape[0] == 3
                    and getattr(self.rotary_emb, "mrope_interleaved", False)
                    and list(getattr(self.rotary_emb, "mrope_section", None) or ()) == [11, 11, 10]
                )
            )
        )

    ascend_qsa.AscendQSAIndexer._fused_norm_rope_eligible = _indexer_fused_norm_rope_eligible_310p
    ascend_qsa.AscendQwen4ExpQSAAttention._main_fused_norm_rope_eligible = lambda self, *a, **kw: False

    # Safe Triton-free _project_qkv_gate on 310P3 (uses single-launch Ascend C++ kernel
    # for FP16 NeoX 1D/3D MRoPE + gate split, with clean PyTorch fallback).
    def _project_qkv_gate_310p(
        self: Any,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        rotary_dim = int(getattr(self.rotary_emb, "rotary_dim", 0))
        is_neox = bool(getattr(self.rotary_emb, "is_neox_style", False))
        mrope_sec = list(getattr(self.rotary_emb, "mrope_section", None) or ())
        is_mrope = positions.ndim == 2
        if (
            self.attn_output_gate
            and qkv.device.type == "npu"
            and qkv.dtype == torch.float16
            and qkv.ndim == 2
            and is_neox
            and self.head_dim % 16 == 0
            and rotary_dim % 32 == 0
            and rotary_dim <= self.head_dim
            and (not is_mrope or (getattr(self.rotary_emb, "mrope_interleaved", False) and len(mrope_sec) == 3))
            and _has_qsa_ascendc_lib
        ):
            cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)  # noqa: SLF001
            q_eps = float(getattr(self.q_norm, "variance_epsilon", 1e-6))
            k_eps = float(getattr(self.k_norm, "variance_epsilon", 1e-6))
            sec_arg = mrope_sec if is_mrope else []
            if _is_torch_compiling():
                op = getattr(getattr(torch.ops, "vllm", None), "qsa_310p_split_qkv_norm_rope", None)
                if op is not None:
                    return op(
                        qkv,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cache,
                        positions,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        rotary_dim,
                        q_eps,
                        k_eps,
                        sec_arg,
                    )
            return _qsa_split_qkv_norm_rope_impl(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                cache,
                positions,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                rotary_dim,
                q_eps,
                k_eps,
                sec_arg,
            )

        if self.attn_output_gate:
            q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(-1, self.num_heads, self.head_dim)
            gate = gate.reshape(*orig_shape, -1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(-1, self.num_heads, self.head_dim)
            gate = None

        k = k.view(-1, self.num_kv_heads, self.head_dim)
        # Fused hardware npu_rms_norm (FP32 internal variance) with cached weight + 1
        q = apply_qsa_rmsnorm_310p(self.q_norm, q)
        k = apply_qsa_rmsnorm_310p(self.k_norm, k)

        q = apply_qsa_rope_310p(self.rotary_emb, positions, q).reshape(-1, self.q_size)
        k = apply_qsa_rope_310p(self.rotary_emb, positions, k).reshape(-1, self.kv_size)
        return q, k, v, gate

    ascend_qsa.AscendQwen4ExpQSAAttention._project_qkv_gate = _project_qkv_gate_310p

    # Merged W8A8 qkv_proj + indexer.index_qk_proj forward + preprojected project_qk (#24538)
    orig_qsa_forward = ascend_qsa.AscendQwen4ExpQSAAttention.forward
    if not getattr(orig_qsa_forward, "_qsa_310p_merged_proj_patched", False):
        from vllm.models.qwen4_exp.amd import qsa as amd_qsa
        from vllm.platforms import current_platform

        _encode_layer_name = amd_qsa._encode_layer_name

        def _qsa_forward_merged_310p(
            self: Any,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            if (
                getattr(self, "_qwen4_merged_qkv_idx_active", False)
                and not self.use_fused_qsa_prepare
            ):
                op_lin = getattr(getattr(torch.ops, "vllm", None), "qsa_310p_w8a8_linear", None)
                if op_lin is not None:
                    merged = op_lin(hidden_states, self._qwen4_merged_qkv_idx_w, self._qwen4_merged_qkv_idx_scale)
                else:
                    merged = _qsa_w8a8_linear_impl(
                        hidden_states, self._qwen4_merged_qkv_idx_w, self._qwen4_merged_qkv_idx_scale
                    )
                qkv_out = int(self._qwen4_merged_qkv_out_dim)
                qkv = merged[:, :qkv_out]
                idx_qk = merged[:, qkv_out:]
                num_tokens = hidden_states.shape[0]
                encoded_layer_name = _encode_layer_name(self.layer_name)
                q, k, v, gate = self._project_qkv_gate(qkv, positions)
                query = q.view(num_tokens, self.num_heads, self.head_dim)
                key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
                value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
                attn_output = torch.empty_like(query)
                if current_platform.opaque_attention_op():
                    torch.ops.vllm.qwen4_exp_qsa_with_output(
                        idx_qk,
                        positions,
                        query,
                        key,
                        value,
                        attn_output,
                        encoded_layer_name,
                    )
                else:
                    amd_qsa.qwen4_exp_qsa_with_output(
                        idx_qk,
                        positions,
                        query,
                        key,
                        value,
                        attn_output,
                        encoded_layer_name,
                    )
                flat_output = attn_output.view(num_tokens, -1)
                if gate is not None:
                    flat_output = flat_output * torch.sigmoid(gate)
                output, _ = self.o_proj(flat_output)
                return output
            return orig_qsa_forward(self, positions, hidden_states)

        _qsa_forward_merged_310p._qsa_310p_merged_proj_patched = True  # type: ignore[attr-defined]
        ascend_qsa.AscendQwen4ExpQSAAttention.forward = _qsa_forward_merged_310p

    orig_project_qk = ascend_qsa.AscendQSAIndexer.project_qk
    if not getattr(orig_project_qk, "_qsa_310p_merged_proj_patched", False):
        def _indexer_project_qk_310p(
            self: Any,
            hidden_states: torch.Tensor,
            positions: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            pre_dim = int(getattr(self, "_qwen4_preprojected_idx_dim", 0))
            if pre_dim > 0 and hidden_states.shape[-1] == pre_dim:
                qk = hidden_states
                q_width = self.index_n_heads * self.index_head_dim
                q_raw = qk[:, :q_width]
                token_k = qk[:, q_width:]
                q = q_raw.view(-1, self.index_n_heads, self.index_head_dim)
                if self._fused_norm_rope_eligible(q, positions):
                    q = self._fused_norm_rope(q, self.q_layernorm, positions)
                else:
                    q = apply_qsa_rmsnorm_310p(self.q_layernorm, q)
                    q = apply_qsa_rope_310p(self.rotary_emb, positions, q)
                return q, token_k.view(-1, 1, self.index_head_dim)
            return orig_project_qk(self, hidden_states, positions)

        _indexer_project_qk_310p._qsa_310p_merged_proj_patched = True  # type: ignore[attr-defined]
        ascend_qsa.AscendQSAIndexer.project_qk = _indexer_project_qk_310p

    # Hook AscendQwen4ExpModel.process_weights_after_loading for load-time QSA merge (#24538)
    def _patch_model_qsa_merge(model_mod: types.ModuleType) -> None:
        if not _qsa_merge_proj_enabled():
            return
        for cls_name in ("AscendQwen4ExpModel", "AscendQwen4ExpForConditionalGeneration", "AscendQwen4ExpForCausalLM"):
            cls = getattr(model_mod, cls_name, None)
            if cls is None or getattr(cls, "_qwen4_310p_qsa_merge_patched", False):
                continue
            orig_proc = getattr(cls, "process_weights_after_loading", None)

            def _make_qsa_hook(orig):
                def _proc_qsa_merge(self, *args, **kwargs):
                    res = orig(self, *args, **kwargs) if callable(orig) else None
                    n = _apply_qsa_merged_proj_to_model(self)
                    if n > 0:
                        print(
                            f"[qsa_310p] Merged qkv_proj + index_qk_proj into W8A8 FRACTAL_NZ on "
                            f"{n} QSA layers ({type(self).__name__}).",
                            flush=True,
                        )
                    return res

                return _proc_qsa_merge

            cls.process_weights_after_loading = _make_qsa_hook(orig_proc)
            cls._qwen4_310p_qsa_merge_patched = True

    model_mod = sys.modules.get("vllm_ascend.models.qwen4_exp.model")
    if model_mod is not None:
        _patch_model_qsa_merge(model_mod)
    else:
        try:
            from qwen4.patches.register_qwen4_310p import _on_module_imported
        except ImportError:
            try:
                from register_qwen4_310p import _on_module_imported  # type: ignore[no-redef]
            except ImportError:
                _on_module_imported = None  # type: ignore[assignment]
        if _on_module_imported is not None:
            _on_module_imported("vllm_ascend.models.qwen4_exp.model", _patch_model_qsa_merge)

    # Skip building 910B Union-GBSA plans on 310P3 (our qsa_gbsa_attention_310p
    # handles prefill, decode, and mixed batches natively).
    orig_builder_build = ascend_qsa.AscendQSAMetadataBuilder.build
    if not getattr(orig_builder_build, "_qsa_310p_patched", False):
        def _builder_build_310p(
            self: Any,
            common_prefix_len: int,
            common_attn_metadata: Any,
            fast_build: bool = False,
            *,
            for_capture: bool = False,
        ) -> Any:
            return orig_builder_build(
                self,
                common_prefix_len,
                common_attn_metadata,
                fast_build=fast_build,
                for_capture=True,
            )

        _builder_build_310p._qsa_310p_patched = True  # type: ignore[attr-defined]
        ascend_qsa.AscendQSAMetadataBuilder.build = _builder_build_310p

    ascend_qsa.AscendQSAMetadataBuilder.prepare_step_metadata = lambda self, *a, **kw: None


def install_qsa_310p_patches() -> None:
    """Install all Ascend 310P3 QSA stubs and runtime patches (idempotent)."""
    global _PATCHES_INSTALLED
    install_qsa_triton_stubs()
    if _PATCHES_INSTALLED:
        return
    _patch_upstream_qsa_fp16()
    _patch_vllm_ascend_qsa()
    _PATCHES_INSTALLED = True


__all__ = [
    "GBSA_COMPRESS_RATIO",
    "GBSA_PAGE_SIZE",
    "GBSA_RESIDUAL_TOKENS",
    "apply_qsa_rmsnorm_310p",
    "apply_qsa_rope_310p",
    "can_fuse_qsa_compress_norm_store_310p",
    "dispatch_qsa_attention_310p",
    "install_qsa_310p_patches",
    "install_qsa_triton_stubs",
    "merge_qsa_qkv_indexer_w8a8_310p",
    "pack_qsa_group_indices_310p",
    "prepare_qsa_gbsa_inputs_310p",
    "prepare_qsa_lightning_v2_inputs_310p",
    "prepare_qsa_visible_lengths_310p",
    "qsa_compress_groups_with_ratio_310p",
    "qsa_gbsa_attention_310p",
    "qsa_rmsnorm_mrope_310p",
    "qsa_select_paged_tokens_310p",
    "qsa_store_cache_rows_310p",
    "qsa_store_cache_rows_vllm_310p",
    "qsa_union_gbsa_attention_310p",
    "qsa_union_gbsa_attention_batch_310p",
]
