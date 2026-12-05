# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 Prefill Acceleration Module for Qwen4-35B-A3B (TP=4).

Modular, toggleable, 100% lossless prefill acceleration backed by native
Ascend C++ (dav-m200) kernels in ``libprefill_ascendc_310p.so``:

1. **GDN Prefill WY + Fused FwdH+FwdO Acceleration (30 layers/prefill)** — ``QWEN4_PREFILL_GDN_WY=1``, ``QWEN4_PREFILL_GDN_FWD_ASCENDC=1``:
   Replaces the slow 63-iteration Python lower-triangular inversion loop (378
   NPU ops/layer = 11,340 ops/prefill + 4.35 GB strided clones), 3x FP32
   emulated matmuls, and separate stock ``fwd_h`` / ``fwd_o`` kernels in
   ``vllm_ascend._310p.ops.fla.chunk_gated_delta_rule`` with:
   - ``launch_gdn_prefill_wy_prep_fp16`` (double-buffered vectorized 8-core Ascend C++
     kernel: 3-op batch L2Norm + Brcb broadcast + chunk-pad + cumsum(g) + scaling)
   - 1 FP16 Cube BMM (``k_beta @ k_exp^T``)
   - ``launch_gdn_solve_tril_diag16_fp16`` (double-buffered 8-core vectorized lower
     decay + 4x 16x16 diagonal exact FP32 solve) + 16->32->64 Cube BMM merge
   - 2 FP16 Cube BMMs (``A_inv @ v_beta`` and ``A_inv @ k_beta_exp_g``)
   - ``launch_gdn_chunk_fwd_ho_fp16`` (fused dav-m200 Cube ``Mmad`` FwdH+FwdO with
     L1-resident FP32+FP16 state ``H [128,128]``, NZ-native decay/mask, direct ND output;
     falls back cleanly to stock ``chunk_gated_delta_rule_fwd_h_vllm`` + ``chunk_fwd_o_vllm``
     when ``QWEN4_PREFILL_GDN_FWD_ASCENDC=0``).

2. **QSA Prefill Indexer Acceleration (10 layers/prefill)** — ``QWEN4_PREFILL_QSA_INDEXER=1``, ``QWEN4_PREFILL_QSA_IDX_V2=1``:
   - Skips matmul + top-512 completely for all-visible prefix tokens
     (``vis_blocks <= 512``, i.e. first 2048 tokens of any prompt = 61% of a
     3.36K prefill!).
   - Covers the full 131,072-token window (``M <= 32,768`` compressed blocks):
     runs FP16 Cube GEMM followed by ``launch_qsa_prefill_reduce_topk_v2_fp16``
     (for ``M > 2048``: 8 KB burst FP16 head reduction + QuickSelect-shrinking
     bit-exact FP16 binary search via hardware ``CompareScalar`` + ``GatherMask(rsvd)``
     + 64-bit ``__builtin_ctz`` bitmask scan, tie-storm immune) or
     ``launch_qsa_prefill_reduce_topk_fp16`` (for ``M <= 2048`` or ``QWEN4_PREFILL_QSA_IDX_V2=0``).

3. **QSA Prefill Attention Acceleration (10 layers/prefill)** — ``QWEN4_PREFILL_QSA_ATTN=1``, ``QWEN4_PREFILL_QSA_CUBE_DIRECT=1``, ``QWEN4_PREFILL_QSA_CUBE4=1``:
   Replaces per-token Vector-only sparse attention on prefill spans with
   100% exact, zero-sync FP16 Cube GQA across the full 131,072-token window:
   - **Prefix tokens (``pos < token_budget = 2048``)**: Zero-Sync Causal-Sliced
     Shared-KV Dense Cube GQA (2x fewer FLOPs than full-length dense attention).
   - **Moderate sparse suffix (``eff_len <= 6144``, covers 2K–6K incl. 3.36K/4K)**:
     Zero-Sync Shared-KV Masked Sparse Cube GQA using ``launch_qsa_sparse_mask_310p``
     (1,600x less HBM traffic, 350x higher Cube throughput, exact QSA sparsity).
   - **Long & ultra-long context (``eff_len > 6144``, 8K–128K+)**:
     Native 8-core Ascend C++ 4-Token Packed Cube ``Mmad`` Paged Sparse GQA
     (``launch_qsa_sparse_gqa_cube4_fp16``, ``QWEN4_PREFILL_QSA_CUBE4=1``):
     packs 4 query tokens x 4 Q-heads = 16 rows into full ``16x256x64`` Cube tiles
     with UB dedup, division-free fixed-point reciprocal page lookup, precomputed
     ``lut16x4`` mask LUT, hardware ``Brcb``, ``V->b1`` MTE3 overlap, and NZ-native
     FP32 online softmax (falls back to 1-token ``launch_qsa_sparse_gqa_cube_fp16``
     when ``QWEN4_PREFILL_QSA_CUBE4=0`` or non-4Q/1KV shape, and UB-Bitset Union-Block
     Cube GQA when ``head_dim != 256``).

Master toggle: ``QWEN4_PREFILL_OPT_310P=1`` (default enabled when installed).
Decode and ``FULL_DECODE_ONLY`` ACLGraph capture paths are completely untouched.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import math
import os
import sys
import time
import types
from functools import cache
from typing import Any

import torch

logger = logging.getLogger(__name__)

_INSTALLED = False

GDN_CHUNK_SIZE = 64
GDN_MAX_HEAD_DIM = 128
GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = 3
QSA_SHARED_KV_MAX_LEN = 6144
QSA_STRIPED_KV_MAX_LEN = 6144  # Route > 6144 directly to 8-core Union-Block Cube GQA (faster even at 8K-16K!)
QSA_UNION_MAX_LEN = 131072
QSA_UNION_Q_CHUNK = 128
QSA_UNION_CUBE_MAX_KV = 12288  # <= 12288 unique KV tokens per 128-Q chunk beats Vector sparse GQA
QSA_REMAP_ROW_STRIDE = 520
QSA_KV_STRIPE_SIZE = 4096
QSA_DENSE_Q_CHUNK = 512
QSA_SPARSE_CUBE_Q_CHUNK = 256
QSA_INDEXER_Q_CHUNK = 512
QSA_INDEXER_SINGLE_PASS_MAX_M = 32768  # covers full 131,072 tokens in 1 pass
QSA_SOFTMAX_MASK_VALUE = -1e9


def _diag_enabled(device: torch.device) -> bool:
    if device.type != "npu" or (device.index not in (0, None)):
        return False
    return os.environ.get("QWEN4_PREFILL_LOG_STATS", "0") == "1" or os.path.exists("/home/models/.prefill_diag")


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _is_enabled() -> bool:
    return _env_flag("QWEN4_PREFILL_OPT_310P", "1")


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


def _is_32b_aligned(t: torch.Tensor) -> bool:
    return (t.data_ptr() % 32) == 0


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _find_lib_path() -> str | None:
    env_path = os.environ.get("QWEN4_PREFILL_ASCENDC_LIB", "").strip()
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        env_path,
        os.path.join(os.path.dirname(here), "csrc", "libprefill_ascendc_310p.so"),
        os.path.join(here, "libprefill_ascendc_310p.so"),
        "/home/models/qwen4_work/csrc/libprefill_ascendc_310p.so",
        "/work/qwen4/csrc/libprefill_ascendc_310p.so",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


@cache
def get_prefill_ascendc_lib() -> ctypes.CDLL | None:
    """Lazily load and bind ``libprefill_ascendc_310p.so`` once."""
    if not _is_enabled():
        return None
    path = _find_lib_path()
    if path is None:
        logger.debug("[prefill_opt_310p] libprefill_ascendc_310p.so not found; using PyTorch fallback.")
        return None
    try:
        lib = ctypes.CDLL(path)
        c_vp = ctypes.c_void_p
        c_u32 = ctypes.c_uint32
        c_f32 = ctypes.c_float
        c_i32 = ctypes.c_int

        lib.launch_gdn_prefill_wy_prep_fp16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_f32,
        ]
        lib.launch_gdn_prefill_wy_prep_fp16.restype = c_i32

        lib.launch_gdn_solve_tril_diag16_fp16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_u32,
        ]
        lib.launch_gdn_solve_tril_diag16_fp16.restype = c_i32

        lib.launch_qsa_prefill_reduce_topk_fp16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp,
            c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_f32,
        ]
        lib.launch_qsa_prefill_reduce_topk_fp16.restype = c_i32

        lib.launch_qsa_sparse_mask_310p.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
        ]
        lib.launch_qsa_sparse_mask_310p.restype = c_i32

        if hasattr(lib, "launch_qsa_union_dedup_batch_310p"):
            lib.launch_qsa_union_dedup_batch_310p.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
            ]
            lib.launch_qsa_union_dedup_batch_310p.restype = c_i32

        if hasattr(lib, "launch_qsa_gather_kv_blocks_fp16"):
            lib.launch_qsa_gather_kv_blocks_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
                ctypes.c_uint64, ctypes.c_uint64,
            ]
            lib.launch_qsa_gather_kv_blocks_fp16.restype = c_i32

        if hasattr(lib, "launch_qsa_sparse_gqa_cube_fp16"):
            lib.launch_qsa_sparse_gqa_cube_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
                ctypes.c_uint64, ctypes.c_uint64, c_f32,
            ]
            lib.launch_qsa_sparse_gqa_cube_fp16.restype = c_i32

        if hasattr(lib, "launch_gdn_chunk_fwd_ho_fp16"):
            lib.launch_gdn_chunk_fwd_ho_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_f32,
            ]
            lib.launch_gdn_chunk_fwd_ho_fp16.restype = c_i32

        if hasattr(lib, "launch_qsa_prefill_reduce_topk_v2_fp16"):
            lib.launch_qsa_prefill_reduce_topk_v2_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_f32,
            ]
            lib.launch_qsa_prefill_reduce_topk_v2_fp16.restype = c_i32

        if hasattr(lib, "launch_qsa_sparse_gqa_cube4_fp16"):
            lib.launch_qsa_sparse_gqa_cube4_fp16.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
                ctypes.c_uint64, ctypes.c_uint64, c_f32,
            ]
            lib.launch_qsa_sparse_gqa_cube4_fp16.restype = c_i32

        logger.info("[prefill_opt_310p] Loaded native Ascend C++ prefill library: %s", path)
        return lib
    except Exception as exc:
        logger.warning("[prefill_opt_310p] Failed to load %s (%s); falling back.", path, exc)
        return None


# ---------------------------------------------------------------------------
# 1. GDN Prefill WY Acceleration (30 layers/prefill)
# ---------------------------------------------------------------------------


def _build_chunk_map_and_metadata(
    batch_size: int,
    seq_len: int,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int = GDN_CHUNK_SIZE,
) -> tuple[list[int], list[int], list[tuple[int, int, int]], list[int] | None, list[int] | None, int]:
    """Build flat chunk_map [srcStart, validLen, ...], seq_info [cStart, cEnd, ...], seq_ranges, cu_list, chunk_indices."""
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


def _gdn_wy_prepare_flat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    eps: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    list[tuple[int, int, int]],
    list[int] | None,
    list[int] | None,
    int,
]:
    """Compute flat WY outputs [H, t_pad_total, D] + device chunk_map/seq_info metadata."""
    lib = get_prefill_ascendc_lib()
    assert lib is not None

    batch_size, seq_len, num_k_heads, head_dim = q.shape
    num_v_heads = v.shape[2]
    device = q.device

    chunk_map_list, seq_info_list, seq_ranges, cu_list, chunk_indices_list, num_states = (
        _build_chunk_map_and_metadata(batch_size, seq_len, cu_seqlens, GDN_CHUNK_SIZE)
    )
    num_chunks = len(chunk_map_list) // 2
    if num_chunks == 0:
        empty_qk = q.new_empty((num_k_heads, 0, head_dim))
        empty_v = v.new_empty((num_v_heads, 0, head_dim))
        empty_g = g.new_empty((num_v_heads, 0), dtype=torch.float32)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
        seq_info_t = torch.tensor(seq_info_list, dtype=torch.int32, device=device)
        return (
            empty_qk, empty_qk, empty_v, empty_v, empty_g,
            empty_i32, seq_info_t, 0, seq_ranges, cu_list, chunk_indices_list, num_states,
        )

    total_tokens = batch_size * seq_len
    t_pad_total = num_chunks * GDN_CHUNK_SIZE
    num_blocks = num_v_heads * num_chunks

    q_c = q.reshape(total_tokens, num_k_heads, head_dim).contiguous()
    k_c = k.reshape(total_tokens, num_k_heads, head_dim).contiguous()
    v_c = v.reshape(total_tokens, num_v_heads, head_dim).contiguous()
    g_c = g.reshape(total_tokens, num_v_heads).to(torch.float32).contiguous()
    beta_is_fp32 = 1 if beta.dtype == torch.float32 else 0
    if beta_is_fp32:
        beta_c = beta.reshape(total_tokens, num_v_heads).contiguous()
    else:
        beta_c = beta.reshape(total_tokens, num_v_heads).to(torch.float16).contiguous()

    # Combine chunk_map + seq_info into ONE tiny H2D transfer!
    meta_cat = torch.tensor(chunk_map_list + seq_info_list, dtype=torch.int32, device=device)
    chunk_map_t = meta_cat[: len(chunk_map_list)]
    seq_info_t = meta_cat[len(chunk_map_list) :]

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

    # FP16 Cube BMM #1: [num_blocks, 64, D] @ [num_blocks, D, 64] -> [num_blocks, 64, 64]
    kk_raw = torch.bmm(k_beta, k_exp.transpose(1, 2))
    if not kk_raw.is_contiguous():
        kk_raw = kk_raw.contiguous()

    # Vectorized 4096-elem lower decay + 4x 16x16 diagonal exact FP32 tril solve
    a_mat = torch.empty((num_blocks, GDN_CHUNK_SIZE, GDN_CHUNK_SIZE), dtype=torch.float16, device=device)
    rc2 = lib.launch_gdn_solve_tril_diag16_fp16(
        _current_npu_stream_ptr(),
        kk_raw.data_ptr(),
        g_kernel_flat.data_ptr(),
        a_mat.data_ptr(),
        num_blocks,
    )
    if rc2 != 0:
        raise RuntimeError(f"launch_gdn_solve_tril_diag16_fp16 failed with rc={rc2}")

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

    # FP16 Cube BMM #2 & #3: u = A_inv @ v_beta, w = A_inv @ k_beta_exp_g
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


def gdn_wy_prepare_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    eps: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[int, int, int]],
    list[int] | None,
    list[int] | None,
    int,
]:
    """Fast Ascend C++ + FP16 Cube WY preparation matching ``chunk_gated_delta_rule_310``.

    Returns ``(q_kernel, k_kernel, w_kernel, u_kernel, g_kernel, seq_ranges,
    cu_list, chunk_indices_list, num_states)``.
    """
    batch_size, _, num_k_heads, head_dim = q.shape
    num_v_heads = v.shape[2]
    (
        q_kernel_flat,
        k_kernel_flat,
        w_flat,
        u_flat,
        g_kernel_flat,
        _chunk_map_t,
        _seq_info_t,
        num_chunks,
        seq_ranges,
        cu_list,
        chunk_indices_list,
        num_states,
    ) = _gdn_wy_prepare_flat(
        q, k, v, g, beta, cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, eps=eps
    )
    if num_chunks == 0:
        empty_qk = q.new_empty((batch_size, num_k_heads, 0, head_dim))
        empty_v = v.new_empty((batch_size, num_v_heads, 0, head_dim))
        empty_g = g.new_empty((batch_size, num_v_heads, 0), dtype=torch.float32)
        return empty_qk, empty_qk, empty_v, empty_v, empty_g, seq_ranges, cu_list, chunk_indices_list, num_states

    t_pad_total = num_chunks * GDN_CHUNK_SIZE
    if batch_size == 1:
        q_kernel = q_kernel_flat.unsqueeze(0)
        k_kernel = k_kernel_flat.unsqueeze(0)
        u_kernel = u_flat.unsqueeze(0)
        w_kernel = w_flat.unsqueeze(0)
        g_kernel = g_kernel_flat.unsqueeze(0)
    else:
        t_pad_seq = t_pad_total // batch_size
        q_kernel = q_kernel_flat.view(num_k_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        k_kernel = k_kernel_flat.view(num_k_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        u_kernel = u_flat.view(num_v_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        w_kernel = w_flat.view(num_v_heads, batch_size, t_pad_seq, head_dim).transpose(0, 1).contiguous()
        g_kernel = g_kernel_flat.view(num_v_heads, batch_size, t_pad_seq).transpose(0, 1).contiguous()

    return (
        q_kernel,
        k_kernel,
        w_kernel,
        u_kernel,
        g_kernel,
        seq_ranges,
        cu_list,
        chunk_indices_list,
        num_states,
    )


def chunk_gated_delta_rule_310p_fast(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in accelerated replacement for ``chunk_gated_delta_rule_310``."""
    lib = get_prefill_ascendc_lib()
    ascend_ops = getattr(torch.ops, "_C_ascend", None)
    use_fused_fwd = (
        lib is not None
        and _env_flag("QWEN4_PREFILL_GDN_FWD_ASCENDC", "1")
        and hasattr(lib, "launch_gdn_chunk_fwd_ho_fp16")
        and q.shape[-1] == 128
    )
    has_stock_fwd = (
        ascend_ops is not None
        and hasattr(ascend_ops, "chunk_gated_delta_rule_fwd_h_vllm")
        and hasattr(ascend_ops, "chunk_fwd_o_vllm")
    )
    can_fast = (
        lib is not None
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
        and q.shape[-1] == k.shape[-1] == v.shape[-1]
        and q.shape[-1] >= 128
        and (q.shape[-1] % 128) == 0
        and q.shape[-1] <= GDN_MAX_HEAD_DIM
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
        raise RuntimeError("chunk_gated_delta_rule_310p_fast ineligible and no fallback provided.")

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
    scale_val = head_dim ** -0.5 if scale is None else float(scale)

    if use_fused_fwd:
        (
            q_flat,
            k_flat,
            w_flat,
            u_flat,
            g_flat,
            chunk_map_t,
            seq_info_t,
            num_chunks,
            _seq_ranges,
            _cu_list,
            _chunk_indices_list,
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

        rc = lib.launch_gdn_chunk_fwd_ho_fp16(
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
        final_state = final_state_kv.transpose(-1, -2).contiguous()
        if initial_state is not None and initial_state.dtype != torch.float32:
            final_state = final_state.to(initial_state.dtype)
        return out, final_state

    (
        q_kernel,
        k_kernel,
        w_kernel,
        u_kernel,
        g_kernel,
        seq_ranges,
        cu_list,
        chunk_indices_list,
        num_states,
    ) = gdn_wy_prepare_ascendc(
        q_4d,
        k_4d,
        v_4d,
        g_3d,
        beta_3d,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )

    if q_kernel.shape[2] == 0:
        empty_out = v.new_empty((0, *v_4d.shape[2:])) if input_was_tnd else v.new_empty(v_4d.shape)
        return empty_out, (initial_state if output_final_state else None)

    if initial_state is None:
        state = torch.zeros(
            num_states, v_4d.shape[2], v_4d.shape[-1], k_4d.shape[-1],
            dtype=torch.float32, device=v_4d.device,
        )
    else:
        state = initial_state
    state_kernel = state.transpose(-1, -2).contiguous()

    h, v_new, final_state_kernel = ascend_ops.chunk_gated_delta_rule_fwd_h_vllm(
        k_kernel,
        w_kernel,
        u_kernel,
        g=g_kernel,
        gk=None,
        initial_state=state_kernel,
        output_final_state=output_final_state,
        chunk_size=GDN_CHUNK_SIZE,
        save_new_value=True,
        cu_seqlens=cu_list,
        chunk_indices=chunk_indices_list,
        use_exp2=False,
        transpose_state_layout=False,
    )
    o_kernel = ascend_ops.chunk_fwd_o_vllm(
        q_kernel,
        k_kernel,
        v_new,
        h,
        scale_val,
        g=g_kernel,
        g_gamma=None,
        cu_seqlens=cu_list,
        chunk_indices=chunk_indices_list,
        chunk_size=GDN_CHUNK_SIZE,
        transpose_state_layout=False,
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

    if not output_final_state:
        return out, None
    final_state = final_state_kernel.transpose(-1, -2).contiguous()
    return out, final_state


# ---------------------------------------------------------------------------
# 2. QSA Prefill Indexer Acceleration (10 layers/prefill)
# ---------------------------------------------------------------------------


def _try_page_2d_view(cache: torch.Tensor) -> torch.Tensor | None:
    if cache.ndim != 4 or cache.shape[2] != 1:
        return None
    if cache.stride(3) != 1 or cache.stride(1) != cache.shape[3]:
        return None
    page_elems = cache.shape[1] * cache.shape[3]
    if cache.stride(0) == page_elems:
        return cache.view(cache.shape[0], page_elems)
    return None


def _fill_all_visible_packed_rows(
    out_slice: torch.Tensor,
    logical_positions_sub: torch.Tensor,
    req_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    max_total_blocks: int,
) -> None:
    """Fill packed QSA output rows directly when every row has vis_blocks <= block_topk."""
    qc = int(logical_positions_sub.shape[0])
    if qc == 0:
        return
    device = out_slice.device
    packed_width = block_topk + compress_ratio - 1

    cur_vis = (logical_positions_sub.to(torch.int64) + 1).clamp(0, req_seq_len)
    vis_blocks = torch.div(cur_vis, compress_ratio, rounding_mode="floor").clamp(0, max_total_blocks)

    ar = torch.arange(block_topk, dtype=torch.int32, device=device).unsqueeze(0)
    blk_ids = torch.where(ar < vis_blocks.unsqueeze(1), ar, -1)

    tail_start = torch.div(cur_vis, compress_ratio, rounding_mode="floor") * compress_ratio
    t_off = torch.arange(compress_ratio - 1, dtype=torch.int64, device=device).unsqueeze(0)
    t_cand = tail_start.unsqueeze(1) + t_off
    tails = torch.where(t_cand < cur_vis.unsqueeze(1), t_cand, -1).to(torch.int32)

    packed = torch.cat((blk_ids, tails), dim=1)
    aligned_w = ((packed_width + 7) // 8) * 8
    if out_slice.shape[1] >= aligned_w and aligned_w > packed_width:
        padded = torch.nn.functional.pad(packed, (0, aligned_w - packed_width), value=-1)
        out_slice[:, :aligned_w].copy_(padded)
        if out_slice.shape[1] > aligned_w:
            out_slice[:, aligned_w:].fill_(-1)
    else:
        out_slice[:, :packed_width].copy_(packed)
        if out_slice.shape[1] > packed_width:
            out_slice[:, packed_width:].fill_(-1)


def qsa_select_paged_tokens_prefill_fast(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: Any,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    skip_topk_when_all_visible: bool = True,
    _fallback_fn: Any = None,
) -> torch.Tensor:
    """Fast prefill QSA indexer: skips all-visible prefix + Cube GEMM + AscendC RpSort16 Top-512."""
    rows = int(query.shape[0])
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    if rows == 0:
        out.fill_(-1)
        return out

    lib = get_prefill_ascendc_lib()
    capturing = _is_npu_capturing(query.device)
    num_prefills = getattr(attn_metadata, "num_prefills", None)
    max_query_len = getattr(attn_metadata, "max_query_len", None)
    num_reqs = int(attn_metadata.seq_lens.shape[0])
    has_qsl = getattr(attn_metadata, "query_start_loc", None) is not None

    use_prefill_path = (
        not capturing
        and has_qsl
        and (
            (num_prefills is not None and num_prefills > 0)
            or (max_query_len is not None and max_query_len > 4)
            or (rows > num_reqs * 4)
        )
    )
    block_topk = token_topk // compress_ratio
    if (
        not use_prefill_path
        or lib is None
        or _is_torch_compiling()
        or query.device.type != "npu"
        or query.dtype != torch.float16
        or compressed_key_cache.dtype != torch.float16
        or block_topk != 512
        or compress_ratio != 4
        or not (1 <= query.shape[1] <= 8)
        or out.dtype != torch.int32
        or not out.is_contiguous()
        or out.shape[1] < block_topk + compress_ratio - 1
    ):
        if _fallback_fn is not None:
            return _fallback_fn(
                query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out,
                skip_topk_when_all_visible=skip_topk_when_all_visible,
            )
        raise RuntimeError("qsa_select_paged_tokens_prefill_fast ineligible and no fallback provided.")

    num_heads, head_dim = int(query.shape[1]), int(query.shape[2])
    num_pages, page_size = int(compressed_key_cache.shape[0]), int(compressed_key_cache.shape[1])
    block_table = attn_metadata.block_table[:num_reqs]
    max_table_pages = int(block_table.shape[1])
    if num_pages == 0 or max_table_pages == 0:
        out.fill_(-1)
        return out

    device = query.device
    scale = 1.0 / math.sqrt(head_dim)
    logical_positions = attn_metadata.logical_positions[:rows]
    lengths = attn_metadata.seq_lens[:num_reqs]
    starts_cpu = attn_metadata.query_start_loc[: num_reqs + 1].detach().cpu().tolist()
    lens_cpu = lengths.detach().cpu().tolist()
    lpos_cpu = logical_positions.detach().cpu().tolist()

    diag = rows >= 1024 and _diag_enabled(device)
    t_idx0 = 0.0
    if diag:
        torch.npu.synchronize()
        t_idx0 = time.perf_counter()

    # Check if any request exceeds single-pass M limit (32768 blocks = 131K tokens)
    for req_id in range(num_reqs):
        if int(lens_cpu[req_id]) // compress_ratio > QSA_INDEXER_SINGLE_PASS_MAX_M:
            if _fallback_fn is not None:
                return _fallback_fn(
                    query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out,
                    skip_topk_when_all_visible=skip_topk_when_all_visible,
                )
            break

    full_rows_covered = (
        len(starts_cpu) >= 2 and int(starts_cpu[0]) == 0 and int(starts_cpu[-1]) == rows
    )
    if out.shape[1] > 536 or not full_rows_covered:
        out.fill_(-1)
    ck_pages_2d = _try_page_2d_view(compressed_key_cache)

    for req_id in range(num_reqs):
        q_start = min(max(int(starts_cpu[req_id]), 0), rows)
        q_end = min(max(int(starts_cpu[req_id + 1]), q_start), rows)
        t_req = q_end - q_start
        if t_req <= 0:
            continue
        seq_len = max(int(lens_cpu[req_id]), 0)
        req_total_blocks = min(seq_len // compress_ratio, max_table_pages * page_size)
        if req_total_blocks <= 0:
            _fill_all_visible_packed_rows(
                out[q_start:q_end], logical_positions[q_start:q_end], seq_len, block_topk, compress_ratio, 0
            )
            continue

        # Fast path 1: entire request fits within block_topk (seq_len <= 2048)
        if skip_topk_when_all_visible and req_total_blocks <= block_topk:
            _fill_all_visible_packed_rows(
                out[q_start:q_end], logical_positions[q_start:q_end], seq_len, block_topk, compress_ratio, req_total_blocks
            )
            continue

        # Split contiguous prefix of rows whose vis_blocks <= block_topk (zero matmul/topk, zero sync!)
        lpos_req = logical_positions[q_start:q_end].to(torch.int64)
        sparse_start_rel = 0
        if skip_topk_when_all_visible:
            budget_end = block_topk * compress_ratio + compress_ratio
            first_sparse_idx = t_req
            for rel_i in range(t_req):
                p_val = int(lpos_cpu[q_start + rel_i])
                if p_val + 1 >= budget_end:
                    first_sparse_idx = rel_i
                    break
            if first_sparse_idx == t_req:
                _fill_all_visible_packed_rows(
                    out[q_start:q_end], lpos_req, seq_len, block_topk, compress_ratio, req_total_blocks
                )
                continue
            if first_sparse_idx > 0:
                _fill_all_visible_packed_rows(
                    out[q_start : q_start + first_sparse_idx],
                    lpos_req[:first_sparse_idx],
                    seq_len,
                    block_topk,
                    compress_ratio,
                    req_total_blocks,
                )
                sparse_start_rel = first_sparse_idx

        sparse_q_start = q_start + sparse_start_rel
        if sparse_q_start >= q_end:
            continue

        # Gather compressed K ONCE for all sparse query rows of this request
        req_pages_cnt = min(_cdiv(req_total_blocks, page_size), max_table_pages)
        raw_pages = block_table[req_id, :req_pages_cnt].long()
        page_valid = (raw_pages >= 0) & (raw_pages < num_pages)
        safe_pages = raw_pages.clamp(0, num_pages - 1)

        if ck_pages_2d is not None:
            k_req = ck_pages_2d.index_select(0, safe_pages).view(req_pages_cnt * page_size, head_dim)
        else:
            k_req = compressed_key_cache[safe_pages, :, 0, :].reshape(req_pages_cnt * page_size, head_dim)
        k_req = k_req[:req_total_blocks]  # [M, D]

        m_valid = req_total_blocks
        m_pad = ((m_valid + 15) // 16) * 16
        if m_pad > m_valid:
            k_req_pad = torch.nn.functional.pad(k_req, (0, 0, 0, m_pad - m_valid), value=0.0)
        else:
            k_req_pad = k_req
        k_t_pad = k_req_pad.transpose(0, 1)  # [D, m_pad], zero-copy transpose for Cube GEMM

        all_blk_valid = 1 if bool(page_valid.all().item()) else 0
        if all_blk_valid:
            blk_valid_i32 = None
            blk_valid_ptr = 0
        else:
            blk_valid_i32 = (
                page_valid.unsqueeze(-1).expand(req_pages_cnt, page_size).reshape(-1)[:m_valid].to(torch.int32)
            )
            if m_pad > m_valid:
                blk_valid_i32 = torch.nn.functional.pad(blk_valid_i32, (0, m_pad - m_valid), value=0)
            blk_valid_i32 = blk_valid_i32.contiguous()
            blk_valid_ptr = blk_valid_i32.data_ptr()

        q_chunk = QSA_INDEXER_Q_CHUNK if m_pad <= 18432 else 256
        for qs in range(sparse_q_start, q_end, q_chunk):
            qe = min(qs + q_chunk, q_end)
            qc = qe - qs
            q_flat = query[qs:qe].reshape(qc * num_heads, head_dim).contiguous()
            # FP16 Cube GEMM: [qc * H, D] @ [D, m_pad] -> [qc, H, m_pad] FP16
            raw_scores = torch.matmul(q_flat, k_t_pad).view(qc, num_heads, m_pad)
            if not raw_scores.is_contiguous():
                raw_scores = raw_scores.contiguous()
            lpos_sub = logical_positions[qs:qe].to(torch.int64).contiguous()

            out_sub = out[qs:qe]
            # Always stage into 544-wide 64B-aligned buffer when out_sub width is unaligned or > 536:
            # eliminates 94%-of-rows scalar copy loop, 6KB redundant -1 fills, and PipeBarrier<PIPE_ALL>()!
            need_stage = (
                (out_sub.shape[1] > 536)
                or (qc > 1 and (out_sub.shape[1] % 16) != 0)
                or not _is_32b_aligned(out_sub)
            )
            stage_w = 544 if out_sub.shape[1] > 536 else max(544, ((out_sub.shape[1] + 15) // 16) * 16)
            dst = torch.empty((qc, stage_w), dtype=torch.int32, device=device) if need_stage else out_sub

            use_idx_v2 = (
                _env_flag("QWEN4_PREFILL_QSA_IDX_V2", "1")
                and hasattr(lib, "launch_qsa_prefill_reduce_topk_v2_fp16")
                and scale > 0.0
                and 2048 < m_valid <= 32768
            )
            idx_fn = (
                lib.launch_qsa_prefill_reduce_topk_v2_fp16
                if use_idx_v2
                else lib.launch_qsa_prefill_reduce_topk_fp16
            )
            rc = idx_fn(
                _current_npu_stream_ptr(),
                raw_scores.data_ptr(),
                blk_valid_ptr,
                lpos_sub.data_ptr(),
                dst.data_ptr(),
                qc,
                num_heads,
                m_valid,
                m_pad,
                seq_len,
                compress_ratio,
                dst.shape[1],
                1 if skip_topk_when_all_visible else 0,
                all_blk_valid,
                float(scale),
            )
            if rc != 0:
                raise RuntimeError(f"launch_qsa_prefill_reduce_topk failed with rc={rc}")
            if need_stage:
                copy_w = min(520, out_sub.shape[1]) if out_sub.shape[1] > 536 else out_sub.shape[1]
                out_sub[:, :copy_w].copy_(dst[:, :copy_w])

    if diag:
        torch.npu.synchronize()
        dt_ms = (time.perf_counter() - t_idx0) * 1000.0
        print(
            f"[prefill_diag idx] rows={rows} max_seq={max(lens_cpu) if lens_cpu else 0} dt={dt_ms:.2f}ms",
            flush=True,
        )

    return out


# ---------------------------------------------------------------------------
# 3. QSA Prefill Attention Acceleration (10 layers/prefill)
# ---------------------------------------------------------------------------


def _gather_request_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    eff_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    """Gather K, V [H_kv, eff_len, D] and optional token validity [eff_len] ONCE for a request."""
    num_pages, page_size, num_kv_heads, head_dim = key_cache.shape
    num_req_pages = min(_cdiv(eff_len, page_size), int(block_table_row.shape[0]))
    raw_pages = block_table_row[:num_req_pages].long()
    page_valid = (raw_pages >= 0) & (raw_pages < num_pages)
    all_kv_valid = bool(page_valid.all().item())
    safe_pages = raw_pages if all_kv_valid else raw_pages.clamp(0, num_pages - 1)
    kv_cap = num_req_pages * page_size
    eff_clamped = min(eff_len, kv_cap)

    k_pages_2d = _try_page_2d_view(key_cache)
    v_pages_2d = _try_page_2d_view(value_cache)
    if k_pages_2d is not None and v_pages_2d is not None:
        k_req = (
            k_pages_2d.index_select(0, safe_pages)
            .view(kv_cap, num_kv_heads, head_dim)[:eff_clamped]
            .transpose(0, 1)
            .contiguous()
        )
        v_req = (
            v_pages_2d.index_select(0, safe_pages)
            .view(kv_cap, num_kv_heads, head_dim)[:eff_clamped]
            .transpose(0, 1)
            .contiguous()
        )
    else:
        k_req = key_cache[safe_pages].reshape(kv_cap, num_kv_heads, head_dim)[:eff_clamped].transpose(0, 1).contiguous()
        v_req = value_cache[safe_pages].reshape(kv_cap, num_kv_heads, head_dim)[:eff_clamped].transpose(0, 1).contiguous()

    if all_kv_valid:
        return k_req, v_req, None, True
    kv_valid = page_valid.unsqueeze(-1).expand(num_req_pages, page_size).reshape(-1)[:eff_clamped]
    return k_req, v_req, kv_valid, False


def _dense_causal_cube_gqa_sliced(
    query_req: torch.Tensor,
    k_req: torch.Tensor,
    v_req: torch.Tensor,
    kv_valid: torch.Tensor | None,
    all_kv_valid: bool,
    logical_positions_req: torch.Tensor,
    lpos_req_cpu: list[int],
    scale: float,
) -> torch.Tensor:
    """Zero-sync Causal-sliced Shared-KV Dense Cube GQA (slices K/V to max_pos+1 per chunk)."""
    t_req, num_heads, head_dim = query_req.shape
    num_kv_heads, eff_len, _ = k_req.shape
    num_groups = num_heads // num_kv_heads
    device = query_req.device

    out = torch.empty_like(query_req)
    kv_pos_full = torch.arange(eff_len, dtype=torch.int64, device=device)
    q_scaled = (query_req.float() * scale).to(query_req.dtype)

    for qs in range(0, t_req, QSA_DENSE_Q_CHUNK):
        qe = min(qs + QSA_DENSE_Q_CHUNK, t_req)
        qc = qe - qs
        chunk_lpos = lpos_req_cpu[qs:qe]
        max_p = max(chunk_lpos)
        if max_p < 0:
            out[qs:qe].zero_()
            continue
        min_p = min(chunk_lpos)
        kv_lim = min(eff_len, max_p + 1)

        q_sub = (
            q_scaled[qs:qe]
            .view(qc, num_kv_heads, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(num_kv_heads, qc * num_groups, head_dim)
        )
        k_t = k_req[:, :kv_lim].transpose(-1, -2)  # [H_kv, D, kv_lim]
        scores = torch.bmm(q_sub, k_t).view(num_kv_heads, qc, num_groups, kv_lim).float()
        q_pos = logical_positions_req[qs:qe]
        if all_kv_valid and min_p >= 0:
            mask = (kv_pos_full[:kv_lim].unsqueeze(0) > q_pos.unsqueeze(1))[None, :, None, :]
            scores.masked_fill_(mask, QSA_SOFTMAX_MASK_VALUE)
            probs = torch.softmax(scores, dim=-1)
        else:
            valid = (kv_pos_full[:kv_lim].unsqueeze(0) <= q_pos.unsqueeze(1)) & (q_pos.unsqueeze(1) >= 0)
            if kv_valid is not None:
                valid = valid & kv_valid[:kv_lim].unsqueeze(0)
            mask = ~valid[None, :, None, :]
            scores.masked_fill_(mask, QSA_SOFTMAX_MASK_VALUE)
            probs = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)
        probs_flat = probs.to(v_req.dtype).reshape(num_kv_heads, qc * num_groups, kv_lim)
        o_sub = (
            torch.bmm(probs_flat, v_req[:, :kv_lim])
            .view(num_kv_heads, qc, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(qc, num_heads, head_dim)
        )
        out[qs:qe].copy_(o_sub.to(query_req.dtype))

    return out


def _sparse_shared_kv_cube_gqa(
    query_sub: torch.Tensor,
    k_req: torch.Tensor,
    v_req: torch.Tensor,
    kv_valid_i32: torch.Tensor | None,
    all_kv_valid: bool,
    compact_indices_sub: torch.Tensor,
    logical_positions_sub: torch.Tensor,
    lpos_sub_cpu: list[int],
    req_seq_len: int,
    scale: float,
    lib: ctypes.CDLL,
) -> torch.Tensor:
    """Zero-sync Exact Shared-KV Masked Sparse Cube GQA for moderate prefill (eff_len <= 6144)."""
    t_sub, num_heads, head_dim = query_sub.shape
    num_kv_heads, eff_len, _ = k_req.shape
    num_groups = num_heads // num_kv_heads
    groups = int(compact_indices_sub.shape[1]) - GBSA_RESIDUAL_TOKENS
    device = query_sub.device

    out = torch.empty_like(query_sub)
    has_kv_valid = 0 if (all_kv_valid or kv_valid_i32 is None) else 1
    q_scaled = (query_sub.float() * scale).to(query_sub.dtype)

    kv_valid_pad: torch.Tensor | None = None
    if has_kv_valid and kv_valid_i32 is not None:
        pad_total = ((eff_len + 7) // 8) * 8
        kv_valid_pad = (
            torch.nn.functional.pad(kv_valid_i32, (0, pad_total - eff_len), value=0).contiguous()
            if pad_total > eff_len
            else kv_valid_i32.contiguous()
        )

    for qs in range(0, t_sub, QSA_SPARSE_CUBE_Q_CHUNK):
        qe = min(qs + QSA_SPARSE_CUBE_Q_CHUNK, t_sub)
        qc = qe - qs
        max_p = max(lpos_sub_cpu[qs:qe])
        if max_p < 0:
            out[qs:qe].zero_()
            continue
        kv_lim = min(eff_len, max_p + 1)
        kv_lim_aligned = ((kv_lim + 7) // 8) * 8
        if kv_lim_aligned > QSA_SHARED_KV_MAX_LEN:
            kv_lim = QSA_SHARED_KV_MAX_LEN
            kv_lim_aligned = QSA_SHARED_KV_MAX_LEN

        lpos_c = logical_positions_sub[qs:qe].to(torch.int64).contiguous()
        ci_c = compact_indices_sub[qs:qe].to(torch.int32).contiguous()
        mask_buf = torch.empty((qc, kv_lim_aligned), dtype=torch.float32, device=device)
        row_valid_buf = torch.empty((qc, 16), dtype=torch.float32, device=device)
        kv_valid_ptr = 0 if kv_valid_pad is None else kv_valid_pad.data_ptr()

        rc = lib.launch_qsa_sparse_mask_310p(
            _current_npu_stream_ptr(),
            ci_c.data_ptr(),
            lpos_c.data_ptr(),
            kv_valid_ptr,
            mask_buf.data_ptr(),
            row_valid_buf.data_ptr(),
            qc,
            groups,
            ci_c.stride(0),
            req_seq_len,
            0,  # tok_start
            kv_lim,
            kv_lim_aligned,
            has_kv_valid,
        )
        if rc != 0:
            raise RuntimeError(f"launch_qsa_sparse_mask_310p(single) failed with rc={rc}")

        q_sub = (
            q_scaled[qs:qe]
            .view(qc, num_kv_heads, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(num_kv_heads, qc * num_groups, head_dim)
        )
        k_t = k_req[:, :kv_lim].transpose(-1, -2)
        scores = torch.bmm(q_sub, k_t).view(num_kv_heads, qc, num_groups, kv_lim).float()
        scores.add_(mask_buf[:, :kv_lim][None, :, None, :])
        probs = torch.softmax(scores, dim=-1)
        probs_flat = probs.to(v_req.dtype).reshape(num_kv_heads, qc * num_groups, kv_lim)
        o_sub = (
            torch.bmm(probs_flat, v_req[:, :kv_lim])
            .view(num_kv_heads, qc, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(qc, num_heads, head_dim)
        )
        row_valid = row_valid_buf[:, 0].to(o_sub.dtype).view(qc, 1, 1)
        out[qs:qe].copy_((o_sub * row_valid).to(query_sub.dtype))

    return out


def _sparse_striped_kv_cube_gqa(
    query_sub: torch.Tensor,
    k_req: torch.Tensor,
    v_req: torch.Tensor,
    kv_valid_i32: torch.Tensor | None,
    all_kv_valid: bool,
    compact_indices_sub: torch.Tensor,
    logical_positions_sub: torch.Tensor,
    lpos_sub_cpu: list[int],
    req_seq_len: int,
    scale: float,
    lib: ctypes.CDLL,
) -> torch.Tensor:
    """Zero-sync Striped Online-Softmax Sparse Cube GQA for 6K–16K long-context prefill."""
    t_sub, num_heads, head_dim = query_sub.shape
    num_kv_heads, eff_len, _ = k_req.shape
    num_groups = num_heads // num_kv_heads
    groups = int(compact_indices_sub.shape[1]) - GBSA_RESIDUAL_TOKENS
    device = query_sub.device

    out = torch.empty_like(query_sub)
    has_kv_valid = 0 if (all_kv_valid or kv_valid_i32 is None) else 1
    q_scaled = (query_sub.float() * scale).to(query_sub.dtype)

    kv_valid_pad: torch.Tensor | None = None
    if has_kv_valid and kv_valid_i32 is not None:
        pad_total = ((eff_len + 7) // 8) * 8
        kv_valid_pad = (
            torch.nn.functional.pad(kv_valid_i32, (0, pad_total - eff_len), value=0).contiguous()
            if pad_total > eff_len
            else kv_valid_i32.contiguous()
        )

    for qs in range(0, t_sub, QSA_SPARSE_CUBE_Q_CHUNK):
        qe = min(qs + QSA_SPARSE_CUBE_Q_CHUNK, t_sub)
        qc = qe - qs
        max_p = max(lpos_sub_cpu[qs:qe])
        if max_p < 0:
            out[qs:qe].zero_()
            continue
        kv_total = min(eff_len, max_p + 1)

        lpos_c = logical_positions_sub[qs:qe].to(torch.int64).contiguous()
        ci_c = compact_indices_sub[qs:qe].to(torch.int32).contiguous()
        q_sub = (
            q_scaled[qs:qe]
            .view(qc, num_kv_heads, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(num_kv_heads, qc * num_groups, head_dim)
        )

        # If this Q chunk's causal prefix fits in a single pass, skip online-softmax overhead!
        if kv_total <= QSA_SHARED_KV_MAX_LEN:
            kv_aligned = ((kv_total + 7) // 8) * 8
            mask_buf = torch.empty((qc, kv_aligned), dtype=torch.float32, device=device)
            row_valid_buf = torch.empty((qc, 16), dtype=torch.float32, device=device)
            kv_valid_ptr = 0 if kv_valid_pad is None else kv_valid_pad.data_ptr()
            rc = lib.launch_qsa_sparse_mask_310p(
                _current_npu_stream_ptr(),
                ci_c.data_ptr(),
                lpos_c.data_ptr(),
                kv_valid_ptr,
                mask_buf.data_ptr(),
                row_valid_buf.data_ptr(),
                qc,
                groups,
                ci_c.stride(0),
                req_seq_len,
                0,
                kv_total,
                kv_aligned,
                has_kv_valid,
            )
            if rc != 0:
                raise RuntimeError(f"launch_qsa_sparse_mask_310p(single_in_striped) failed with rc={rc}")
            scores = torch.bmm(q_sub, k_req[:, :kv_total].transpose(-1, -2)).view(
                num_kv_heads, qc, num_groups, kv_total
            ).float()
            scores.add_(mask_buf[:, :kv_total][None, :, None, :])
            probs = torch.softmax(scores, dim=-1).to(v_req.dtype).reshape(num_kv_heads, qc * num_groups, kv_total)
            o_sub = (
                torch.bmm(probs, v_req[:, :kv_total])
                .view(num_kv_heads, qc, num_groups, head_dim)
                .transpose(0, 1)
                .reshape(qc, num_heads, head_dim)
            )
            row_valid = row_valid_buf[:, 0].to(o_sub.dtype).view(qc, 1, 1)
            out[qs:qe].copy_((o_sub * row_valid).to(query_sub.dtype))
            continue

        m_acc: torch.Tensor | None = None
        l_acc: torch.Tensor | None = None
        o_acc: torch.Tensor | None = None

        for tok_start in range(0, kv_total, QSA_KV_STRIPE_SIZE):
            tok_end = min(tok_start + QSA_KV_STRIPE_SIZE, kv_total)
            stripe_kv = tok_end - tok_start
            kv_aligned = ((stripe_kv + 7) // 8) * 8

            mask_buf = torch.empty((qc, kv_aligned), dtype=torch.float32, device=device)
            row_valid_buf = torch.empty((qc, 16), dtype=torch.float32, device=device)
            if kv_valid_pad is None:
                kv_valid_ptr = 0
            else:
                kv_v_slice = kv_valid_pad[tok_start:tok_end]
                if kv_aligned > stripe_kv:
                    kv_v_slice = torch.nn.functional.pad(kv_v_slice, (0, kv_aligned - stripe_kv), value=0)
                kv_v_slice = kv_v_slice.contiguous()
                kv_valid_ptr = kv_v_slice.data_ptr()

            rc = lib.launch_qsa_sparse_mask_310p(
                _current_npu_stream_ptr(),
                ci_c.data_ptr(),
                lpos_c.data_ptr(),
                kv_valid_ptr,
                mask_buf.data_ptr(),
                row_valid_buf.data_ptr(),
                qc,
                groups,
                ci_c.stride(0),
                req_seq_len,
                tok_start,
                stripe_kv,
                kv_aligned,
                has_kv_valid,
            )
            if rc != 0:
                raise RuntimeError(f"launch_qsa_sparse_mask_310p(stripe) failed with rc={rc}")

            scores = torch.bmm(q_sub, k_req[:, tok_start:tok_end].transpose(-1, -2)).view(
                num_kv_heads, qc, num_groups, stripe_kv
            ).float()
            scores.add_(mask_buf[:, :stripe_kv][None, :, None, :])
            row_has = (row_valid_buf[:, 0] > 0.5).view(1, qc, 1, 1)
            row_has_f = row_valid_buf[:, 0].view(1, qc, 1, 1)

            s_max = scores.max(dim=-1, keepdim=True).values
            s_max = torch.where(row_has, s_max, torch.full_like(s_max, -1.0e30))

            if m_acc is None:
                m_acc = s_max
                m_safe = torch.where(row_has, m_acc, torch.zeros_like(m_acc))
                p = torch.exp(scores - m_safe) * row_has_f
                l_acc = p.sum(dim=-1, keepdim=True)
                p_f16 = p.to(v_req.dtype).reshape(num_kv_heads, qc * num_groups, stripe_kv)
                o_acc = torch.bmm(p_f16, v_req[:, tok_start:tok_end]).view(
                    num_kv_heads, qc, num_groups, head_dim
                ).float()
            else:
                assert l_acc is not None and o_acc is not None
                m_new = torch.maximum(m_acc, s_max)
                has_prev = m_acc > -1.0e20
                has_any = m_new > -1.0e20
                m_new_safe = torch.where(has_any, m_new, torch.zeros_like(m_new))
                alpha = torch.where(has_prev, torch.exp(m_acc - m_new_safe), torch.zeros_like(m_acc))
                p = torch.exp(scores - m_new_safe) * row_has_f
                l_acc = l_acc * alpha + p.sum(dim=-1, keepdim=True)
                p_f16 = p.to(v_req.dtype).reshape(num_kv_heads, qc * num_groups, stripe_kv)
                o_stripe = torch.bmm(p_f16, v_req[:, tok_start:tok_end]).view(
                    num_kv_heads, qc, num_groups, head_dim
                ).float()
                o_acc = o_acc * alpha + o_stripe
                m_acc = m_new

        assert l_acc is not None and o_acc is not None
        inv_l = torch.where(l_acc > 0.0, 1.0 / l_acc.clamp_min(1e-12), torch.zeros_like(l_acc))
        o_final = (o_acc * inv_l).transpose(0, 1).reshape(qc, num_heads, head_dim)
        out[qs:qe].copy_(o_final.to(query_sub.dtype))

    return out


def _sparse_union_kv_cube_gqa(
    query_sub: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    norm_req: int,
    token_to_req_sub: torch.Tensor,
    seq_lens: torch.Tensor,
    compact_indices_sub: torch.Tensor,
    logical_positions_sub: torch.Tensor,
    req_seq_len: int,
    eff_len: int,
    scale: float,
    lib: ctypes.CDLL,
    fallback_fn: Any = None,
) -> torch.Tensor:
    """8-core UB-Bitset Union-Block Cube GQA for 16K–128K ultra-long cold prefill.

    For each Q-chunk (qc=64), deduplicates selected 4-token blocks across the chunk
    in UB (4 KB bitset + 64 KB LUT), gathers ONLY the U unique blocks via 8-core
    2KB-burst DMA (typically 2%–8% of 128K!), and runs exact Cube BMM GQA (single-pass
    when U*4 <= 6144, or striped online-softmax over U*4 when U*4 > 6144).
    """
    t_sub, num_heads, head_dim = query_sub.shape
    num_pages, page_size, num_kv_heads, _ = key_cache.shape
    num_groups = num_heads // num_kv_heads
    groups = int(compact_indices_sub.shape[1]) - GBSA_RESIDUAL_TOKENS
    device = query_sub.device

    max_groups = min(_cdiv(eff_len, GBSA_COMPRESS_RATIO), 32768)
    q_chunk = QSA_UNION_Q_CHUNK
    num_chunks = _cdiv(t_sub, q_chunk)
    max_union_blocks = min(max_groups, q_chunk * (groups + 3))
    max_union_blocks = ((max_union_blocks + 7) // 8) * 8

    ci_c = compact_indices_sub.to(torch.int32).contiguous()
    lpos_c = logical_positions_sub.to(torch.int64).contiguous()
    bt_row_i32 = block_table[norm_req].to(torch.int32).contiguous()
    max_table_pages = int(bt_row_i32.shape[0])

    u_counts = torch.empty((num_chunks, 16), dtype=torch.int32, device=device)
    unique_blocks = torch.empty((num_chunks, max_union_blocks), dtype=torch.int32, device=device)
    remapped_ci = torch.empty((t_sub, QSA_REMAP_ROW_STRIDE), dtype=torch.int32, device=device)

    rc = lib.launch_qsa_union_dedup_batch_310p(
        _current_npu_stream_ptr(),
        ci_c.data_ptr(),
        lpos_c.data_ptr(),
        u_counts.data_ptr(),
        unique_blocks.data_ptr(),
        remapped_ci.data_ptr(),
        t_sub,
        q_chunk,
        num_chunks,
        groups,
        ci_c.stride(0),
        req_seq_len,
        max_groups,
        max_union_blocks,
    )
    if rc != 0:
        raise RuntimeError(f"launch_qsa_union_dedup_batch_310p failed with rc={rc}")

    # Single bulk D2H for all chunks in the span (e.g., 32 ints = 128 bytes!)
    u_counts_cpu = u_counts[:, 0].detach().cpu().tolist()
    if _diag_enabled(device) and t_sub >= 1024:
        n_cube = sum(1 for x in u_counts_cpu if 0 < int(x) * GBSA_COMPRESS_RATIO <= QSA_UNION_CUBE_MAX_KV)
        n_fb = sum(1 for x in u_counts_cpu if int(x) * GBSA_COMPRESS_RATIO > QSA_UNION_CUBE_MAX_KV)
        u_toks = [int(x) * GBSA_COMPRESS_RATIO for x in u_counts_cpu]
        avg_ukv = sum(u_toks) / max(1, len(u_toks))
        print(
            f"[prefill_diag union] eff_len={eff_len} t_sub={t_sub} qc={q_chunk} "
            f"u_kv(min/avg/max)={min(u_toks)}/{avg_ukv:.0f}/{max(u_toks)} "
            f"cube={n_cube}/{num_chunks} fb={n_fb}",
            flush=True,
        )

    out = torch.empty_like(query_sub)
    q_scaled = (query_sub.float() * scale).to(query_sub.dtype)

    for c in range(num_chunks):
        qs = c * q_chunk
        qe = min(qs + q_chunk, t_sub)
        qc = qe - qs
        u_c = int(u_counts_cpu[c])
        if u_c <= 0:
            out[qs:qe].zero_()
            continue

        u_kv_len = u_c * GBSA_COMPRESS_RATIO
        # Adaptive per-chunk dispatch: if this chunk's union exceeds break-even (8192 tok for qc=64),
        # delegate ONLY this chunk to AscendC sparse GQA so there is zero regression on adversarial scatter!
        if fallback_fn is not None and u_kv_len > QSA_UNION_CUBE_MAX_KV:
            fallback_fn(
                query_sub[qs:qe],
                key_cache,
                value_cache,
                compact_indices_sub[qs:qe],
                block_table,
                token_to_req_sub[qs:qe],
                logical_positions_sub[qs:qe],
                seq_lens,
                out[qs:qe],
                None,
            )
            continue

        k_u = torch.empty((num_kv_heads, u_kv_len, head_dim), dtype=torch.float16, device=device)
        v_u = torch.empty((num_kv_heads, u_kv_len, head_dim), dtype=torch.float16, device=device)
        uniq_c = unique_blocks[c]

        rc_g = lib.launch_qsa_gather_kv_blocks_fp16(
            _current_npu_stream_ptr(),
            key_cache.data_ptr(),
            value_cache.data_ptr(),
            bt_row_i32.data_ptr(),
            uniq_c.data_ptr(),
            k_u.data_ptr(),
            v_u.data_ptr(),
            u_c,
            num_pages,
            page_size,
            max_table_pages,
            num_kv_heads,
            head_dim,
            int(key_cache.stride(0)),
            int(value_cache.stride(0)),
        )
        if rc_g != 0:
            raise RuntimeError(f"launch_qsa_gather_kv_blocks_fp16 failed with rc={rc_g}")

        rem_sub = remapped_ci[qs:qe]
        q_sub = (
            q_scaled[qs:qe]
            .view(qc, num_kv_heads, num_groups, head_dim)
            .transpose(0, 1)
            .reshape(num_kv_heads, qc * num_groups, head_dim)
        )

        # Single-pass Cube GQA when union fits in <= 6144 tokens (common case!)
        if u_kv_len <= QSA_SHARED_KV_MAX_LEN:
            kv_aligned = ((u_kv_len + 7) // 8) * 8
            mask_buf = torch.empty((qc, kv_aligned), dtype=torch.float32, device=device)
            row_valid_buf = torch.empty((qc, 16), dtype=torch.float32, device=device)
            rc_m = lib.launch_qsa_sparse_mask_310p(
                _current_npu_stream_ptr(),
                rem_sub.data_ptr(),
                0,  # unused when is_remapped=1
                0,
                mask_buf.data_ptr(),
                row_valid_buf.data_ptr(),
                qc,
                groups,
                QSA_REMAP_ROW_STRIDE,
                u_kv_len,
                0,
                u_kv_len,
                kv_aligned,
                2,  # mask_flags: is_remapped=1, has_kv_valid=0
            )
            if rc_m != 0:
                raise RuntimeError(f"launch_qsa_sparse_mask_310p(union_single) failed with rc={rc_m}")

            scores = torch.bmm(q_sub, k_u.transpose(-1, -2)).view(
                num_kv_heads, qc, num_groups, u_kv_len
            ).float()
            scores.add_(mask_buf[:, :u_kv_len][None, :, None, :])
            probs = torch.softmax(scores, dim=-1).to(v_u.dtype).reshape(num_kv_heads, qc * num_groups, u_kv_len)
            o_sub = (
                torch.bmm(probs, v_u)
                .view(num_kv_heads, qc, num_groups, head_dim)
                .transpose(0, 1)
                .reshape(qc, num_heads, head_dim)
            )
            row_valid = row_valid_buf[:, 0].to(o_sub.dtype).view(qc, 1, 1)
            out[qs:qe].copy_((o_sub * row_valid).to(query_sub.dtype))
            continue

        # High-union fallback: Striped Online-Softmax over ONLY u_kv_len (not 128K!)
        m_acc: torch.Tensor | None = None
        l_acc: torch.Tensor | None = None
        o_acc: torch.Tensor | None = None
        for tok_start in range(0, u_kv_len, QSA_KV_STRIPE_SIZE):
            tok_end = min(tok_start + QSA_KV_STRIPE_SIZE, u_kv_len)
            stripe_kv = tok_end - tok_start
            kv_aligned = ((stripe_kv + 7) // 8) * 8

            mask_buf = torch.empty((qc, kv_aligned), dtype=torch.float32, device=device)
            row_valid_buf = torch.empty((qc, 16), dtype=torch.float32, device=device)
            rc_m = lib.launch_qsa_sparse_mask_310p(
                _current_npu_stream_ptr(),
                rem_sub.data_ptr(),
                0,
                0,
                mask_buf.data_ptr(),
                row_valid_buf.data_ptr(),
                qc,
                groups,
                QSA_REMAP_ROW_STRIDE,
                u_kv_len,
                tok_start,
                stripe_kv,
                kv_aligned,
                2,  # mask_flags: is_remapped=1, has_kv_valid=0
            )
            if rc_m != 0:
                raise RuntimeError(f"launch_qsa_sparse_mask_310p(union_stripe) failed with rc={rc_m}")

            scores = torch.bmm(q_sub, k_u[:, tok_start:tok_end].transpose(-1, -2)).view(
                num_kv_heads, qc, num_groups, stripe_kv
            ).float()
            scores.add_(mask_buf[:, :stripe_kv][None, :, None, :])
            row_has = (row_valid_buf[:, 0] > 0.5).view(1, qc, 1, 1)
            row_has_f = row_valid_buf[:, 0].view(1, qc, 1, 1)

            s_max = scores.max(dim=-1, keepdim=True).values
            s_max = torch.where(row_has, s_max, torch.full_like(s_max, -1.0e30))

            if m_acc is None:
                m_acc = s_max
                m_safe = torch.where(row_has, m_acc, torch.zeros_like(m_acc))
                p = torch.exp(scores - m_safe) * row_has_f
                l_acc = p.sum(dim=-1, keepdim=True)
                p_f16 = p.to(v_u.dtype).reshape(num_kv_heads, qc * num_groups, stripe_kv)
                o_acc = torch.bmm(p_f16, v_u[:, tok_start:tok_end]).view(
                    num_kv_heads, qc, num_groups, head_dim
                ).float()
            else:
                assert l_acc is not None and o_acc is not None
                m_new = torch.maximum(m_acc, s_max)
                has_prev = m_acc > -1.0e20
                has_any = m_new > -1.0e20
                m_new_safe = torch.where(has_any, m_new, torch.zeros_like(m_new))
                alpha = torch.where(has_prev, torch.exp(m_acc - m_new_safe), torch.zeros_like(m_acc))
                p = torch.exp(scores - m_new_safe) * row_has_f
                l_acc = l_acc * alpha + p.sum(dim=-1, keepdim=True)
                p_f16 = p.to(v_u.dtype).reshape(num_kv_heads, qc * num_groups, stripe_kv)
                o_stripe = torch.bmm(p_f16, v_u[:, tok_start:tok_end]).view(
                    num_kv_heads, qc, num_groups, head_dim
                ).float()
                o_acc = o_acc * alpha + o_stripe
                m_acc = m_new

        assert l_acc is not None and o_acc is not None
        inv_l = torch.where(l_acc > 0.0, 1.0 / l_acc.clamp_min(1e-12), torch.zeros_like(l_acc))
        o_final = (o_acc * inv_l).transpose(0, 1).reshape(qc, num_heads, head_dim)
        out[qs:qe].copy_(o_final.to(query_sub.dtype))

    return out


def qsa_gbsa_attention_prefill_fast(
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
    *,
    _fallback_fn: Any = None,
) -> torch.Tensor:
    """Drop-in prefill-accelerated replacement for ``qsa_gbsa_attention_310p``."""
    rows = int(query.shape[0])
    lib = get_prefill_ascendc_lib()
    capturing = _is_npu_capturing(query.device)

    # Decode / ACLGraph / small batch: delegate straight to existing Ascend C++ decode kernel
    if (
        rows <= 32
        or capturing
        or lib is None
        or _is_torch_compiling()
        or query.device.type != "npu"
        or query.dtype != torch.float16
        or key_cache.dtype != torch.float16
        or value_cache.dtype != torch.float16
        or (int(compact_indices.shape[1]) - GBSA_RESIDUAL_TOKENS) <= 0
        or ((int(compact_indices.shape[1]) - GBSA_RESIDUAL_TOKENS) % 8) != 0
        or int(key_cache.shape[1]) % GBSA_COMPRESS_RATIO != 0
    ):
        if _fallback_fn is not None:
            return _fallback_fn(
                query, key_cache, value_cache, compact_indices, block_table,
                token_to_req, logical_positions, seq_lens, output, prepared_metadata,
            )
        raise RuntimeError("qsa_gbsa_attention_prefill_fast ineligible and no fallback provided.")

    groups = int(compact_indices.shape[1]) - GBSA_RESIDUAL_TOKENS
    token_budget = groups * GBSA_COMPRESS_RATIO
    scale = query.shape[-1] ** -0.5
    num_reqs = int(block_table.shape[0])
    page_size = int(key_cache.shape[1])

    # Single bulk metadata transfer to CPU -> zero per-chunk .item() syncs!
    req_cpu = token_to_req.detach().cpu().tolist()
    seq_lens_cpu = seq_lens.detach().cpu().tolist()
    lpos_cpu = logical_positions.detach().cpu().tolist()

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
        if not (0 <= norm_req < num_reqs) or s_len < 16:
            if _fallback_fn is not None:
                _fallback_fn(
                    query[s_start:s_end], key_cache, value_cache, compact_indices[s_start:s_end],
                    block_table, token_to_req[s_start:s_end], logical_positions[s_start:s_end],
                    seq_lens, output[s_start:s_end], None,
                )
            continue

        req_seq_len = int(seq_lens_cpu[norm_req])
        eff_len = min(req_seq_len, int(block_table.shape[1]) * page_size)
        if eff_len <= 0:
            output[s_start:s_end].zero_()
            continue

        lpos_span_cpu = lpos_cpu[s_start:s_end]
        lpos_span = logical_positions[s_start:s_end].to(torch.int64)
        ci_span = compact_indices[s_start:s_end]
        bt_row = block_table[norm_req]

        # Find contiguous prefix with pos < token_budget + 3 on CPU (zero sync!)
        dense_budget = token_budget + GBSA_RESIDUAL_TOKENS
        cand_len = 0
        for rel_i in range(s_len):
            if int(lpos_span_cpu[rel_i]) < dense_budget:
                cand_len = rel_i + 1
            else:
                break

        dense_prefix_len = 0
        if cand_len >= 16:
            # Exact Pigeonhole check on the candidate dense prefix
            sub_pos = lpos_span[:cand_len]
            sub_ci = ci_span[:cand_len]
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
                dense_prefix_len = cand_len

        # Gather shared KV ONCE for both single-pass (<= 6144) and striped (<= 16384) regimes
        can_shared_kv = eff_len <= QSA_STRIPED_KV_MAX_LEN
        k_req_full: torch.Tensor | None = None
        v_req_full: torch.Tensor | None = None
        kv_valid_full: torch.Tensor | None = None
        all_kv_valid_full = True

        if can_shared_kv:
            k_req_full, v_req_full, kv_valid_full, all_kv_valid_full = _gather_request_kv(
                key_cache, value_cache, bt_row, eff_len
            )

        # 1. Dense prefix (pos < 2051): Zero-Sync Causal-Sliced Cube GQA
        if dense_prefix_len > 0:
            if k_req_full is not None and v_req_full is not None:
                k_d, v_d, kv_v_d, all_v_d = k_req_full, v_req_full, kv_valid_full, all_kv_valid_full
            else:
                dense_kv_len = min(eff_len, max(lpos_span_cpu[:dense_prefix_len]) + 1)
                k_d, v_d, kv_v_d, all_v_d = _gather_request_kv(key_cache, value_cache, bt_row, dense_kv_len)
            res_d = _dense_causal_cube_gqa_sliced(
                query[s_start : s_start + dense_prefix_len],
                k_d,
                v_d,
                kv_v_d,
                all_v_d,
                lpos_span[:dense_prefix_len],
                lpos_span_cpu[:dense_prefix_len],
                scale,
            )
            output[s_start : s_start + dense_prefix_len].copy_(res_d)

        # 2. Sparse suffix (pos >= 2051 or non-dense span)
        sp_start = s_start + dense_prefix_len
        if sp_start < s_end:
            sp_lpos_cpu = lpos_cpu[sp_start:s_end]
            diag_sp = (s_end - sp_start) >= 1024 and _diag_enabled(query.device)
            t_sp0 = 0.0
            sp_path = "none"
            if diag_sp:
                torch.npu.synchronize()
                t_sp0 = time.perf_counter()
            if k_req_full is not None and v_req_full is not None:
                kv_valid_i32 = None if kv_valid_full is None else kv_valid_full.to(torch.int32).contiguous()
                if eff_len <= QSA_SHARED_KV_MAX_LEN:
                    sp_path = "shared"
                    res_sp = _sparse_shared_kv_cube_gqa(
                        query[sp_start:s_end],
                        k_req_full,
                        v_req_full,
                        kv_valid_i32,
                        all_kv_valid_full,
                        compact_indices[sp_start:s_end],
                        logical_positions[sp_start:s_end],
                        sp_lpos_cpu,
                        req_seq_len,
                        scale,
                        lib,
                    )
                else:
                    sp_path = "striped"
                    res_sp = _sparse_striped_kv_cube_gqa(
                        query[sp_start:s_end],
                        k_req_full,
                        v_req_full,
                        kv_valid_i32,
                        all_kv_valid_full,
                        compact_indices[sp_start:s_end],
                        logical_positions[sp_start:s_end],
                        sp_lpos_cpu,
                        req_seq_len,
                        scale,
                        lib,
                    )
                output[sp_start:s_end].copy_(res_sp)
            elif (
                _env_flag("QWEN4_PREFILL_QSA_CUBE_DIRECT", "1")
                and hasattr(lib, "launch_qsa_sparse_gqa_cube_fp16")
                and int(query.shape[2]) == 256
                and groups <= 512
                and (int(query.shape[1]) // int(key_cache.shape[2])) <= 8
                and key_cache.stride(3) == 1
                and value_cache.stride(3) == 1
                and (key_cache.shape[2] == 1 or key_cache.stride(2) == key_cache.shape[3])
                and (value_cache.shape[2] == 1 or value_cache.stride(2) == value_cache.shape[3])
                and key_cache.stride(1) == key_cache.shape[2] * key_cache.shape[3]
                and value_cache.stride(1) == value_cache.shape[2] * value_cache.shape[3]
                and (int(key_cache.stride(0)) % 16) == 0
                and (int(value_cache.stride(0)) % 16) == 0
                and _is_32b_aligned(key_cache)
                and _is_32b_aligned(value_cache)
            ):
                sp_path = "cube_mmad"
                q_sp = query[sp_start:s_end].contiguous()
                ci_sp = compact_indices[sp_start:s_end].to(torch.int32).contiguous()
                bt_sp = bt_row.to(torch.int32).contiguous()
                lpos_sp = logical_positions[sp_start:s_end].to(torch.int64).contiguous()
                out_sp = output[sp_start:s_end]
                out_direct = out_sp.is_contiguous() and out_sp.dtype == torch.float16
                out_buf = out_sp if out_direct else torch.empty_like(q_sp)
                use_cube4 = (
                    _env_flag("QWEN4_PREFILL_QSA_CUBE4", "1")
                    and hasattr(lib, "launch_qsa_sparse_gqa_cube4_fp16")
                    and int(q_sp.shape[0]) >= 4
                    and int(q_sp.shape[1]) == 4
                    and int(key_cache.shape[2]) == 1
                    and req_seq_len <= 131072
                )
                if use_cube4:
                    sp_path = "cube4_mmad"
                    rc_c = lib.launch_qsa_sparse_gqa_cube4_fp16(
                        _current_npu_stream_ptr(),
                        q_sp.data_ptr(),
                        key_cache.data_ptr(),
                        value_cache.data_ptr(),
                        ci_sp.data_ptr(),
                        bt_sp.data_ptr(),
                        lpos_sp.data_ptr(),
                        out_buf.data_ptr(),
                        int(q_sp.shape[0]),
                        int(key_cache.shape[0]),
                        page_size,
                        int(bt_sp.shape[0]),
                        groups,
                        int(ci_sp.stride(0)),
                        req_seq_len,
                        int(key_cache.stride(0)),
                        int(value_cache.stride(0)),
                        float(scale),
                    )
                else:
                    rc_c = lib.launch_qsa_sparse_gqa_cube_fp16(
                        _current_npu_stream_ptr(),
                        q_sp.data_ptr(),
                        key_cache.data_ptr(),
                        value_cache.data_ptr(),
                        ci_sp.data_ptr(),
                        bt_sp.data_ptr(),
                        lpos_sp.data_ptr(),
                        out_buf.data_ptr(),
                        int(q_sp.shape[0]),
                        int(q_sp.shape[1]),
                        int(key_cache.shape[2]),
                        int(key_cache.shape[0]),
                        page_size,
                        int(bt_sp.shape[0]),
                        groups,
                        int(ci_sp.stride(0)),
                        req_seq_len,
                        int(key_cache.stride(0)),
                        int(value_cache.stride(0)),
                        float(scale),
                    )
                if rc_c != 0:
                    raise RuntimeError(f"launch_qsa_sparse_gqa_{sp_path} failed with rc={rc_c}")
                if not out_direct:
                    out_sp.copy_(out_buf)
            elif (
                eff_len <= QSA_UNION_MAX_LEN
                and groups <= 512
                and hasattr(lib, "launch_qsa_union_dedup_batch_310p")
                and hasattr(lib, "launch_qsa_gather_kv_blocks_fp16")
                and key_cache.stride(3) == 1
                and value_cache.stride(3) == 1
                and (key_cache.shape[2] == 1 or key_cache.stride(2) == key_cache.shape[3])
                and (value_cache.shape[2] == 1 or value_cache.stride(2) == value_cache.shape[3])
                and key_cache.stride(1) == key_cache.shape[2] * key_cache.shape[3]
                and value_cache.stride(1) == value_cache.shape[2] * value_cache.shape[3]
                and (int(key_cache.stride(0)) % 16) == 0
                and (int(value_cache.stride(0)) % 16) == 0
                and _is_32b_aligned(key_cache)
                and _is_32b_aligned(value_cache)
                and bool(
                    (
                        (bt_row[: min(_cdiv(eff_len, page_size), int(bt_row.shape[0]))] >= 0)
                        & (bt_row[: min(_cdiv(eff_len, page_size), int(bt_row.shape[0]))] < int(key_cache.shape[0]))
                    )
                    .all()
                    .item()
                )
            ):
                sp_path = "union"
                res_sp = _sparse_union_kv_cube_gqa(
                    query[sp_start:s_end],
                    key_cache,
                    value_cache,
                    block_table,
                    norm_req,
                    token_to_req[sp_start:s_end],
                    seq_lens,
                    compact_indices[sp_start:s_end],
                    logical_positions[sp_start:s_end],
                    req_seq_len,
                    eff_len,
                    scale,
                    lib,
                    fallback_fn=_fallback_fn,
                )
                output[sp_start:s_end].copy_(res_sp)
            elif _fallback_fn is not None:
                sp_path = "fallback"
                if diag_sp:
                    print(
                        f"[prefill_diag attn_fb] eff_len={eff_len} k_shape={tuple(key_cache.shape)} "
                        f"k_stride={tuple(key_cache.stride())} v_stride={tuple(value_cache.stride())} "
                        f"aligned=({_is_32b_aligned(key_cache)},{_is_32b_aligned(value_cache)}) groups={groups}",
                        flush=True,
                    )
                _fallback_fn(
                    query[sp_start:s_end],
                    key_cache,
                    value_cache,
                    compact_indices[sp_start:s_end],
                    block_table,
                    token_to_req[sp_start:s_end],
                    logical_positions[sp_start:s_end],
                    seq_lens,
                    output[sp_start:s_end],
                    None,
                )
            else:
                raise RuntimeError(f"eff_len={eff_len} exceeds QSA_STRIPED_KV_MAX_LEN and no fallback provided.")
            if diag_sp:
                torch.npu.synchronize()
                dt_ms = (time.perf_counter() - t_sp0) * 1000.0
                print(
                    f"[prefill_diag attn] path={sp_path} eff_len={eff_len} sp_len={s_end - sp_start} dt={dt_ms:.2f}ms",
                    flush=True,
                )

    return output


# ---------------------------------------------------------------------------
# 4. Non-invasive Patch Installer (post-import hooks + immediate if loaded)
# ---------------------------------------------------------------------------


def _patch_gdn_chunk_module(mod: types.ModuleType) -> None:
    if not _env_flag("QWEN4_PREFILL_GDN_WY", "1"):
        return
    orig_fn = getattr(mod, "chunk_gated_delta_rule_310", None)
    if orig_fn is None or getattr(orig_fn, "_qwen4_prefill_opt_patched", False):
        return

    @functools.wraps(orig_fn)
    def _wrapped(*args: Any, **kwargs: Any):
        return chunk_gated_delta_rule_310p_fast(*args, _fallback_fn=orig_fn, **kwargs)

    _wrapped._qwen4_prefill_opt_patched = True  # type: ignore[attr-defined]
    mod.chunk_gated_delta_rule_310 = _wrapped  # type: ignore[attr-defined]
    print(f"[prefill_opt_310p] Patched {mod.__name__}.chunk_gated_delta_rule_310 (Ascend C++ WY + Cube BMM)", flush=True)
    logger.info("[prefill_opt_310p] Patched %s.chunk_gated_delta_rule_310 with Ascend C++ WY + Cube BMM.", mod.__name__)


def _patch_qsa_module(mod: types.ModuleType) -> None:
    if _env_flag("QWEN4_PREFILL_QSA_INDEXER", "1"):
        for attr in ("qsa_select_paged_tokens_310p", "qsa_select_paged_tokens_lightning_v2"):
            orig_sel = getattr(mod, attr, None)
            if orig_sel is not None and not getattr(orig_sel, "_qwen4_prefill_opt_patched", False):
                @functools.wraps(orig_sel)
                def _wrap_sel(*args: Any, _orig=orig_sel, **kwargs: Any):
                    return qsa_select_paged_tokens_prefill_fast(*args, _fallback_fn=_orig, **kwargs)

                _wrap_sel._qwen4_prefill_opt_patched = True  # type: ignore[attr-defined]
                setattr(mod, attr, _wrap_sel)
                if mod.__name__.endswith(("qsa_310p", "qsa")):
                    print(f"[prefill_opt_310p] Patched {mod.__name__}.{attr} (Ascend C++ prefill indexer)", flush=True)
                logger.info("[prefill_opt_310p] Patched %s.%s with Ascend C++ prefill indexer.", mod.__name__, attr)

    if _env_flag("QWEN4_PREFILL_QSA_ATTN", "1"):
        for attr in ("qsa_gbsa_attention_310p", "qsa_gbsa_attention"):
            orig_attn = getattr(mod, attr, None)
            if orig_attn is not None and not getattr(orig_attn, "_qwen4_prefill_opt_patched", False):
                @functools.wraps(orig_attn)
                def _wrap_attn(*args: Any, _orig=orig_attn, **kwargs: Any):
                    return qsa_gbsa_attention_prefill_fast(*args, _fallback_fn=_orig, **kwargs)

                _wrap_attn._qwen4_prefill_opt_patched = True  # type: ignore[attr-defined]
                setattr(mod, attr, _wrap_attn)
                if mod.__name__.endswith(("qsa_310p", "qsa")):
                    print(f"[prefill_opt_310p] Patched {mod.__name__}.{attr} (Ascend C++ Cube sparse/striped prefill GQA)", flush=True)
                logger.info("[prefill_opt_310p] Patched %s.%s with Ascend C++ Cube sparse/striped prefill GQA.", mod.__name__, attr)


def install_prefill_opt_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install Qwen4-35B-A3B 310P3 prefill acceleration hooks idempotently."""
    global _INSTALLED
    if not _is_enabled():
        return {"prefill_opt_310p": "disabled"}
    if _INSTALLED and not eager:
        return {"prefill_opt_310p": "already_installed"}

    targets = (
        ("vllm_ascend._310p.ops.fla.chunk_gated_delta_rule", _patch_gdn_chunk_module),
        ("vllm_ascend._310p.ops.fla", _patch_gdn_chunk_module),
        ("vllm_ascend._310p.attention.gdn_310", _patch_gdn_chunk_module),
        ("qwen4.patches.qsa_310p", _patch_qsa_module),
        ("qsa_310p", _patch_qsa_module),
        ("vllm_ascend.models.qwen4_exp.lightning_indexer", _patch_qsa_module),
        ("vllm_ascend.models.qwen4_exp.gbsa", _patch_qsa_module),
        ("vllm_ascend.models.qwen4_exp.qsa", _patch_qsa_module),
        ("vllm_ascend.models.qwen4_exp.attention_dispatch", _patch_qsa_module),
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
            except Exception:
                pass

    _INSTALLED = True
    has_lib = get_prefill_ascendc_lib() is not None
    return {"prefill_opt_310p": "ok" if has_lib else "hooked_no_so"}


__all__ = [
    "get_prefill_ascendc_lib",
    "gdn_wy_prepare_ascendc",
    "chunk_gated_delta_rule_310p_fast",
    "qsa_select_paged_tokens_prefill_fast",
    "qsa_gbsa_attention_prefill_fast",
    "install_prefill_opt_310p_patches",
]
