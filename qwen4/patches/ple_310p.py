# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 Triton-free Per-Layer N-gram Embedding (PLE) ops for Qwen4Exp.

Replaces every Triton kernel and BF16-hardcoded host UVA path used by Qwen4Exp
PLE on Ascend 310P3 (Atlas 300I Pro):

1. ``ple_ngram_ids`` (replaces ``vllm.models.qwen4_exp.common.ops.ple.ple_ngram_ids``):
   Pure ``torch_npu`` int64 hashing with exact ``torch.remainder`` wraparound.
2. ``ple_gate`` (replaces ``vllm.models.qwen4_exp.common.ops.ple.ple_gate`` and
   ``torch.ops.vllm.qwen4_exp_ple_gate``):
   Pure ``torch_npu`` FP32-accumulated grouped Gemma RMSNorm + signed-sqrt gate.
3. ``ple_conv_decode`` / ``ple_conv_prefill`` / ``ple_conv_spec`` / ``ple_conv``
   (replaces ``vllm_ascend.ops.triton_ple`` and ``vllm.models.qwen4_exp.common.ops.ple.ple_conv``):
   Pure ``torch_npu`` dilated depthwise short-conv with FP32 tap accumulation,
   ``NULL_BLOCK_ID`` safety, chunked prefill memory bounding, MTP rollback, and
   zero host-device synchronization for ``FULL_DECODE_ONLY`` ACLGraph replay.
4. ``AscendPLEHostEmbedding310P`` (replaces ``vllm_ascend.models.qwen4_exp.ple_embedding.AscendPLEHostEmbedding``
   and ``vllm_ascend.ops.triton.qwen4_exp.{ple_lookup, ple_lookup_quantized}``):
   Stores the ETP-sharded 20.5B PLE table in host CPU RAM (with optional POSIX
   ``SharedMemory`` across local DP replicas) in FP16, INT8 group-32 (keeping
   BOTH codes and scales in host RAM to save ~640 MB NPU HBM/card), or FP8
   E4M3FN + global scalar scale (via a 256-entry FP16 LUT).
   - Eager mode: fast CPU gather -> H2D copy in ``float16``.
   - ACLGraph capture mode (``FULL_DECODE_ONLY``): records
     ``aclrtMemcpyAsync(D2H)`` -> ``aclrtLaunchHostFunc`` -> ``aclrtMemcpyAsync(H2D)``
     using per-capture pinned staging buffers so graph capture and replay work
     with zero stream sync errors!
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import sys
import types
from functools import cache
from multiprocessing import shared_memory
from typing import Any, Literal, cast
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    from qwen4.patches.hc_310p import grouped_gemma_rmsnorm as _hc_grouped_gemma_rmsnorm
except ImportError:
    try:
        from hc_310p import grouped_gemma_rmsnorm as _hc_grouped_gemma_rmsnorm  # type: ignore[no-redef]
    except ImportError:
        _hc_grouped_gemma_rmsnorm = None  # type: ignore[assignment]

try:
    from qwen4.patches.moe_gdn_310p import (
        ple_conv_spec_ascendc as _ple_conv_spec_ascendc,
        ple_gate_ascendc as _ple_gate_ascendc,
    )
except ImportError:
    try:
        from moe_gdn_310p import (  # type: ignore[no-redef]
            ple_conv_spec_ascendc as _ple_conv_spec_ascendc,
            ple_gate_ascendc as _ple_gate_ascendc,
        )
    except ImportError:
        _ple_gate_ascendc = None  # type: ignore[assignment]
        _ple_conv_spec_ascendc = None  # type: ignore[assignment]

_PLE_CONV_ASCENDC_ENABLED: bool = (
    os.getenv("QWEN4_PLE_CONV_ASCENDC", "1").strip().lower() not in ("0", "false", "no", "off")
)

try:
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
except ImportError:
    NULL_BLOCK_ID = 0

logger = logging.getLogger(__name__)

PLE_GROUP_SIZE = 32
_PREFILL_TOKEN_CHUNK = 1024

# CANN aclrtMemcpyKind constants
_ACL_MEMCPY_HOST_TO_DEVICE = 1
_ACL_MEMCPY_DEVICE_TO_HOST = 2

_HOST_FUNC_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

__all__ = [
    "PLE_GROUP_SIZE",
    "ple_ngram_ids",
    "ple_gate",
    "ple_conv_decode",
    "ple_conv_prefill",
    "ple_conv_spec",
    "ple_conv",
    "HostPleLookup310P",
    "SharedCpuTable",
    "install_ple_310p_patches",
]


@cache
def _ascendcl_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.aclrtMemcpyAsync.restype = ctypes.c_int
    lib.aclrtLaunchHostFunc.argtypes = [
        ctypes.c_void_p,
        _HOST_FUNC_CB,
        ctypes.c_void_p,
    ]
    lib.aclrtLaunchHostFunc.restype = ctypes.c_int
    if hasattr(lib, "aclmdlRICaptureGetInfo"):
        lib.aclmdlRICaptureGetInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.aclmdlRICaptureGetInfo.restype = ctypes.c_int
    return lib


def _is_npu_stream_capturing(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    # 1. CANN ACL native capture-status query (works inside any torch.npu.graph block)
    try:
        lib = _ascendcl_lib()
        if hasattr(lib, "aclmdlRICaptureGetInfo"):
            status = ctypes.c_int(0)
            model_ri = ctypes.c_void_p(0)
            stream_ptr = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            rc = lib.aclmdlRICaptureGetInfo(stream_ptr, ctypes.byref(status), ctypes.byref(model_ri))
            if rc == 0:
                # ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE == 1
                return status.value == 1
    except Exception:
        pass
    # 2. torch.npu.is_current_stream_capturing() if available on newer torch_npu
    is_capturing_fn = getattr(torch.npu, "is_current_stream_capturing", None)
    if callable(is_capturing_fn):
        try:
            return bool(is_capturing_fn())
        except Exception:
            pass
    # 3. vLLM forward_context.capturing (set by ACLGraphWrapper during FULL capture)
    try:
        from vllm.forward_context import get_forward_context

        return bool(getattr(get_forward_context(), "capturing", False))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. N-gram ID Hashing (Triton-free pure torch_npu)
# ---------------------------------------------------------------------------
def ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hash flattened token chunks into per-head PLE vocabulary indices.

    Matches ``vllm.models.qwen4_exp.common.ops.ple.ple_ngram_ids`` bit-for-bit
    using pure PyTorch int64 ops with zero host-device synchronization.
    """
    input_ids = input_ids.reshape(-1)
    num_tokens = int(input_ids.shape[0])
    ctx_len = int(ngram_context.shape[1])
    ngram_heads = ctx_len * int(heads_per_ngram)
    device = input_ids.device

    if output is None:
        output = torch.empty((num_tokens, ngram_heads), dtype=torch.int64, device=device)

    if num_tokens == 0:
        return output

    num_reqs = int(query_start_loc.numel()) - 1
    qsl64 = query_start_loc.to(dtype=torch.int64)
    token_offsets = torch.arange(num_tokens, device=device, dtype=torch.int64)

    # Locate request index for each flattened token offset.
    if num_reqs <= 1:
        req = torch.zeros_like(token_offsets)
    else:
        req = torch.searchsorted(qsl64[1:], token_offsets, right=True).clamp(max=num_reqs - 1)
    request_start = qsl64[req]
    chunk_pos = token_offsets - request_start

    input_ids_64 = input_ids.to(dtype=torch.int64)
    mult = layer_multipliers.to(device=device, dtype=torch.int64)
    ctx64 = ngram_context.to(device=device, dtype=torch.int64)

    # Start every head with current_token * multiplier[0].
    mixed = (input_ids_64 * mult[0]).unsqueeze(1).expand(num_tokens, ngram_heads).clone()

    # Walk predecessors shift = 1 .. ctx_len (use 1-D index_select to avoid 310P AICPU aclnnIndex).
    ctx64_flat = ctx64.reshape(-1)
    crossed = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    eos_val = int(eos_token_id)
    for shift in range(1, ctx_len + 1):
        in_step = chunk_pos >= shift
        step_idx = (token_offsets - shift).clamp(min=0)
        step_token = input_ids_64.index_select(0, step_idx)

        ctx_col = (ctx_len - shift + chunk_pos).clamp(0, max(ctx_len - 1, 0))
        ctx_token = ctx64_flat.index_select(0, req * ctx_len + ctx_col)

        candidate = torch.where(in_step, step_token, ctx_token)
        candidate = torch.where(crossed, eos_val, candidate)
        crossed = crossed | (candidate == eos_val)

        term = (candidate * mult[shift]).unsqueeze(1)
        head_start = (shift - 1) * int(heads_per_ngram)
        if head_start == 0:
            mixed = torch.bitwise_xor(mixed, term)
        else:
            mixed = torch.cat((mixed[:, :head_start], torch.bitwise_xor(mixed[:, head_start:], term)), dim=1)

    sizes = ngram_heads_vocab_sizes.to(device=device, dtype=torch.int64).unsqueeze(0)
    offsets = ngram_heads_offsets.to(device=device, dtype=torch.int64).unsqueeze(0)
    # torch.remainder always produces values in [0, size - 1] for size > 0,
    # matching the negative-wraparound adjustment in the Triton kernel.
    ids = torch.remainder(mixed, sizes) + offsets
    output.copy_(ids)
    return output


# ---------------------------------------------------------------------------
# 2. PLE Gating & Normalization (Triton-free pure torch_npu)
# ---------------------------------------------------------------------------
def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PLE gated value and conv-input normalization in FP32 -> dtype.

    Matches ``vllm.models.qwen4_exp.common.ops.ple.ple_gate`` without Triton
    and with FP32 internal accumulation to avoid FP16 overflow on 310P3.
    """
    if key.dtype != value.dtype or key.dtype != hidden.dtype:
        raise ValueError("key, value, and hidden must have the same dtype")
    if key.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"PLE gate supports FP16/BF16/FP32 inputs, got {key.dtype}")

    num_tokens = int(hidden.shape[0])
    h = int(value.shape[-1])
    hc = int(hidden.shape[-1]) // h
    out_dtype = hidden.dtype
    eps = float(eps)

    if num_tokens == 0:
        return torch.empty_like(hidden), torch.empty_like(hidden)

    # Native Ascend C++ (dav-m200) single-launch UB-resident fused PLE gate (~7-10x faster, cos >= 0.999996)
    if hidden.device.type == "npu" and _ple_gate_ascendc is not None and not torch.compiler.is_compiling():
        cpp_res = _ple_gate_ascendc(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps)
        if cpp_res is not None:
            return cpp_res

    # Hardware-fused grouped Gemma RMSNorm via npu_rms_norm on 310P3 (FP32 internal variance),
    # keeping dot-product and signed-sqrt sigmoid gate in FP32 for numerical accuracy.
    if hidden.device.type == "npu" and _hc_grouped_gemma_rmsnorm is not None:
        k_n = _hc_grouped_gemma_rmsnorm(key, norm_key_w, eps, hc).reshape(num_tokens, hc, h).float()
        q_n = _hc_grouped_gemma_rmsnorm(hidden, norm_query_w, eps, hc).reshape(num_tokens, hc, h).float()
        d = (k_n * q_n).sum(dim=-1, keepdim=True) * (float(h) ** -0.5)
        g = torch.sigmoid(torch.sign(d) * torch.sqrt(d.abs().clamp(min=1e-6)))
        v = value.reshape(num_tokens, 1, h).float()
        gated = (g * v).to(out_dtype).reshape(num_tokens, hc * h)
        normed = _hc_grouped_gemma_rmsnorm(gated, norm_conv_w, eps, hc)
        return gated, normed

    k = key.reshape(num_tokens, hc, h).float()
    q = hidden.reshape(num_tokens, hc, h).float()
    nk = norm_key_w.reshape(1, hc, h).float()
    nq = norm_query_w.reshape(1, hc, h).float()
    ncw = norm_conv_w.reshape(1, hc, h).float()

    # Grouped Gemma RMSNorm on key and query (hidden)
    k_n = k * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + nk)
    q_n = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + nq)

    # Scaled dot product and signed-sqrt sigmoid gate per stream
    d = (k_n * q_n).sum(dim=-1, keepdim=True) * (float(h) ** -0.5)
    g = torch.sigmoid(torch.sign(d) * torch.sqrt(d.abs().clamp(min=1e-6)))

    # Broadcast value [T, 1, H] across HC streams
    v = value.reshape(num_tokens, 1, h).float()
    gated = (g * v).to(out_dtype)

    # Normalize gated output for short convolution input
    gf = gated.float()
    normed = (gf * torch.rsqrt(gf.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + ncw)).to(out_dtype)

    return gated.reshape(num_tokens, hc * h), normed.reshape(num_tokens, hc * h)


# ---------------------------------------------------------------------------
# 3. PLE Dilated Short Convolution (Triton-free pure torch_npu)
# ---------------------------------------------------------------------------
def _apply_conv_output_and_residuals(
    acc: torch.Tensor,
    out_ok: torch.Tensor,
    residual: torch.Tensor,
    outer_residual: torch.Tensor | None,
    row_indices: torch.Tensor | None,
) -> None:
    """Apply SiLU, mask invalid rows, optionally fuse residuals, and store in-place."""
    out_dtype = residual.dtype
    # Match eager/Triton boundary: materialize conv output to activation dtype before SiLU.
    conv = acc.to(out_dtype).float()
    y = F.silu(conv).to(out_dtype)
    conv_output = torch.where(out_ok.unsqueeze(1), y, torch.zeros_like(y))

    if outer_residual is not None:
        if row_indices is not None:
            res_cur = residual.index_select(0, row_indices)
            outer_cur = outer_residual.index_select(0, row_indices)
        else:
            res_cur = residual
            outer_cur = outer_residual
        ple_output = (res_cur + conv_output).to(out_dtype)
        ple_output = (outer_cur.float() + ple_output.float()).to(out_dtype)
    else:
        ple_output = conv_output

    if row_indices is not None:
        residual.index_copy_(0, row_indices, ple_output)
    else:
        residual.copy_(ple_output)


def ple_conv_decode(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Pure torch_npu decode short-conv with SD layout ``[slots, window, C]``."""
    del query_start_loc, num_accepted_tokens, spec_query_len
    C = int(inputs.shape[1])
    T = int(token_indices.numel()) if token_indices is not None else int(inputs.shape[0])
    K = int(conv_weights.shape[1])
    dilation = int(dilation)
    state_len = (K - 1) * dilation

    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    if T == 0:
        return

    device = inputs.device
    tok_map = token_indices.to(dtype=torch.int64) if token_indices is not None else None
    x_rows = inputs.index_select(0, tok_map) if tok_map is not None else inputs

    sid = state_indices[:T].to(device=device, dtype=torch.int64)
    state_ok = sid != NULL_BLOCK_ID
    sid_safe = torch.where(state_ok, sid, torch.zeros_like(sid))
    if has_initial_states is not None:
        has_init = has_initial_states[:T].to(device=device, dtype=torch.bool)
        read_state = state_ok & has_init
    else:
        read_state = state_ok

    # Gather [T, window, C] once and isolate base [T, state_len, C]
    cur_full = conv_state.index_select(0, sid_safe)
    cur_base = cur_full[:, :state_len, :]
    valid_base = torch.where(read_state.view(T, 1, 1), cur_base, torch.zeros_like(cur_base))

    # Dilated conv taps in FP32 (k = 0..K-2 from state, k = K-1 from current input)
    w = conv_weights.float()  # [C, K]
    acc = x_rows.float() * w[:, K - 1].unsqueeze(0)
    for k in range(K - 1):
        h = dilation * k
        acc = acc + valid_base[:, h, :].float() * w[:, k].unsqueeze(0)

    _apply_conv_output_and_residuals(acc, state_ok, residual, outer_residual, tok_map)

    # Shift state left by 1 and append decode input at state_len - 1
    if state_len > 0:
        x_in_state = x_rows.to(conv_state.dtype).unsqueeze(1)
        if state_len > 1:
            next_base = torch.cat((valid_base[:, 1:state_len, :], x_in_state), dim=1)
        else:
            next_base = x_in_state
        safe_base = torch.where(state_ok.view(T, 1, 1), next_base, cur_base)
        if conv_state.shape[1] == state_len:
            conv_state.index_copy_(0, sid_safe, safe_base)
        else:
            updated_full = torch.cat((safe_base, cur_full[:, state_len:, :]), dim=1)
            conv_state.index_copy_(0, sid_safe, updated_full)


def ple_conv_prefill(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Pure torch_npu packed-prefill short-conv with SD layout ``[slots, window, C]``."""
    if query_start_loc is None or has_initial_states is None:
        raise ValueError("query_start_loc and has_initial_states are required for prefill")

    C = int(inputs.shape[1])
    T = int(token_indices.numel()) if token_indices is not None else int(inputs.shape[0])
    K = int(conv_weights.shape[1])
    dilation = int(dilation)
    state_len = (K - 1) * dilation

    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    num_reqs = int(state_indices.numel())
    if T == 0 or num_reqs == 0:
        return

    device = inputs.device
    tok_map = token_indices.to(device=device, dtype=torch.int64) if token_indices is not None else None
    qsl64 = query_start_loc.to(device=device, dtype=torch.int64)
    total_real = qsl64[num_reqs]

    sid_reqs = state_indices.to(device=device, dtype=torch.int64)
    state_ok_reqs = sid_reqs != NULL_BLOCK_ID
    sid_safe_reqs = torch.where(state_ok_reqs, sid_reqs, torch.zeros_like(sid_reqs))
    has_init_reqs = has_initial_states[:num_reqs].to(device=device, dtype=torch.bool)
    read_state_reqs = state_ok_reqs & has_init_reqs

    # Gather initial states for all requests before any writeback (race-free).
    req_states_full = conv_state.index_select(0, sid_safe_reqs)
    req_states_base = req_states_full[:, :state_len, :]
    req_states_masked = torch.where(
        read_state_reqs.view(num_reqs, 1, 1),
        req_states_base,
        torch.zeros_like(req_states_base),
    )
    req_states_masked_flat = req_states_masked.reshape(num_reqs * state_len, C) if state_len > 0 else None

    w = conv_weights.float()  # [C, K]
    # Process tokens in chunks to bound peak activation memory on 21.5 GB 310P3.
    for t_start in range(0, T, _PREFILL_TOKEN_CHUNK):
        t_end = min(t_start + _PREFILL_TOKEN_CHUNK, T)
        t_idx = torch.arange(t_start, t_end, device=device, dtype=torch.int64)
        if num_reqs <= 1:
            r_of_t = torch.zeros_like(t_idx)
        else:
            r_of_t = torch.searchsorted(qsl64[1:], t_idx, right=True).clamp(max=num_reqs - 1)
        q_start_t = qsl64[r_of_t]
        j_t = t_idx - q_start_t
        in_range = t_idx < total_real
        out_ok_t = in_range & state_ok_reqs[r_of_t]

        chunk_T = t_end - t_start
        acc = torch.zeros((chunk_T, C), dtype=torch.float32, device=device)
        for k in range(K):
            h = j_t + dilation * k
            from_state = h < state_len

            if state_len > 0:
                h_state = h.clamp(0, state_len - 1)
                state_tap = req_states_masked_flat.index_select(0, r_of_t * state_len + h_state)
            else:
                state_tap = inputs.new_zeros((chunk_T, C))

            logical_in = (q_start_t + h - state_len).clamp(0, max(T - 1, 0))
            phys_in = tok_map[logical_in] if tok_map is not None else logical_in
            input_tap = inputs.index_select(0, phys_in)

            tap = torch.where(from_state.unsqueeze(1), state_tap, input_tap).float()
            acc = acc + tap * w[:, k].unsqueeze(0)

        out_rows = tok_map[t_start:t_end] if tok_map is not None else t_idx
        _apply_conv_output_and_residuals(acc, out_ok_t, residual, outer_residual, out_rows)

    # Separate state writeback per request (matching _ple_conv_writeback_kernel).
    if state_len > 0:
        q_starts = qsl64[:num_reqs]
        q_ends = qsl64[1 : num_reqs + 1]
        qlens = q_ends - q_starts  # [R]
        i_idx = torch.arange(state_len, device=device, dtype=torch.int64)  # [S]
        m = qlens.unsqueeze(1) + i_idx.unsqueeze(0)  # [R, S]
        from_state = m < state_len

        r_idx = torch.arange(num_reqs, device=device, dtype=torch.int64).unsqueeze(1)
        state_vals = req_states_masked_flat.index_select(
            0, (r_idx * state_len + m.clamp(0, state_len - 1)).reshape(-1)
        ).reshape(num_reqs, state_len, C)  # [R, S, C]

        logical_in = (q_starts.unsqueeze(1) + m - state_len).clamp(0, max(T - 1, 0))
        phys_in = tok_map[logical_in] if tok_map is not None else logical_in
        input_vals = inputs.index_select(0, phys_in.reshape(-1)).reshape(num_reqs, state_len, C).to(conv_state.dtype)

        new_base = torch.where(from_state.unsqueeze(-1), state_vals, input_vals)
        do_update = state_ok_reqs & (qlens > 0)
        safe_base = torch.where(do_update.view(num_reqs, 1, 1), new_base, req_states_base)

        if conv_state.shape[1] == state_len:
            conv_state.index_copy_(0, sid_safe_reqs, safe_base)
        else:
            updated_full = torch.cat((safe_base, req_states_full[:, state_len:, :]), dim=1)
            conv_state.index_copy_(0, sid_safe_reqs, updated_full)


def ple_conv_spec(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Pure torch_npu speculative (MTP) short-conv with draft-state rollback."""
    del has_initial_states
    if query_start_loc is None or num_accepted_tokens is None:
        raise ValueError("query_start_loc and num_accepted_tokens are required for spec decode")

    C = int(inputs.shape[1])
    T = int(token_indices.numel()) if token_indices is not None else int(inputs.shape[0])
    K = int(conv_weights.shape[1])
    dilation = int(dilation)
    spec_query_len = int(spec_query_len)
    state_len = (K - 1) * dilation
    state_width = state_len + spec_query_len - 1

    if conv_state.shape[2] != C or conv_state.shape[1] < state_width:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_width}"
        )
    num_reqs = int(state_indices.numel())
    if T == 0 or num_reqs == 0:
        return

    if (
        _PLE_CONV_ASCENDC_ENABLED
        and _ple_conv_spec_ascendc is not None
        and inputs.device.type == "npu"
        and not torch.compiler.is_compiling()
    ):
        if _ple_conv_spec_ascendc(
            inputs,
            residual,
            conv_state,
            conv_weights,
            state_indices,
            outer_residual,
            dilation=dilation,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            spec_query_len=spec_query_len,
            token_indices=token_indices,
            null_block_id=int(NULL_BLOCK_ID),
        ):
            return

    device = inputs.device
    tok_map = token_indices.to(device=device, dtype=torch.int64) if token_indices is not None else None
    qsl64 = query_start_loc.to(device=device, dtype=torch.int64)
    total_real = qsl64[num_reqs]

    sid_reqs = state_indices.to(device=device, dtype=torch.int64)
    state_ok_reqs = sid_reqs != NULL_BLOCK_ID
    sid_safe_reqs = torch.where(state_ok_reqs, sid_reqs, torch.zeros_like(sid_reqs))

    num_acc = num_accepted_tokens[:num_reqs].to(device=device, dtype=torch.int64)
    slot_off_reqs = (num_acc - 1).clamp(0, max(spec_query_len - 1, 0))

    # Gather full state snapshot before writeback (race-free across tokens of same req).
    req_states_full = conv_state.index_select(0, sid_safe_reqs)
    req_states_masked = torch.where(
        state_ok_reqs.view(num_reqs, 1, 1),
        req_states_full[:, :state_width, :],
        torch.zeros_like(req_states_full[:, :state_width, :]),
    )
    req_states_masked_flat = req_states_masked.reshape(num_reqs * state_width, C) if state_width > 0 else None

    t_idx = torch.arange(T, device=device, dtype=torch.int64)
    if num_reqs <= 1:
        r_of_t = torch.zeros_like(t_idx)
    else:
        r_of_t = torch.searchsorted(qsl64[1:], t_idx, right=True).clamp(max=num_reqs - 1)
    q_start_t = qsl64[r_of_t]
    j_t = t_idx - q_start_t
    in_range = t_idx < total_real
    slot_off_t = slot_off_reqs[r_of_t]

    w = conv_weights.float()
    acc = torch.zeros((T, C), dtype=torch.float32, device=device)
    for k in range(K):
        h = j_t + dilation * k
        from_state = h < state_len

        if state_width > 0:
            src_slot = (h + slot_off_t).clamp(0, state_width - 1)
            state_tap = req_states_masked_flat.index_select(0, r_of_t * state_width + src_slot)
        else:
            state_tap = inputs.new_zeros((T, C))

        logical_in = (q_start_t + h - state_len).clamp(0, max(T - 1, 0))
        phys_in = tok_map[logical_in] if tok_map is not None else logical_in
        input_tap = inputs.index_select(0, phys_in)

        tap = torch.where(from_state.unsqueeze(1), state_tap, input_tap).float()
        acc = acc + tap * w[:, k].unsqueeze(0)

    out_rows = tok_map if tok_map is not None else t_idx
    # Spec kernel uses out_ok = in_range (even when a new spec chunk has null prior state).
    _apply_conv_output_and_residuals(acc, in_range, residual, outer_residual, out_rows)

    # Separate spec writeback preserving unused tail for short/graph-padded chunks.
    if state_width > 0:
        q_starts = qsl64[:num_reqs]
        q_ends = qsl64[1 : num_reqs + 1]
        qlens = q_ends - q_starts  # [R]
        i_idx = torch.arange(state_width, device=device, dtype=torch.int64)  # [W]
        m = 1 + i_idx.unsqueeze(0)  # [1, W]
        from_state = m < state_len  # [1, W]
        do_write = (i_idx.unsqueeze(0) < (state_len + qlens.unsqueeze(1) - 1)) & state_ok_reqs.unsqueeze(1)

        src_slot = (slot_off_reqs.unsqueeze(1) + m).clamp(0, state_width - 1)
        r_idx = torch.arange(num_reqs, device=device, dtype=torch.int64).unsqueeze(1)
        state_vals = req_states_masked_flat.index_select(
            0, (r_idx * state_width + src_slot).reshape(-1)
        ).reshape(num_reqs, state_width, C)  # [R, W, C]

        logical_in = (q_starts.unsqueeze(1) + m - state_len).clamp(0, max(T - 1, 0))
        phys_in = tok_map[logical_in] if tok_map is not None else logical_in
        input_vals = inputs.index_select(0, phys_in.reshape(-1)).reshape(num_reqs, state_width, C).to(conv_state.dtype)

        candidate_vals = torch.where(from_state.unsqueeze(-1), state_vals, input_vals)
        existing_w = req_states_full[:, :state_width, :]
        safe_w = torch.where(do_write.unsqueeze(-1), candidate_vals, existing_w)

        if conv_state.shape[1] == state_width:
            conv_state.index_copy_(0, sid_safe_reqs, safe_w)
        else:
            updated_full = torch.cat((safe_w, req_states_full[:, state_width:, :]), dim=1)
            conv_state.index_copy_(0, sid_safe_reqs, updated_full)


def ple_conv(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    mode: Literal["decode", "spec", "prefill"],
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Unified dispatcher accepting either SD ``[slots, W, C]`` or DS ``[slots, C, W]`` state."""
    C = int(inputs.shape[1])
    # Upstream common/ops/ple.py passes DS [slots, C, W]; vllm_ascend passes SD [slots, W, C].
    is_ds = conv_state.shape[2] != C and conv_state.shape[1] == C
    if is_ds:
        # Work on a contiguous SD copy and write back to preserve exact DS layout.
        sd_state = conv_state.transpose(1, 2).contiguous()
    else:
        sd_state = conv_state

    if mode == "prefill":
        ple_conv_prefill(
            inputs,
            residual,
            sd_state,
            conv_weights,
            state_indices,
            outer_residual,
            dilation=dilation,
            query_start_loc=query_start_loc,
            has_initial_states=has_initial_states,
            token_indices=token_indices,
        )
    elif mode == "decode":
        ple_conv_decode(
            inputs,
            residual,
            sd_state,
            conv_weights,
            state_indices,
            outer_residual,
            dilation=dilation,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            has_initial_states=has_initial_states,
            spec_query_len=spec_query_len,
            token_indices=token_indices,
        )
    elif mode == "spec":
        ple_conv_spec(
            inputs,
            residual,
            sd_state,
            conv_weights,
            state_indices,
            outer_residual,
            dilation=dilation,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            has_initial_states=has_initial_states,
            spec_query_len=spec_query_len,
            token_indices=token_indices,
        )
    else:
        raise ValueError(f"Unsupported PLE short-conv mode: {mode}")

    if is_ds:
        conv_state.copy_(sd_state.transpose(1, 2))


# ---------------------------------------------------------------------------
# 4. Host-RAM PLE Table & ACLGraph-Safe Lookup Engine (FP16 / INT8 / FP8)
# ---------------------------------------------------------------------------
class SharedCpuTable:
    """POSIX SharedMemory-backed CPU tensor shared across local DP replicas.

    Does NOT call ``aclrtHostRegisterV2`` (unneeded on 310P3 because host lookup
    runs on the Kunpeng-920 CPU and transfers only the tiny selected rows).
    """

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, group: Any) -> None:
        self.group = group
        self.shm: shared_memory.SharedMemory | None = None
        self.tensor: torch.Tensor | None = None

        rows = int(shape[0])
        row_elems = int(torch.Size(shape[1:]).numel())
        elem_size = torch.empty((), dtype=dtype).element_size()
        size = rows * row_elems * elem_size

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
                self.shm = shared_memory.SharedMemory(create=True, size=size)
                payload = [self.shm.name]
            except Exception as exc:
                if self.shm is not None:
                    self.shm.unlink()
                    self.shm.close()
                    self.shm = None
                payload = [f"ERROR: {type(exc).__name__}: {exc}"]
        dist.broadcast_object_list(payload, src=leader, group=cpu_group)
        name = payload[0]
        if name is None or name.startswith("ERROR:"):
            raise RuntimeError(f"PLE shared CPU memory creation failed: {name}")

        error = None
        try:
            if self.shm is None:
                with patch("multiprocessing.resource_tracker.register", lambda *a, **kw: None):
                    self.shm = shared_memory.SharedMemory(name=name)
            try:
                cast(mmap.mmap, self.shm.buf.obj).madvise(mmap.MADV_HUGEPAGE, 0, size)
            except (AttributeError, OSError):
                pass
            self.tensor = torch.frombuffer(self.shm.buf, dtype=dtype, count=rows * row_elems).reshape(shape)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        errors: list[str | None] = [None] * group.world_size
        dist.all_gather_object(errors, error, group=cpu_group)
        dist.barrier(group=cpu_group)
        if group.rank_in_group == 0 and self.shm is not None:
            try:
                self.shm.unlink()
            except OSError:
                pass
        if any(e is not None for e in errors):
            self.close()
            raise RuntimeError(f"PLE shared CPU memory attach failed: {errors}")

    def close(self) -> None:
        self.tensor = None
        if self.shm is not None:
            self.shm.close()
            self.shm = None


class HostPleLookup310P:
    """Fast CPU host-RAM PLE gather supporting FP16, INT8 group-32, and FP8 LUT.

    Supports both eager NPU execution and ``NPUGraph`` / ``FULL_DECODE_ONLY``
    capture & replay via ``aclrtMemcpyAsync`` + ``aclrtLaunchHostFunc``.
    """

    def __init__(
        self,
        weight_cpu: torch.Tensor,
        *,
        vocab_start: int,
        vocab_end: int,
        output_dtype: torch.dtype = torch.float16,
        scale_cpu: torch.Tensor | None = None,
        group_size: int = PLE_GROUP_SIZE,
        fp8_global_scale: torch.Tensor | None = None,
    ) -> None:
        self.weight_cpu = weight_cpu
        self.scale_cpu = scale_cpu
        self.vocab_start = int(vocab_start)
        self.vocab_end = int(vocab_end)
        self._local_rows = min(max(0, self.vocab_end - self.vocab_start), int(weight_cpu.shape[0]))
        self.output_dtype = output_dtype
        self.group_size = int(group_size)
        self.embedding_dim = int(weight_cpu.shape[1])
        self._fp8_global_scale = fp8_global_scale
        self._fp8_lut_cpu: torch.Tensor | None = None
        # Pre-cache zero-copy NumPy int16 view for FP16/BF16 fast path (zero PyTorch dispatch!)
        self._w_i16_np: np.ndarray | None = None
        if weight_cpu.dtype == output_dtype and weight_cpu.element_size() == 2 and weight_cpu.is_contiguous():
            try:
                self._w_i16_np = weight_cpu.detach().view(torch.int16).numpy()
            except Exception:
                self._w_i16_np = None
        # Retain pinned staging buffers and ctypes callbacks for captured ACLGraphs.
        self._captured_entries: list[tuple[torch.Tensor, torch.Tensor, Any]] = []

    def invalidate_fp8_lut(self) -> None:
        self._fp8_lut_cpu = None

    def prewarm(self) -> None:
        """Pre-materialize host-side lookup metadata before ACLGraph capture."""
        if self.weight_cpu.dtype == torch.float8_e4m3fn:
            self._get_fp8_lut()

    def _get_fp8_lut(self) -> torch.Tensor:
        if self._fp8_lut_cpu is None:
            all_bytes = torch.arange(256, dtype=torch.uint8)
            fp8_vals = all_bytes.view(torch.float8_e4m3fn).float()
            if self._fp8_global_scale is not None:
                scale_val = float(self._fp8_global_scale.detach().cpu().float().reshape(-1)[0].item())
                fp8_vals = fp8_vals * scale_val
            self._fp8_lut_cpu = fp8_vals.to(dtype=self.output_dtype).contiguous()
        return self._fp8_lut_cpu

    @staticmethod
    def _skip_unowned_enabled() -> bool:
        return os.environ.get("QWEN4_PLE_SKIP_UNOWNED", "1").strip().lower() not in ("0", "false", "off", "no")

    def _gather_numpy_i16_fast(self, ids_np: np.ndarray, out_i16_np: np.ndarray) -> None:
        """Ultra-fast pure-NumPy C gather directly into pinned host buffer (~20 us for B=1)."""
        w_np = self._w_i16_np
        assert w_np is not None
        local = ids_np - self.vocab_start
        owned = (local >= 0) & (local < self._local_rows)
        if self._skip_unowned_enabled():
            owned_idx = np.flatnonzero(owned)
            n_owned = int(owned_idx.size)
            if n_owned == int(ids_np.size):
                np.take(w_np, local, axis=0, out=out_i16_np)
                return
            out_i16_np.fill(0)
            if n_owned == 0:
                return
            if n_owned <= 32:
                for idx in owned_idx:
                    out_i16_np[idx] = w_np[local[idx]]
            else:
                out_i16_np[owned_idx] = w_np[local[owned_idx]]
            return
        safe_local = np.where(owned, local, 0)
        np.take(w_np, safe_local, axis=0, out=out_i16_np)
        if not owned.all():
            out_i16_np[~owned] = 0

    def gather_cpu_into(self, flat_ids_cpu: torch.Tensor, out_cpu: torch.Tensor) -> None:
        """Gather ETP-owned rows for ``flat_ids_cpu [N]`` into ``out_cpu [N, D]``.

        Runs safely from CANN's ``aclrtLaunchHostFunc`` background C++ callback
        thread regardless of thread-local ``torch.inference_mode()`` state.
        """
        n = int(flat_ids_cpu.numel())
        if n == 0:
            return

        if self._w_i16_np is not None and out_cpu.is_contiguous() and out_cpu.element_size() == 2:
            ids_np = flat_ids_cpu.detach().numpy()
            out_i16_np = out_cpu.detach().view(torch.int16).numpy()
            self._gather_numpy_i16_fast(ids_np, out_i16_np)
            return

        with torch.inference_mode(True):
            owned = (flat_ids_cpu >= self.vocab_start) & (flat_ids_cpu < self.vocab_end)
            all_owned = bool(owned.all())
            w = self.weight_cpu

            def _gather_local(local_ids: torch.Tensor) -> torch.Tensor:
                m = int(local_ids.numel())
                if w.dtype == torch.int8 and self.scale_cpu is not None:
                    codes = w.index_select(0, local_ids).float()
                    scales = self.scale_cpu.index_select(0, local_ids).float()
                    num_groups = self.embedding_dim // self.group_size
                    deq = (codes.reshape(m, num_groups, self.group_size) * scales.unsqueeze(-1)).reshape(
                        m, self.embedding_dim
                    )
                    return deq.to(dtype=self.output_dtype)
                if w.dtype == torch.float8_e4m3fn:
                    lut = self._get_fp8_lut()
                    raw = w.view(torch.uint8).index_select(0, local_ids).to(dtype=torch.int64)
                    return lut[raw]
                if w.element_size() == 2:
                    gathered_t = w.view(torch.int16).index_select(0, local_ids).view(w.dtype)
                else:
                    gathered_t = w.index_select(0, local_ids)
                if gathered_t.dtype != self.output_dtype:
                    gathered_t = gathered_t.to(dtype=self.output_dtype)
                return gathered_t

            if all_owned:
                out_cpu.copy_(_gather_local(flat_ids_cpu - self.vocab_start))
                return

            if self._skip_unowned_enabled():
                out_cpu.zero_()
                owned_idx = torch.nonzero(owned, as_tuple=False).squeeze(-1)
                if int(owned_idx.numel()) > 0:
                    local_owned = flat_ids_cpu.index_select(0, owned_idx) - self.vocab_start
                    out_cpu.index_copy_(0, owned_idx, _gather_local(local_owned))
                return

            local = torch.where(owned, flat_ids_cpu - self.vocab_start, torch.zeros_like(flat_ids_cpu))
            gathered = _gather_local(local)
            gathered = torch.where(owned.unsqueeze(-1), gathered, torch.zeros_like(gathered))
            out_cpu.copy_(gathered)

    def lookup(self, input_ids: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        """Lookup rows for ``input_ids`` (on NPU or CPU) into ``output``."""
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if output is None:
            output = torch.empty(expected_shape, dtype=self.output_dtype, device=input_ids.device)
        elif tuple(output.shape) != expected_shape or output.dtype != self.output_dtype or output.device != input_ids.device:
            raise ValueError(
                f"PLE lookup output mismatch: expected {expected_shape} {self.output_dtype} on {input_ids.device}, "
                f"got {tuple(output.shape)} {output.dtype} on {output.device}"
            )

        n = int(input_ids.numel())
        if n == 0:
            return output

        if input_ids.device.type == "cpu":
            out_flat = output.reshape(n, self.embedding_dim)
            if out_flat.is_contiguous():
                self.gather_cpu_into(input_ids.reshape(-1).to(torch.int64), out_flat)
            else:
                tmp = torch.empty((n, self.embedding_dim), dtype=self.output_dtype)
                self.gather_cpu_into(input_ids.reshape(-1).to(torch.int64), tmp)
                output.copy_(tmp.reshape(expected_shape))
            return output

        # NPU path: check if currently capturing an ACLGraph (FULL_DECODE_ONLY).
        if _is_npu_stream_capturing(input_ids.device):
            self._lookup_npu_graph_capture(input_ids, output)
            return output

        # Eager NPU path: D2H ids -> CPU gather -> H2D embeddings.
        ids_cpu = input_ids.reshape(-1).to(device="cpu", dtype=torch.int64)
        out_cpu = torch.empty((n, self.embedding_dim), dtype=self.output_dtype)
        self.gather_cpu_into(ids_cpu, out_cpu)
        output.copy_(out_cpu.reshape(expected_shape), non_blocking=False)
        return output

    def _lookup_npu_graph_capture(self, input_ids: torch.Tensor, output: torch.Tensor) -> None:
        """Capture D2H -> aclrtLaunchHostFunc(CPU gather) -> H2D into current NPUGraph."""
        n = int(input_ids.numel())
        ids_dev = input_ids.reshape(-1)
        if ids_dev.dtype != torch.int64 or not ids_dev.is_contiguous():
            ids_dev = ids_dev.to(dtype=torch.int64).contiguous()

        out_was_contig = output.is_contiguous()
        out_dev = output if out_was_contig else torch.empty_like(output, memory_format=torch.contiguous_format)

        # Allocate pinned staging buffers as normal (non-inference) tensors so
        # CANN's background aclrtLaunchHostFunc thread can write into host_out
        # even when graph capture ran inside torch.inference_mode().
        with torch.inference_mode(False), torch.no_grad():
            host_ids = torch.empty((n,), dtype=torch.int64, pin_memory=True)
            host_out = torch.empty((n, self.embedding_dim), dtype=self.output_dtype, pin_memory=True)

        if self._w_i16_np is not None and host_out.element_size() == 2:
            host_ids_np = host_ids.numpy()
            host_out_i16_np = host_out.view(torch.int16).numpy()

            def _cb(_user_data: Any) -> None:
                self._gather_numpy_i16_fast(host_ids_np, host_out_i16_np)
        else:
            def _cb(_user_data: Any) -> None:
                with torch.inference_mode(True):
                    self.gather_cpu_into(host_ids, host_out)

        c_cb = _HOST_FUNC_CB(_cb)
        # Keep staging buffers and ctypes trampoline alive for the graph's lifetime.
        self._captured_entries.append((host_ids, host_out, c_cb))

        lib = _ascendcl_lib()
        stream_ptr = ctypes.c_void_p(torch.npu.current_stream().npu_stream)

        rc1 = lib.aclrtMemcpyAsync(
            ctypes.c_void_p(host_ids.data_ptr()),
            host_ids.nbytes,
            ctypes.c_void_p(ids_dev.data_ptr()),
            ids_dev.nbytes,
            _ACL_MEMCPY_DEVICE_TO_HOST,
            stream_ptr,
        )
        if rc1 != 0:
            raise RuntimeError(f"PLE graph capture D2H aclrtMemcpyAsync failed: rc={rc1}")

        rc2 = lib.aclrtLaunchHostFunc(stream_ptr, c_cb, None)
        if rc2 != 0:
            raise RuntimeError(f"PLE graph capture aclrtLaunchHostFunc failed: rc={rc2}")

        rc3 = lib.aclrtMemcpyAsync(
            ctypes.c_void_p(out_dev.data_ptr()),
            out_dev.nbytes,
            ctypes.c_void_p(host_out.data_ptr()),
            host_out.nbytes,
            _ACL_MEMCPY_HOST_TO_DEVICE,
            stream_ptr,
        )
        if rc3 != 0:
            raise RuntimeError(f"PLE graph capture H2D aclrtMemcpyAsync failed: rc={rc3}")

        if not out_was_contig:
            output.copy_(out_dev)

    def clear_captured(self) -> None:
        self._captured_entries.clear()


# ---------------------------------------------------------------------------
# 5. vLLM / vLLM-Ascend OOT Host Embedding & Monkey-Patch Installer
# ---------------------------------------------------------------------------
def _build_ascend_ple_host_embedding_310p_cls() -> type:
    """Construct AscendPLEHostEmbedding310P inheriting Qwen4ExpPLEPinnedHostEmbedding."""
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_engram_dp_group, get_etp_group, get_tp_group
    from vllm.distributed.parallel_state import in_the_same_node_as
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEEmbedding,
        Qwen4ExpPLEFp8EmbeddingMethod,
        Qwen4ExpPLEPinnedHostEmbedding,
    )
    from vllm_ascend.models.host_offload import register_host_offload_owner
    from vllm_ascend.models.qwen4_exp.ple_quant import AscendPLEQuantizedEmbeddingMethod

    class AscendPLEHostEmbedding310P(Qwen4ExpPLEPinnedHostEmbedding):
        """310P3 Triton-free, FP16-native host-RAM PLE embedding."""

        supports_prefetch = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._shared_table: SharedCpuTable | None = None
            self._shared_scale_table: SharedCpuTable | None = None
            self._lookup_engine: HostPleLookup310P | None = None

            method = kwargs.get("embedding_method")
            self._quantized = isinstance(method, AscendPLEQuantizedEmbeddingMethod)
            self._fp8_global = isinstance(method, Qwen4ExpPLEFp8EmbeddingMethod)
            self._mxfp8 = isinstance(method, AscendPLEQuantizedEmbeddingMethod) and method.mxfp8
            if self._mxfp8:
                raise NotImplementedError("MXFP8 PLE tables are not supported on Ascend 310P3; use FP16, INT8_SYM, or FP8")

            params_dtype = kwargs.get("params_dtype", torch.float16)
            if params_dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(f"Ascend 310P3 PLE host lookup requires FP16 or BF16 activations, got {params_dtype}")
            self._act_dtype = params_dtype
            self._scale_dtype = method.scale_dtype if self._quantized else None
            if self._quantized:
                if get_etp_group().world_size != get_tp_group().world_size:
                    raise ValueError("Quantized PLE host lookup requires ETP=TP")
                self._weight_dtype = method.weight_dtype
            elif self._fp8_global:
                self._weight_dtype = torch.float8_e4m3fn
            else:
                self._weight_dtype = params_dtype

            self._shared_group = None
            register_host_offload_owner(self)
            config = get_current_vllm_config().engram_config
            if config is not None and getattr(config, "dp_shared_memory", False):
                group = get_engram_dp_group()
                if group is not None and group.world_size > 1 and all(in_the_same_node_as(group.cpu_group)):
                    self._shared_group = group

            # Bypass CUDA UVA initializer while keeping ETP sharding & weight_loader.
            Qwen4ExpPLEEmbedding.__init__(self, *args, **kwargs)
            self._init_lookup_engine()

        def _init_lookup_engine(self) -> None:
            scale_cpu = getattr(self, "weight_scale", None) if self._quantized else None
            fp8_scale = getattr(self, "weight_scale", None) if self._fp8_global else None
            self._lookup_engine = HostPleLookup310P(
                self.weight,
                vocab_start=self.shard_indices.org_vocab_start_index,
                vocab_end=self.shard_indices.org_vocab_end_index,
                output_dtype=self._act_dtype,
                scale_cpu=scale_cpu,
                group_size=PLE_GROUP_SIZE,
                fp8_global_scale=fp8_scale,
            )

        def close_host_offload(self) -> None:
            if self._lookup_engine is not None:
                self._lookup_engine.clear_captured()
                self._lookup_engine = None
            if hasattr(self, "_parameters"):
                if "weight" in self._parameters:
                    self.register_parameter("weight", None)
                if self._quantized and "weight_scale" in self._parameters:
                    self.register_parameter("weight_scale", None)
            if self._shared_table is not None:
                self._shared_table.close()
                self._shared_table = None
            if self._shared_scale_table is not None:
                self._shared_scale_table.close()
                self._shared_scale_table = None

        def allocate_embedding_weight(
            self,
            num_embeddings: int,
            embedding_dim: int,
            dtype: torch.dtype,
        ) -> torch.Tensor:
            # Keep BOTH codes and group-32 scales in CPU host RAM on 310P3!
            is_scale = self._quantized and dtype == self._scale_dtype
            if self._shared_group is not None:
                tbl = SharedCpuTable((num_embeddings, embedding_dim), dtype, self._shared_group)
                if is_scale:
                    self._shared_scale_table = tbl
                else:
                    self._shared_table = tbl
                tensor = tbl.tensor
                assert tensor is not None
                if self._shared_group.rank_in_group == 0:
                    tensor.view(torch.uint8).zero_()
                dist.barrier(group=self._shared_group.cpu_group)
            else:
                tensor = torch.zeros((num_embeddings, embedding_dim), dtype=dtype, device="cpu")

            logger.info(
                "310P3 PLE CPU host storage (%s): %d rows x %d, dtype=%s, %.3f GiB per rank",
                "scale" if is_scale else "weight",
                num_embeddings,
                embedding_dim,
                dtype,
                tensor.numel() * tensor.element_size() / 1024**3,
            )
            return tensor

        def weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor, checkpoint_start: int | None = None) -> None:
            group = self._shared_group
            if group is None:
                super().weight_loader(param, loaded_weight, checkpoint_start)
                if self._lookup_engine is not None and self._fp8_global:
                    self._lookup_engine.invalidate_fp8_lut()
                return
            error = None
            if group.rank_in_group == 0:
                try:
                    super().weight_loader(param, loaded_weight, checkpoint_start)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            errors = [None] * group.world_size
            dist.all_gather_object(errors, error, group=group.cpu_group)
            if any(e is not None for e in errors):
                raise RuntimeError(f"310P3 PLE shared weight loading failed: {errors}")
            if self._lookup_engine is not None and self._fp8_global:
                self._lookup_engine.invalidate_fp8_lut()

        def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
            # Host lookup already converted FP16 / INT8*scale / FP8*global_scale -> output_dtype.
            return embeddings.to(output_dtype)

        def bind_file_shards(self) -> None:
            # Called by Qwen4ExpPLEEmbeddingMethod.process_weights_after_loading().
            if self._lookup_engine is not None:
                self._lookup_engine.invalidate_fp8_lut()
                self._lookup_engine.prewarm()

        def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
            raise NotImplementedError("PLE asynchronous prefetch is disabled on 310P3")

        def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
            raise NotImplementedError("PLE asynchronous prefetch is disabled on 310P3")

        def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
            return self.sync_lookup(ngram_ids)

        def _lookup(self, input_ids: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
            if self._lookup_engine is None or self.weight is None:
                raise RuntimeError("310P3 PLE host table has been closed")
            return self._lookup_engine.lookup(input_ids, output=output)

    return AscendPLEHostEmbedding310P


def _make_triton_ple_shim() -> types.ModuleType:
    mod = types.ModuleType("vllm_ascend.ops.triton_ple")
    mod.PLE_BLOCK_C = 512  # type: ignore[attr-defined]
    mod.PLE_NUM_WARPS = 8  # type: ignore[attr-defined]
    mod.ple_conv_decode = ple_conv_decode  # type: ignore[attr-defined]
    mod.ple_conv_prefill = ple_conv_prefill  # type: ignore[attr-defined]
    mod.ple_conv_spec = ple_conv_spec  # type: ignore[attr-defined]
    return mod


def _make_common_ops_ple_shim() -> types.ModuleType:
    mod = types.ModuleType("vllm.models.qwen4_exp.common.ops.ple")
    mod.ple_ngram_ids = ple_ngram_ids  # type: ignore[attr-defined]
    mod.ple_gate = ple_gate  # type: ignore[attr-defined]
    mod.ple_conv = ple_conv  # type: ignore[attr-defined]
    return mod


def _make_dummy_lookup_shim(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.PLE_GROUP_SIZE = PLE_GROUP_SIZE  # type: ignore[attr-defined]

    def _unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"{name} Triton UVA lookup is replaced by AscendPLEHostEmbedding310P on 310P3")

    mod.lookup = _unavailable  # type: ignore[attr-defined]
    mod.lookup_quantized = _unavailable  # type: ignore[attr-defined]
    return mod


def install_ple_310p_patches() -> None:
    """Install all Ascend 310P3 Triton-free PLE ops and host embedding backend.

    Safe to call either before or after importing ``vllm`` / ``vllm_ascend``.
    """
    # 1. Patch/intercept vllm.models.qwen4_exp.common.ops.ple
    common_ple_ops = sys.modules.get("vllm.models.qwen4_exp.common.ops.ple")
    if common_ple_ops is None:
        sys.modules["vllm.models.qwen4_exp.common.ops.ple"] = _make_common_ops_ple_shim()
    else:
        common_ple_ops.ple_ngram_ids = ple_ngram_ids  # type: ignore[attr-defined]
        common_ple_ops.ple_gate = ple_gate  # type: ignore[attr-defined]
        common_ple_ops.ple_conv = ple_conv  # type: ignore[attr-defined]

    # 2. Patch/intercept vllm_ascend.ops.triton_ple
    triton_ple = sys.modules.get("vllm_ascend.ops.triton_ple")
    if triton_ple is None:
        sys.modules["vllm_ascend.ops.triton_ple"] = _make_triton_ple_shim()
    else:
        triton_ple.ple_conv_decode = ple_conv_decode  # type: ignore[attr-defined]
        triton_ple.ple_conv_prefill = ple_conv_prefill  # type: ignore[attr-defined]
        triton_ple.ple_conv_spec = ple_conv_spec  # type: ignore[attr-defined]

    # 3. Intercept Triton PLE UVA lookup modules
    for mod_name in (
        "vllm_ascend.ops.triton.qwen4_exp.ple_lookup",
        "vllm_ascend.ops.triton.qwen4_exp.ple_lookup_quantized",
    ):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = _make_dummy_lookup_shim(mod_name)

    # 4. Patch already-imported upstream AMD ple_layer & vllm_ascend ple modules
    amd_ple_layer = sys.modules.get("vllm.models.qwen4_exp.amd.ple_layer")
    if amd_ple_layer is not None:
        needs_gate_reimpl = getattr(amd_ple_layer, "ple_gate", None) is not ple_gate
        amd_ple_layer.ple_ngram_ids = ple_ngram_ids  # type: ignore[attr-defined]
        amd_ple_layer.ple_gate = ple_gate  # type: ignore[attr-defined]
        amd_ple_layer.ple_conv = ple_conv  # type: ignore[attr-defined]
        # Re-register torch.ops.vllm.qwen4_exp_ple_gate only if it was bound to Triton
        if needs_gate_reimpl:
            try:
                lib = torch.library.Library("vllm", "IMPL")
                lib.impl("qwen4_exp_ple_gate", ple_gate, "PrivateUse1")
                lib.impl("qwen4_exp_ple_gate", ple_gate, "CPU")
            except Exception:
                pass

    va_ple = sys.modules.get("vllm_ascend.models.qwen4_exp.ple")
    if va_ple is not None:
        va_ple.ple_conv_decode = ple_conv_decode  # type: ignore[attr-defined]
        va_ple.ple_conv_prefill = ple_conv_prefill  # type: ignore[attr-defined]
        va_ple.ple_conv_spec = ple_conv_spec  # type: ignore[attr-defined]

    # 5. Register AscendPLEHostEmbedding310P as the OOT pinned host PLE embedding
    try:
        from vllm.model_executor.custom_op import op_registry_oot
        from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding

        host_cls = _build_ascend_ple_host_embedding_310p_cls()
        reg_name = Qwen4ExpPLEPinnedHostEmbedding.__name__
        host_cls.name = reg_name
        # Directly overwrite op_registry_oot so this is idempotent whether called
        # before or after vllm_ascend.models.qwen4_exp.ple_embedding is imported.
        op_registry_oot[reg_name] = host_cls

        # Also provide/patch vllm_ascend.models.qwen4_exp.ple_embedding module
        ple_emb_mod = sys.modules.get("vllm_ascend.models.qwen4_exp.ple_embedding")
        if ple_emb_mod is None:
            shim = types.ModuleType("vllm_ascend.models.qwen4_exp.ple_embedding")
            shim.AscendPLEHostEmbedding = host_cls  # type: ignore[attr-defined]
            shim.AscendPLEHostEmbedding310P = host_cls  # type: ignore[attr-defined]
            sys.modules["vllm_ascend.models.qwen4_exp.ple_embedding"] = shim
        else:
            ple_emb_mod.AscendPLEHostEmbedding = host_cls  # type: ignore[attr-defined]
            ple_emb_mod.AscendPLEHostEmbedding310P = host_cls  # type: ignore[attr-defined]
    except ImportError:
        # Standalone unit-test mode without vLLM installed.
        pass
