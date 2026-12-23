# SPDX-License-Identifier: Apache-2.0
"""Explicit, opt-in Muse TP4 ops. Warm up in eager before graph capture.

No writes to inputs, host tensor reads, or implicit dtype/layout conversions.
Call from eager or FULL_DECODE_ONLY (not a torch.compile graph).
"""

import ctypes as C
from functools import lru_cache
import os
import struct
from pathlib import Path

import torch

_DIR = Path(os.getenv("MUSE_KERNEL_DIR", Path(__file__).parent / "build")).resolve()
_FAST_RMS = os.getenv("MUSE_RMS_FAST") == "1"
_OVERLAP_SWA = os.getenv("MUSE_OVERLAP_SWA") == "1"


@lru_cache(None)
def _fn(name, types):
    lib = name if name in ("mm", "attention", "qbm", "swiglu") else "vector"
    if name == "mm_nd":
        lib = "mm"
    elif name == "rms_fast":
        lib, name = "rms_fast", "rms"
    elif name == "attention_overlap":
        lib, name = "attention_overlap", "attention"
    fn = getattr(C.CDLL(str(_DIR / f"libmuse_{lib}.so")), "launch_muse_" + name)
    fn.argtypes = [C.c_void_p, *types]
    fn.restype = C.c_int
    return fn


def _launch(name, tensors, *scalars):
    device = tensors[0].device
    if device.type != "npu" or any(
        t is not None and t.device != device for t in tensors
    ):
        raise ValueError("All inputs must be on the same NPU")
    if torch.npu.current_device() != device.index:
        raise ValueError("Expected the current NPU")
    types = (C.c_void_p,) * len(tensors) + tuple(
        C.c_float if isinstance(v, float) else C.c_uint32 for v in scalars
    )
    fn = _fn(name, types)
    args = [None if t is None else t.data_ptr() for t in tensors]
    # Requery stream after all torch_npu ops: flush the host task queue.
    rc = fn(int(torch.npu.current_stream().npu_stream), *args, *scalars)
    if rc:
        raise ValueError(f"{name} rejected parameters, rc={rc}")


def _nd(t, shape, dtype=torch.float16, alignment=32, formats=(0, 2)):
    if (
        t.device.type != "npu"
        or t.dtype != dtype
        or t.shape != shape
        or not t.is_contiguous()
        or not t.numel()
        or t.data_ptr() % alignment
    ):
        raise ValueError(
            f"Expected contiguous NPU {dtype} {shape}, {alignment}-byte aligned"
        )
    import torch_npu

    if torch_npu.get_npu_format(t) not in formats:
        raise ValueError(f"Expected one of these NPU storage formats: {formats}")


def qk(qkv, cos_sin=None, scale=3.87, eps=1e-5):
    """Weightless QK RMS, query pre-scale and optional NeoX cos|sin per token."""
    n = qkv.size(0)
    _nd(qkv, (n, 1280))
    if cos_sin is not None:
        _nd(cos_sin, (n, 128))
    q, k, v = (qkv.new_empty((n, d)) for d in (1024, 128, 128))
    # 310P torch scalar multiplication rounds scale to the input dtype.
    # 3.87 becomes 3.869140625 before multiplying the normalized query.
    scale_fp16 = struct.unpack("e", struct.pack("e", scale))[0]
    _launch("qk", (qkv, cos_sin, q, k, v), n, scale_fp16, float(eps))
    return q, k, v


def rms(x, weight=None, eps=1e-5, offset=0, residual=None, *, out=None):
    """FP32 RMS then FP16 cast and optional FP16 residual addition.

    Sandwich layers use offset=1, post-norm eps=1e-8, pre-norm eps=1e-5.
    Use weight=None for embeddings and offset=0 for the final norm.
    """
    _nd(x, (x.size(0), 6656))
    if weight is not None:
        _nd(weight, (6656,))
    if residual is not None:
        _nd(residual, x.shape)
    if out is None:
        y = torch.empty_like(x)
    else:
        _nd(out, x.shape)
        y = out
    fast = _FAST_RMS and 512 <= x.size(0) <= 4096 and not torch.npu.is_current_stream_capturing()
    _launch("rms_fast" if fast else "rms", (x, weight, residual, y),
            x.size(0), float(eps), float(offset))
    return y


def gate(x, gate):
    """Multiply attention output by the elementwise sigmoid of output_gate_proj."""
    _nd(x, (x.size(0), 1024))
    _nd(gate, x.shape)
    y = torch.empty_like(x)
    _launch("gate", (x, gate, y), x.size(0))
    return y


def softcap(logits):
    """FP32, includes output_multiplier. Pass unscaled finite logits."""
    _nd(logits, logits.shape, torch.float32)
    if logits.numel() > 0x7FFFFFFF or logits.numel() % 8:
        raise ValueError("Expected <= INT_MAX, 8-aligned number of logits")
    y = torch.empty_like(logits)
    _launch("softcap", (logits, y), logits.numel())
    return y


@lru_cache(None)
def _zero_page(device):
    return torch.zeros(64 * 128, dtype=torch.float16, device=device)


def attention(q, k_cache, v_cache, block_table, seq_len, window):
    """Causal NZ64/128 KV attention for a uniform batch, including chunked prefill.

    Q: [B*R,1024] already pre-scaled (see qk), 1 <= R <= 4096.
    Cache: [capacity,8,64|128,16], includes the current R tokens. Logical page
    indices in int32[B,width] are absolute even for SWA. seq_len: int32[B]
    on the current device, includes R. Invalid/padded requests return zeros.
    """
    _nd(q, (q.size(0), 1024))
    page_size = k_cache.size(2)
    if page_size not in (64, 128):
        raise ValueError("Expected NZ64 or NZ128")
    # v0.34 MRv2 allocates each cache directly in NZ29. Because the final
    # extent is exactly 16 and page_size is a multiple of 16, its physical
    # order equals the prepacked ND/NCHW representation used by CPU staging.
    _nd(k_cache, (k_cache.size(0), 8, page_size, 16), formats=(0, 2, 29, 30))
    _nd(v_cache, k_cache.shape, formats=(0, 2, 29, 30))
    b = seq_len.numel()
    _nd(seq_len, (b,), torch.int32, 4)
    if block_table.ndim == 1 and b == 1:
        block_table = block_table.unsqueeze(0)
    _nd(block_table, (b, block_table.size(-1)), torch.int32)
    if (
        q.size(0) % b
        or window not in (0, 2048)
        or b > 128
        or k_cache.size(0) > 131072
        or block_table.size(1) > 8192
        or q.size(0) > 4096 * b
    ):
        raise ValueError("Unsupported paged attention dimensions/window")
    out = torch.empty_like(q)
    overlap = (_OVERLAP_SWA and window == 2048 and b == 1 and q.size(0) >= 512
               and not torch.npu.is_current_stream_capturing())
    _launch(
        "attention_overlap" if overlap else "attention",
        (q, k_cache, v_cache, block_table, seq_len, out, _zero_page(q.device)),
        k_cache.size(0),
        block_table.size(1),
        b,
        q.size(0) // b,
        int(window),
        page_size,
    )
    return out


def mm(x, w, ws, xs):
    """INT8 ND/NZ29 [M,K] @ NZ29 [N,K].T. Per-channel and per-token scales."""
    import torch_npu

    m, k = x.shape
    n = w.size(1)
    if (
        m not in (8, 16, 32)
        or w.shape != (k, n)
        or x.stride() != (k, 1)
        or w.stride() != (1, k)
        or xs.shape != (m,)
        or xs.stride(0) not in (1, 8)
    ):
        raise ValueError("Expected NZ inputs and token scale stride 1/8")
    _nd(ws, (n,), torch.float32)
    packed = torch_npu.get_npu_format(x) == 29
    if not packed:
        _nd(x, (m, k), torch.int8)
    for t, size in (
        (x, (max(16, m) if packed else m) * k),
        (w, k * n),
        (xs, xs.stride(0) * m * 4),
    ):
        if (
            t.device.type != "npu"
            or t.storage_offset()
            or t.data_ptr() % 32
            or t.untyped_storage().nbytes() != size
        ):
            raise ValueError("Wrong NZ/token scale storage")
        if t is xs:
            if t.dtype != torch.float32 or torch_npu.get_npu_format(t) not in (0, 2):
                raise ValueError("Expected FP32 ND token scales")
        elif t.dtype != torch.int8 or (t is w and torch_npu.get_npu_format(t) != 29):
            raise ValueError("Expected INT8 NZ format 29")
    out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    _launch("mm" if packed else "mm_nd", (x, w, ws, xs, out), m, k, n, xs.stride(0))
    return out
