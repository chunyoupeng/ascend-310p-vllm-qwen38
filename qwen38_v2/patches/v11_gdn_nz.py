# SPDX-License-Identifier: Apache-2.0
"""Eager TP4 GDN half-steps only. A packed QKVZ is never sliced as ND."""
import ctypes as ct
from functools import lru_cache
import logging
import os

logger = logging.getLogger(__name__)


@lru_cache(None)
def _load(kind):
    import torch_npu as npu
    path = os.environ[f'QWEN38_V11_{kind}_LIB']
    if not os.path.isabs(path):
        raise ValueError('v11 GDN NZ libraries require absolute paths')
    lib = ct.CDLL(path)
    p, u = ct.c_void_p, ct.c_uint32
    if kind == 'CONV_NZ':
        fn = lib.launch_gdn_v11_conv_nz
        fn.argtypes = [p] * 7 + [u] * 4
        fn.restype = ct.c_int
        ex = getattr(lib, 'launch_gdn_v11_conv_nz_ex', None)
        if ex is not None:
            ex.argtypes = [p] * 7 + [u] * 6 + [p]
            ex.restype = ct.c_int
        logger.warning('[V11-GDN-NZ] %s loaded %s (ex=%d)', kind, path, int(ex is not None))
        return npu, fn, ex
    elif kind == 'GDN_NORM':
        fn = lib.launch_gdn_v11_norm
        fn.argtypes = [p] * 6 + [u, u, ct.c_float, u, u]
        fn.restype = ct.c_int
        logger.warning('[V11-GDN-NZ] %s loaded %s', kind, path)
        return npu, fn, None
    else:
        raise ValueError(kind)


def _check(torch, npu, x, ref, shape, dtype, nz=False):
    if (x.device != ref.device or x.dtype != dtype or x.shape != shape
            or (shape != (1,) and x.data_ptr() % 32)
            or not x.is_contiguous() or npu.get_npu_format(x) not in ((29,) if nz else (0, 2))
            or (nz and (x.storage_offset() or x.untyped_storage().nbytes() != x.numel()*x.element_size()))):
        raise ValueError(f'invalid GDN tensor: expected {shape} {dtype} packed={nz}')


def _guard(torch, x, *, align: int = 64):
    if (x.device.type != 'npu' or not (align <= x.shape[0] <= 2048 and x.shape[0] % align == 0)
            or x.device.index != torch.npu.current_device()
            or torch.npu.is_current_stream_capturing() or torch.compiler.is_compiling()):
        raise ValueError(f'v11 GDN requires eager, uncaptured {align}-aligned half-steps <=2048')


def quant(torch, core, z, norm_weight, eps, act, *, nz=True):
    """Return [M,1536] INT8 (NZ by default), and contiguous FP32 scales.

    z is an ND view [M,12,128] or the **whole** NZ [M,4096] QKVZ.
    """
    _guard(torch, core, align=64)
    npu, fn, _ = _load('GDN_NORM')
    m = core.shape[0]
    _check(torch, npu, core, core, (m, 12, 128), torch.float16)
    # Same rounding as the v5 binding if the loaded norm parameter is FP32.
    if norm_weight.dtype != torch.float16 or not norm_weight.is_contiguous():
        norm_weight = norm_weight.to(torch.float16).contiguous()
    _check(torch, npu, norm_weight, core, (128,), torch.float16)
    if z.ndim == 2:
        _check(torch, npu, z, core, (m, 4096), torch.float16, True)
        pitch = 0
    else:
        if (z.device != core.device or z.dtype != torch.float16 or z.shape != core.shape
                or z.stride() not in ((4096, 128, 1), (1536, 128, 1)) or z.data_ptr() % 32
                or npu.get_npu_format(z) not in (0, 2)):
            raise ValueError('expected GDN Z view or full packed QKVZ')
        pitch = z.stride(0)
    opts = dict(dtype=torch.int8, device=core.device)
    q = (npu.empty_with_format((m, 1536), acl_format=29, **opts) if nz
         else torch.empty((m, 1536), **opts))
    _check(torch, npu, q, core, (m, 1536), torch.int8, nz)
    s = torch.empty(m, dtype=torch.float32, device=core.device)
    rc = fn(int(torch.npu.current_stream().npu_stream), core.data_ptr(), z.data_ptr(), norm_weight.data_ptr(),
            q.data_ptr(), s.data_ptr(), m, pitch, eps, act, int(nz))
    if rc:
        raise RuntimeError(f'v11 GDN norm returned {rc}')
    return q, s


def conv(torch, qkvz, w, state, idx, warm, *, true_rows: int | None = None,
         ckpt_row: int = 0, ckpt_slot=None):
    """v10-shaped views; advances conv strictly by true_rows (never reading NZ padding)."""
    _guard(torch, qkvz, align=64)
    npu, fn, ex = _load('CONV_NZ')
    nz_rows = qkvz.shape[0]
    m = nz_rows if true_rows is None else int(true_rows)
    if not (32 <= m <= nz_rows):
        raise ValueError(f'invalid true_rows={m} for nz_rows={nz_rows}')
    _check(torch, npu, qkvz, qkvz, (nz_rows, 4096), torch.float16, True)
    _check(torch, npu, w, qkvz, (4, 2560), torch.float16)
    if state.ndim != 3 or state.shape[0] < 1 or state.shape[1] < 3:
        raise ValueError('expected 3+ conv history rows')
    slots, hist = state.shape[:2]
    _check(torch, npu, state, qkvz, (slots, hist, 2560), torch.float16)
    _check(torch, npu, idx, qkvz, (1,), torch.int32)
    _check(torch, npu, warm, qkvz, (1,), torch.bool)
    if ckpt_row:
        if ckpt_row < 3 or ckpt_row > m or ckpt_slot is None:
            raise ValueError(f'invalid conv ckpt_row={ckpt_row} for true_rows={m}')
        _check(torch, npu, ckpt_slot, qkvz, (1,), torch.int32)
    out = torch.empty(m * 2560, device=qkvz.device, dtype=torch.float16)
    stream = int(torch.npu.current_stream().npu_stream)
    if m != nz_rows or ckpt_row:
        if ex is None:
            raise RuntimeError('v11_conv_nz DSO missing launch_gdn_v11_conv_nz_ex for padded/ckpt conv')
        rc = ex(stream, qkvz.data_ptr(), w.data_ptr(), state.data_ptr(),
                idx.data_ptr(), warm.data_ptr(), out.data_ptr(),
                m, nz_rows, 4096, slots, hist, ckpt_row,
                ckpt_slot.data_ptr() if ckpt_slot is not None else 0)
    else:
        rc = fn(stream, qkvz.data_ptr(), w.data_ptr(), state.data_ptr(),
                idx.data_ptr(), warm.data_ptr(), out.data_ptr(), m, 4096, slots, hist)
    if rc:
        raise RuntimeError(f'v11 GDN conv NZ returned {rc}')
    size = m * 512
    return (out[:size].view(1, m, 4, 128), out[size:2*size].view(1, m, 4, 128),
            out[2*size:].view(1, m, 12, 128))
