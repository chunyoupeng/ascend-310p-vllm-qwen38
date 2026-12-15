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
    elif kind == 'GDN_NORM':
        fn = lib.launch_gdn_v11_norm
        fn.argtypes = [p] * 6 + [u, u, ct.c_float, u, u]
    else:
        raise ValueError(kind)
    fn.restype = ct.c_int
    logger.warning('[V11-GDN-NZ] %s loaded %s', kind, path)
    return npu, fn


def _check(torch, npu, x, ref, shape, dtype, nz=False):
    if (x.device != ref.device or x.dtype != dtype or x.shape != shape
            or (shape != (1,) and x.data_ptr() % 32)
            or not x.is_contiguous() or npu.get_npu_format(x) not in ((29,) if nz else (0, 2))
            or (nz and (x.storage_offset() or x.untyped_storage().nbytes() != x.numel()*x.element_size()))):
        raise ValueError(f'invalid GDN tensor: expected {shape} {dtype} packed={nz}')


def _guard(torch, x):
    if (x.device.type != 'npu' or x.shape[0] not in (1792, 2048) or x.device.index != torch.npu.current_device()
            or torch.npu.is_current_stream_capturing() or torch.compiler.is_compiling()):
        raise ValueError('v11 GDN requires eager, uncaptured large half-steps')


def quant(torch, core, z, norm_weight, eps, act, *, nz=True):
    """Return [M,1536] INT8 (NZ by default), and contiguous FP32 scales.

    z is an ND view [M,12,128] or the **whole** NZ [M,4096] QKVZ.
    """
    _guard(torch, core)
    npu, fn = _load('GDN_NORM')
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
    rc = fn(torch.npu.current_stream().npu_stream, core.data_ptr(), z.data_ptr(), norm_weight.data_ptr(),
            q.data_ptr(), s.data_ptr(), m, pitch, eps, act, int(nz))
    if rc:
        raise RuntimeError(f'v11 GDN norm returned {rc}')
    return q, s


def conv(torch, qkvz, w, state, idx, warm):
    """v10-shaped views; caller has checked single-prefill metadata and state slot."""
    _guard(torch, qkvz)
    npu, fn = _load('CONV_NZ')
    m = qkvz.shape[0]
    _check(torch, npu, qkvz, qkvz, (m, 4096), torch.float16, True)
    _check(torch, npu, w, qkvz, (4, 2560), torch.float16)
    if state.ndim != 3 or state.shape[0] < 1 or state.shape[1] < 3:
        raise ValueError('expected 3+ conv history rows')
    slots, hist = state.shape[:2]
    _check(torch, npu, state, qkvz, (slots, hist, 2560), torch.float16)
    _check(torch, npu, idx, qkvz, (1,), torch.int32)
    _check(torch, npu, warm, qkvz, (1,), torch.bool)
    out = torch.empty(m * 2560, device=qkvz.device, dtype=torch.float16)
    rc = fn(torch.npu.current_stream().npu_stream, qkvz.data_ptr(), w.data_ptr(), state.data_ptr(),
            idx.data_ptr(), warm.data_ptr(), out.data_ptr(), m, 4096, slots, hist)
    if rc:
        raise RuntimeError(f'v11 GDN conv NZ returned {rc}')
    size = m * 512
    return (out[:size].view(1, m, 4, 128), out[size:2*size].view(1, m, 4, 128),
            out[2*size:].view(1, m, 12, 128))
