# SPDX-License-Identifier: Apache-2.0
"""Eager P2 local MLP only. The enclosing schedule owns TP communication.

Called only by opt-in v8_pipeline_edges, never in a decode or captured graph.
Packed outputs must stay inside a layout-aware consumer; in particular the
normal mlp return is ND even though the internal gate/up activation is NZ.
"""
import ctypes as ct
from functools import lru_cache
import logging
import os

logger = logging.getLogger(__name__)
_SEEN = set()


@lru_cache(None)
def _load():
    import torch_npu as npu
    paths = [os.environ[k] for k in ('QWEN38_V11_DENSE_LIB', 'QWEN38_V11_QBM_LIB')]
    if not all(os.path.isabs(p) for p in paths):
        raise ValueError('V11 dense and QBM libraries must have absolute paths')
    vec, mm = map(ct.CDLL, paths)
    p, u, f = ct.c_void_p, ct.c_uint32, ct.c_float
    vec.launch_dense_v11_norm.argtypes = [p]*8 + [u, f, u]
    vec.launch_dense_v11_norm_nz.argtypes = [p]*8 + [u, f, p]
    vec.launch_dense_v11_swiglu.argtypes = [p]*4 + [u]*3
    mm.launch_v11_qbm.argtypes = [p]*6 + [u]*3
    return npu, vec, mm


def _check(npu, t, device, shape, dtype, packed=False, transposed=False):
    if (t.device != device or t.shape != shape or t.dtype != dtype or t.data_ptr() % 32
            or (t.stride() != (1, shape[0]) if transposed else not t.is_contiguous())
            or npu.get_npu_format(t) not in ((29,) if packed else (0, 2))
            or (packed and (t.storage_offset() or t.untyped_storage().nbytes() != t.numel()*t.element_size()))):
        raise ValueError(f'bad V11 tensor: expected {shape} {dtype}, NZ={packed}, transposed={transposed}')


def _guard(torch, x):
    if (x.device.type != 'npu' or x.shape[0] not in (1792, 2048)
            or torch.npu.current_device() != x.device.index or torch.npu.is_current_stream_capturing()):
        raise ValueError('V11 dense requires eager aligned half-batch on current NPU')


def _empty(npu, device, m, k, dtype):
    t = npu.empty_with_format((m, k), dtype=dtype, device=device, acl_format=29)
    _check(npu, t, device, (m, k), dtype, packed=True)
    return t


def norm_into(torch, x, residual, weight, dst, fp16, eps, *, packed=False, spill=None):
    """If packed=True the bytes of x are [320,M,16], even in a raw AR span."""
    _guard(torch, x)
    npu, vec, _ = _load()
    m, device = x.shape[0], x.device
    if spill is not None and (not packed or fp16 is None):
        raise ValueError('ND hidden tap requires a packed next-input norm')
    for t in (x, residual, dst, fp16, spill):
        if t is not None:
            _check(npu, t, device, (m, 5120), torch.float16, t is x and packed and npu.get_npu_format(x) == 29)
    _check(npu, weight, device, (5120,), torch.float16)
    q = _empty(npu, device, m, 5120, torch.int8)
    s = torch.empty(m, device=device, dtype=torch.float32)
    # Fetch after all torch allocation/dispatch: .npu_stream drains TaskQueue.
    # Never cache the pointer across launches even if the stream is unchanged.
    params = [int(torch.npu.current_stream().npu_stream), x.data_ptr(), residual.data_ptr(), weight.data_ptr(), dst.data_ptr(),
              fp16.data_ptr() if fp16 is not None else None, q.data_ptr(), s.data_ptr(), m, eps]
    if packed:
        rc = vec.launch_dense_v11_norm_nz(*params, spill.data_ptr() if spill is not None else None)
    else:
        rc = vec.launch_dense_v11_norm(*params, 1)
    if rc:
        raise RuntimeError(f'V11 norm launch failed: {rc}')
    return q, s


def qbm(torch, q, w, ws, xs):
    _guard(torch, q)
    npu, _, lib = _load()
    m, k = q.shape
    n = w.shape[1]
    _check(npu, q, q.device, (m, k), torch.int8, packed=True)
    _check(npu, w, q.device, (k, n), torch.int8, packed=True, transposed=True)
    _check(npu, ws, q.device, (n,), torch.float32)
    _check(npu, xs, q.device, (m,), torch.float32)
    y = _empty(npu, q.device, m, n, torch.float16)
    rc = lib.launch_v11_qbm(int(torch.npu.current_stream().npu_stream), q.data_ptr(), w.data_ptr(), ws.data_ptr(), xs.data_ptr(),
                            y.data_ptr(), m, k, n)
    if rc:
        raise RuntimeError(f'V11 QuantBatchMatmulV3 MKN={m,k,n} failed: {rc}')
    if (m,k,n) not in _SEEN:
        _SEEN.add((m,k,n))
        logger.warning('[V11-DENSE] MKN=%s NZ x NZ -> NZ', (m,k,n))
    return y


def swiglu(torch, gu):
    _guard(torch, gu)
    npu, vec, _ = _load()
    m = gu.shape[0]
    _check(npu, gu, gu.device, (m, 8704), torch.float16, packed=True)
    q = _empty(npu, gu.device, m, 4352, torch.int8)
    s = torch.empty(m, device=gu.device, dtype=torch.float32)
    if vec.launch_dense_v11_swiglu(int(torch.npu.current_stream().npu_stream), gu.data_ptr(), q.data_ptr(), s.data_ptr(), m, 1, 1):
        raise RuntimeError('V11 SwiGLU launch failed')
    return q, s


def mlp(torch, mm, x, residual, weights, dst=None, *, packed_x=False, packed_down=False):
    norm, eps, gate, gs, down, ds = weights
    r = torch.empty_like(residual) if dst is None else dst
    q, xs = norm_into(torch, x, residual, norm, r, None, eps, packed=packed_x)
    gu = qbm(torch, q, gate, gs, xs)
    q, xs = swiglu(torch, gu)
    y = (qbm(torch, q, down, ds, xs) if packed_down else mm(q, down, ds, xs))
    return y, r if dst is None else None


def gdn_out(torch, core, z, norm_weight, weight, weight_scale, eps, act):
    """The caller must use the packed-aware schedule (not ordinary all_reduce)."""
    if os.getenv('QWEN38_V11_GDN_NZ') == '1':
        import v11_gdn_nz
        q, xs = v11_gdn_nz.quant(torch, core, z, norm_weight, eps, act)
    else:
        if _load()[0].get_npu_format(z) == 29:
            raise ValueError('packed Z requires QWEN38_V11_GDN_NZ=1')
        q, xs = torch.ops.vllm.qwen38_gdn_rmsnorm_gated_quant_int8_310p(
            core, z, norm_weight, eps, act, 1)
    return qbm(torch, q, weight, weight_scale, xs)


def verify_pair(y0, y1):
    npu, _, _ = _load()
    fmt = npu.get_npu_format(y0)
    if fmt not in (0, 2, 29) or npu.get_npu_format(y1) != fmt:
        raise ValueError('inconsistent SHM half-batch layout')
    return fmt == 29


def edge_norm_into(torch, out, r, weight, span, next_r, fp16, eps):
    packed = isinstance(out, tuple)
    wire, spill = out if packed else (out, None)
    return norm_into(torch, wire[span], r[span], weight, next_r[span], fp16[span], eps,
                     packed=packed, spill=spill[span] if packed else None)


@lru_cache(None)
def _load_ba():
    path = os.environ['QWEN38_V11_BA_LIB']
    if not os.path.isabs(path):
        raise ValueError('V11_BA_LIB must be an absolute path')
    fn = ct.CDLL(path).launch_dense_v11_ba
    fn.argtypes = [ct.c_void_p]*9 + [ct.c_uint32, ct.c_float]
    return fn


def ba_norm_into(torch, x, residual, weight, dst, ba, eps, ba_weight):
    """Return NZ quant and scale, writing the original BA result to ba[:, :24]."""
    _guard(torch, x)
    npu, _, _ = _load()
    m, device = x.shape[0], x.device
    for t in (x, residual, dst):
        _check(npu, t, device, (m, 5120), torch.float16)
    _check(npu, weight, device, (5120,), torch.float16)
    _check(npu, ba, device, (m, 32), torch.float16)
    if (ba_weight.device != device or ba_weight.dtype != torch.float16 or ba_weight.storage_offset()
            or ba_weight.data_ptr() % 32 or npu.get_npu_format(ba_weight) != 29
            or ba_weight.untyped_storage().nbytes() != 32*5120*2
            or (tuple(ba_weight.shape), ba_weight.stride()) not in
               (((24,5120),(5120,1)), ((5120,24),(1,5120)))):
        raise ValueError(f'V11 BA requires logical W[24,5120] padded NZ, got {ba_weight.shape} '
                         f'{ba_weight.stride()} {npu.get_npu_format(ba_weight)}')
    q = _empty(npu, device, m, 5120, torch.int8)
    s = torch.empty(m, device=device, dtype=torch.float32)
    ptrs = [t.data_ptr() for t in (x, residual, weight, dst, ba, q, s, ba_weight)]
    rc = _load_ba()(int(torch.npu.current_stream().npu_stream), *ptrs, m, eps)
    if rc:
        raise RuntimeError(f'V11 norm BA launch failed: {rc}')
    if (m, 'ba') not in _SEEN:
        _SEEN.add((m, 'ba'))
        logger.warning('[V11-BA] M=%d fused FP16 BA', m)
    return q, s


def ba_workspace(fp16):
    """C->GDN internal scratch ABI. Its unused suffix must never reach a consumer."""
    rows, cols = fp16.shape
    if rows not in (3584, 4096) or cols != 5120 or not fp16.is_contiguous():
        raise ValueError('expected C BA workspace')
    return fp16.view(-1)[:rows * 32].reshape(rows, 32)
