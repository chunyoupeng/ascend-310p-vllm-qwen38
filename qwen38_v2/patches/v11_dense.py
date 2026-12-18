# SPDX-License-Identifier: Apache-2.0
"""Eager P2 local MLP and zero-TransData dense chain. Enclosing schedule owns TP AR.

Called only by opt-in v8_pipeline_edges / v9_pipeline, never in decode or
captured graphs. Supports bucketed half-batch row counts (multiples of 128 or
256 up to 2048) with zero-padding on unaligned tails and exact true-row output
truncation so downstream GDN/Attention/KV state is never polluted by padding.
"""
import ctypes as ct
from functools import lru_cache
import logging
import os

logger = logging.getLogger(__name__)
_SEEN = set()

QBM_PROJECTIONS = (
    (5120, 8704),  # gate_up
    (4352, 5120),  # down
    (1536, 5120),  # out (GDN & Full-Attn)
    (5120, 4096),  # qkvz
    (5120, 3584),  # qkv_gate
)


def split_half_rows(rows: int) -> tuple[int, int]:
    """Split `rows` (256..4096) into (lo, hi) with lo % 128 == 0 and 128 <= lo, hi <= 2048."""
    if rows in (4096, 3584):
        return rows // 2, rows // 2
    if not (256 <= rows <= 4096):
        raise ValueError(f'V11 pipeline requires 256 <= rows <= 4096, got {rows}')
    lo = ((rows // 2 + 64) // 128) * 128
    hi = rows - lo
    if lo < 128 or hi < 128 or lo > 2048 or hi > 2048:
        raise ValueError(f'invalid half split for rows={rows}: ({lo}, {hi})')
    return lo, hi


def bucket_step() -> int:
    step = int(os.getenv('QWEN38_V11_BUCKET_STEP', '256'))
    if step not in (128, 256):
        raise ValueError(f'QWEN38_V11_BUCKET_STEP must be 128 or 256, got {step}')
    return step


def bucket_rows(m: int, step: int | None = None) -> int:
    """Round half-batch rows `m` upward to a discrete 128- or 256-row QBM bucket."""
    if m <= 0 or m > 4096:
        raise ValueError(f'unsupported V11 dense row count: {m}')
    gran = bucket_step() if step is None else int(step)
    if gran not in (128, 256):
        raise ValueError(f'bucket step must be 128 or 256, got {gran}')
    if m <= 128:
        return 128
    return ((m + gran - 1) // gran) * gran


def bucket_sizes(max_rows: int = 2048, step: int | None = None) -> list[int]:
    gran = bucket_step() if step is None else int(step)
    if gran not in (128, 256):
        raise ValueError(f'bucket step must be 128 or 256, got {gran}')
    sizes = [128] if max_rows >= 128 else []
    cur = gran
    while cur <= max_rows:
        if cur not in sizes:
            sizes.append(cur)
        cur += gran
    return sizes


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


def _guard(torch, x, *, align: int = 64):
    if (x.device.type != 'npu' or not (align <= x.shape[0] <= 2048 and x.shape[0] % align == 0)
            or torch.npu.current_device() != x.device.index or torch.npu.is_current_stream_capturing()):
        raise ValueError(f'V11 dense requires eager {align}-aligned half-batch <=2048 on current NPU')


def _guard_eager(torch, x):
    if (x.device.type != 'npu' or not (1 <= x.shape[0] <= 2048)
            or torch.npu.current_device() != x.device.index or torch.npu.is_current_stream_capturing()):
        raise ValueError('V11 dense requires eager half-batch 1..2048 on current NPU')


def _pad_nd(torch, t, m_pad: int):
    if t is None or t.shape[0] == m_pad:
        return t
    out = torch.zeros((m_pad, *t.shape[1:]), dtype=t.dtype, device=t.device)
    # Row byte width is always a multiple of 32B (5120*2, 12*128*2, 32*2),
    # satisfying the 310P3 32B copy_ alignment rule.
    out[:t.shape[0]].copy_(t)
    return out


def _empty(npu, device, m, k, dtype):
    t = npu.empty_with_format((m, k), dtype=dtype, device=device, acl_format=29)
    _check(npu, t, device, (m, k), dtype, packed=True)
    return t


def warmup_qbm_buckets(torch, device, *, max_rows: int = 2048, step: int | None = None,
                       projections=QBM_PROJECTIONS) -> list[tuple[int, int, int]]:
    """Pre-compile all discrete (M, K, N) QuantBatchMatmulV3 buckets into CANN cache/."""
    npu, _, _ = _load()
    warmed = []
    sizes = bucket_sizes(max_rows=max_rows, step=step)
    with torch.inference_mode():
        for k, n in projections:
            w_nd = torch.zeros((n, k), dtype=torch.int8, device=device)
            w_nz = npu.npu_format_cast(w_nd, 29).t()
            ws = torch.ones((n,), dtype=torch.float32, device=device)
            for m in sizes:
                q_nz = npu.empty_with_format((m, k), dtype=torch.int8, device=device, acl_format=29)
                q_nz.zero_()
                xs = torch.ones((m,), dtype=torch.float32, device=device)
                qbm(torch, q_nz, w_nz, ws, xs)
                warmed.append((m, k, n))
        torch.npu.synchronize()
    logger.warning('[V11-DENSE] warmed %d QBM buckets: M=%s', len(warmed), sizes)
    return warmed


def norm_into(torch, x, residual, weight, dst, fp16, eps, *, packed=False, spill=None):
    """If packed=True the bytes of x are [320,M_pad,16], even in a raw AR span."""
    _guard_eager(torch, residual)
    npu, vec, _ = _load()
    m, device = residual.shape[0], residual.device
    m_pad = bucket_rows(m)
    if spill is not None and (not packed or fp16 is None):
        raise ValueError('ND hidden tap requires a packed next-input norm')
    if packed:
        if x.shape != (m_pad, 5120):
            raise ValueError(f'packed x expected {(m_pad, 5120)}, got {x.shape}')
        x_in = x
        _check(npu, x_in, device, (m_pad, 5120), torch.float16, npu.get_npu_format(x_in) == 29)
    else:
        _check(npu, x, device, (m, 5120), torch.float16, False)
        x_in = _pad_nd(torch, x, m_pad)
    for t in (residual, dst, fp16, spill):
        if t is not None:
            _check(npu, t, device, (m, 5120), torch.float16, False)
    _check(npu, weight, device, (5120,), torch.float16)
    _guard(torch, x_in, align=64)

    r_in = _pad_nd(torch, residual, m_pad)
    padded = m_pad != m
    dst_in = torch.empty((m_pad, 5120), dtype=torch.float16, device=device) if padded else dst
    fp16_in = (torch.empty((m_pad, 5120), dtype=torch.float16, device=device)
               if (padded and fp16 is not None) else fp16)
    spill_in = (torch.empty((m_pad, 5120), dtype=torch.float16, device=device)
                if (padded and spill is not None) else spill)

    q = _empty(npu, device, m_pad, 5120, torch.int8)
    s = torch.empty(m_pad, device=device, dtype=torch.float32)
    # Fetch after all torch allocation/dispatch: .npu_stream drains TaskQueue.
    # Never cache the pointer across launches even if the stream is unchanged.
    params = [int(torch.npu.current_stream().npu_stream), x_in.data_ptr(), r_in.data_ptr(),
              weight.data_ptr(), dst_in.data_ptr(),
              fp16_in.data_ptr() if fp16_in is not None else None, q.data_ptr(), s.data_ptr(),
              m_pad, eps]
    if packed:
        rc = vec.launch_dense_v11_norm_nz(*params, spill_in.data_ptr() if spill_in is not None else None)
    else:
        rc = vec.launch_dense_v11_norm(*params, 1)
    if rc:
        raise RuntimeError(f'V11 norm launch failed: {rc}')
    if padded:
        dst.copy_(dst_in[:m])
        if fp16 is not None:
            fp16.copy_(fp16_in[:m])
        if spill is not None:
            spill.copy_(spill_in[:m])
    return q, s


def qbm(torch, q, w, ws, xs):
    _guard(torch, q, align=64)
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
    _guard(torch, gu, align=64)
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
    m = residual.shape[0]
    r = torch.empty_like(residual) if dst is None else dst
    q, xs = norm_into(torch, x, residual, norm, r, None, eps, packed=packed_x)
    gu = qbm(torch, q, gate, gs, xs)
    q, xs = swiglu(torch, gu)
    y = (qbm(torch, q, down, ds, xs) if packed_down else mm(q, down, ds, xs))
    if not packed_down and y.shape[0] != m:
        y = y[:m]
    return y, r if dst is None else None


def gdn_out(torch, core, z, norm_weight, weight, weight_scale, eps, act):
    """The caller must use the packed-aware schedule (not ordinary all_reduce)."""
    m = core.shape[0]
    m_pad = bucket_rows(m)
    core_in = _pad_nd(torch, core, m_pad)
    z_in = z if z.ndim == 2 else _pad_nd(torch, z, m_pad)
    if os.getenv('QWEN38_V11_GDN_NZ') == '1':
        try:
            from . import v11_gdn_nz
        except ImportError:
            import v11_gdn_nz
        q, xs = v11_gdn_nz.quant(torch, core_in, z_in, norm_weight, eps, act)
    else:
        if _load()[0].get_npu_format(z_in) == 29:
            raise ValueError('packed Z requires QWEN38_V11_GDN_NZ=1')
        q, xs = torch.ops.vllm.qwen38_gdn_rmsnorm_gated_quant_int8_310p(
            core_in, z_in, norm_weight, eps, act, 1)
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
    """Return NZ quant and scale (bucketed to m_pad), writing exact true rows to dst & ba[:, :24]."""
    _guard_eager(torch, x)
    npu, _, _ = _load()
    m, device = x.shape[0], x.device
    m_pad = bucket_rows(m)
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
    padded = m_pad != m
    x_in = _pad_nd(torch, x, m_pad)
    r_in = _pad_nd(torch, residual, m_pad)
    dst_in = torch.empty((m_pad, 5120), dtype=torch.float16, device=device) if padded else dst
    ba_in = torch.empty((m_pad, 32), dtype=torch.float16, device=device) if padded else ba
    _guard(torch, x_in, align=128)
    q = _empty(npu, device, m_pad, 5120, torch.int8)
    s = torch.empty(m_pad, device=device, dtype=torch.float32)
    ptrs = [t.data_ptr() for t in (x_in, r_in, weight, dst_in, ba_in, q, s, ba_weight)]
    rc = _load_ba()(int(torch.npu.current_stream().npu_stream), *ptrs, m_pad, eps)
    if rc:
        raise RuntimeError(f'V11 norm BA launch failed: {rc}')
    if padded:
        dst.copy_(dst_in[:m])
        ba.copy_(ba_in[:m])
    if (m_pad, 'ba') not in _SEEN:
        _SEEN.add((m_pad, 'ba'))
        logger.warning('[V11-BA] M=%d (true=%d) fused FP16 BA', m_pad, m)
    return q, s


def ba_workspace(fp16):
    """C->GDN internal scratch ABI. Its unused suffix must never reach a consumer."""
    rows, cols = fp16.shape
    if not (256 <= rows <= 4096) or cols != 5120 or not fp16.is_contiguous():
        raise ValueError('expected C BA workspace')
    return fp16.view(-1)[:rows * 32].reshape(rows, 32)
