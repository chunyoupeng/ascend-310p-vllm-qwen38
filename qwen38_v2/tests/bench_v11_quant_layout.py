#!/usr/bin/env python3
"""Isolated 310P3 CANN 9.3 input/output layout probe; no model or graph changes.

Use ONE API/layout per process under msprof. A single stock ND-input reference
precedes warmup + timed calls. Count BOTH edges of QBMV3 with v11_transdata.py;
29 on the returned tensor alone does NOT prove no TransData occurred.
"""
import argparse
import ctypes as ct
import json
import statistics
import time


PROJECTIONS = {'gate_up': (5120, 8704), 'down': (4352, 5120), 'qkvz': (5120, 4096),
               'qkv_gate': (5120, 3584), 'out': (1536, 5120)}


def storage_dims(shape, fmt, nbytes):
    if fmt == 2:
        return tuple(shape)
    if fmt != 29 or nbytes not in (1, 2) or len(shape) != 2:
        raise ValueError('need ND or aligned 2D NZ half/int8')
    m, k = shape
    tile = 32 // nbytes
    if m % 16 or k % tile:
        raise ValueError('unaligned NZ storage')
    return k // tile, m // 16, 16, tile


class AclQuant:
    """Only for contiguous, offset-zero operands. W is [N,K] *before* transpose."""
    def __init__(self, torch, npu, api):
        self.torch, self.npu = torch, npu
        self.dtypes = {torch.float: 0, torch.half: 1, torch.int8: 2}
        p, i, u, b = ct.c_void_p, ct.c_int64, ct.c_uint64, ct.c_bool
        i64s = ct.POINTER(i)
        lib = ct.CDLL('libopapi.so')
        self.make = lib.aclCreateTensor
        self.make.argtypes = [i64s, u, ct.c_int, i64s, i, ct.c_int, i64s, u, p]
        self.make.restype = p
        self.free = lib.aclDestroyTensor
        self.free.argtypes = [p]
        self.prepare = getattr(lib, api + 'GetWorkspaceSize')
        self.prepare.argtypes = [p]*9 + [b, b, i, p, ct.POINTER(u), ct.POINTER(p)]
        self.execute = getattr(lib, api)
        self.execute.argtypes = [p, u, p, p]
        self.workspace = None

    def descriptor(self, t):
        if not t.is_contiguous() or t.storage_offset() or t.device.type != 'npu':
            raise ValueError('expected contiguous base NPU tensor')
        fmt = self.npu.get_npu_format(t)
        storage = storage_dims(t.shape, fmt, t.element_size())
        dims = ct.c_int64 * t.ndim
        ptr = self.make(dims(*t.shape), t.ndim, self.dtypes[t.dtype], dims(*t.stride()), 0,
                        fmt, (ct.c_int64 * len(storage))(*storage), len(storage), t.data_ptr())
        if not ptr:
            raise RuntimeError('aclCreateTensor failed')
        return ptr

    def __call__(self, x, w, xs, ws, out):
        tensors = []
        size, executor = ct.c_uint64(), ct.c_void_p()
        try:
            for t in (x, w, xs, ws, out):
                tensors.append(self.descriptor(t))
            rc = self.prepare(*tensors[:4], None, None, None, None, None, False, True, 0,
                              tensors[4], ct.byref(size), ct.byref(executor))
            if rc or not executor.value:
                raise RuntimeError(f'aclnn workspace query rejected descriptors: {rc}')
            if size.value and (self.workspace is None or self.workspace.numel() < size.value):
                self.workspace = self.torch.empty(size.value, dtype=self.torch.uint8, device=x.device)
            stream = self.torch.npu.current_stream().npu_stream
            rc = self.execute(self.workspace.data_ptr() if size.value else None,
                              size.value, executor, stream)
            if rc:
                raise RuntimeError(f'aclnn execution failed: {rc}')
        finally:
            for ptr in tensors:
                self.free(ptr)
        return out


def time_ms(torch, fn, warmup, rounds):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(rounds):
        start = time.perf_counter_ns()
        result = fn()
        torch.npu.synchronize()
        times.append((time.perf_counter_ns() - start) * 1e-6)
    return result, statistics.median(times)


def nd_cpu(npu, t):
    return (npu.npu_format_cast(t, 2) if npu.get_npu_format(t) == 29 else t).cpu()


def require_identical(torch, ref, y):
    if (ref.dtype != y.dtype or ref.shape != y.shape or
            not torch.equal(ref.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))):
        raise AssertionError('bitwise comparison failed')


def diagnose(torch, npu, ref, result):
    """Distinguish a descriptor accepted but ignored from a numerical difference."""
    raw = torch.empty_like(ref)
    size = raw.numel() * raw.element_size()
    copy = ct.CDLL('libascendcl.so').aclrtMemcpy
    copy.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
    torch.npu.synchronize()
    if copy(raw.data_ptr(), size, result.data_ptr(), size, 2):
        raise RuntimeError('raw D2H failed')
    m, n = ref.shape
    packed = ref.view(m, n//16, 16).transpose(0, 1).contiguous().view(m, n)
    print('raw_equal_nd', torch.equal(ref, raw), 'raw_equal_nz', torch.equal(raw, packed),
          'logical_mismatches', int((nd_cpu(npu, result) != ref).sum()),
          'raw_nd_sample', raw[0,:8].tolist(), 'ref_sample', ref[0,:8].tolist(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--api', choices=['torch', 'aclop', 'aclnnQuantMatmulWeightNz', 'aclnnQuantMatmulV5'], default='torch')
    ap.add_argument('--qbm-lib', default='/lab/qbm.so')
    ap.add_argument('--projection', choices=PROJECTIONS, default='gate_up')
    ap.add_argument('--rows', type=int, choices=[1792, 2048, 3584, 4096], default=2048)
    ap.add_argument('--nz-x', action='store_true')
    ap.add_argument('--nz-y', action='store_true')
    ap.add_argument('--rounds', type=int, default=9)
    ap.add_argument('--warmup', type=int, default=3)
    args = ap.parse_args()
    if args.api == 'aclop' and not (args.nz_x and args.nz_y):
        ap.error('aclop requires --nz-x --nz-y')
    if args.nz_y and args.api == 'torch':
        ap.error('torch_npu.npu_quant_matmul has no out or output_format parameter')
    if args.rounds < 1 or args.warmup < 0:
        ap.error('invalid iteration count')
    import torch
    import torch_npu as npu
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(1207)
    m, (k, n) = args.rows, PROJECTIONS[args.projection]
    x = torch.randint(-127, 128, (m, k), dtype=torch.int8).npu()
    w = npu.npu_format_cast(torch.randint(-127, 128, (n, k), dtype=torch.int8).npu(), 29)
    xs, ws = ((torch.rand(d) * .02 + .001).npu() for d in (m, n))
    if npu.get_npu_format(w) != 29:
        raise ValueError('need NZ weights')

    def stock(a):
        return npu.npu_quant_matmul(a, w.T, ws, pertoken_scale=xs, output_dtype=torch.half)

    ref = nd_cpu(npu, stock(x))
    if not torch.isfinite(ref).all() or not ref.any():
        raise AssertionError('invalid reference')
    if args.nz_x:
        x = npu.npu_format_cast(x, 29)
    if npu.get_npu_format(x) != (29 if args.nz_x else 2):
        raise ValueError('unexpected input layout')
    if args.api == 'torch':
        call = lambda: stock(x)
    else:
        out = (npu.empty_with_format((m, n), device=x.device, dtype=torch.half, acl_format=29)
               if args.nz_y else torch.empty((m, n), device=x.device, dtype=torch.half))
        if npu.get_npu_format(out) != (29 if args.nz_y else 2):
            raise ValueError('unexpected output layout')
        if args.api == 'aclop':
            fn = ct.CDLL(args.qbm_lib).launch_v11_qbm
            fn.argtypes = [ct.c_void_p]*6 + [ct.c_uint32]*3
            pointers = [t.data_ptr() for t in (x, w, ws, xs, out)]
            def call():
                rc = fn(int(torch.npu.current_stream().npu_stream), *pointers, m, k, n)
                if rc:
                    raise RuntimeError(f'aclop returned {rc}')
                return out
        else:
            mm = AclQuant(torch, npu, args.api)
            call = lambda: mm(x, w, xs, ws, out)
    torch.npu.synchronize()
    result, ms = time_ms(torch, call, args.warmup, args.rounds)
    try:
        require_identical(torch, ref, nd_cpu(npu, result))
    except AssertionError:
        diagnose(torch, npu, ref, result)
        raise
    print(json.dumps(dict(**vars(args), fmt_x=npu.get_npu_format(x), fmt_y=npu.get_npu_format(result),
                          bitwise=True, median_sync_host_ms=ms, expected_qbm=1+args.rounds+args.warmup)))


if __name__ == '__main__':
    main()
