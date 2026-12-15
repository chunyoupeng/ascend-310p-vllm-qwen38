#!/usr/bin/env python3
"""Bitwise and synchronized wall-time gate for the standalone v11_dense.cpp DSO.

Use TASK_QUEUE_ENABLE=0. No new kernels are registered with vLLM. All cases
use base addresses and synthetic finite FP16 values including all-zero rows.
"""
import argparse
import ctypes as ct
from pathlib import Path

if __package__:
    from .bench_v11_quant_layout import nd_cpu, require_identical, time_ms
else:
    from bench_v11_quant_layout import nd_cpu, require_identical, time_ms


def symbols(path, baseline=None):
    lib = ct.CDLL(str(path.resolve()))
    if baseline:
        a = ct.CDLL(str(baseline.resolve()))
        lib.launch_dense_add_rmsnorm_quant_fp16 = a.launch_dense_add_rmsnorm_quant_fp16
        lib.launch_dense_swiglu_quant_fp16 = a.launch_dense_swiglu_quant_fp16
    p, u, f = ct.c_void_p, ct.c_uint32, ct.c_float
    lib.launch_dense_add_rmsnorm_quant_fp16.argtypes = [p]*8 + [u, u, f] + [u]*6
    lib.launch_dense_v11_norm.argtypes = [p]*8 + [u, f, u]
    lib.launch_dense_swiglu_quant_fp16.argtypes = [p]*4 + [u]*4
    lib.launch_dense_v11_swiglu.argtypes = [p]*4 + [u]*3
    return lib


def run(torch, npu, lib, args, m, seed):
    torch.manual_seed(seed)
    device = torch.device('npu:0')

    def random(*shape):
        x = torch.randn(*shape).half()
        if len(shape) == 2:
            x[::127].zero_()
            x[1::31] *= 64
        return x.to(device)

    def nz(t):
        packed = npu.npu_format_cast(t, 29)
        if npu.get_npu_format(packed) != 29:
            raise ValueError('need actual NZ tensor')
        return packed

    def outputs(d, packed):
        q = (npu.empty_with_format((m, d), device=device, dtype=torch.int8, acl_format=29)
             if packed else torch.empty((m, d), device=device, dtype=torch.int8))
        if npu.get_npu_format(q) != (29 if packed else 2):
            raise ValueError('unexpected activation format')
        return q, torch.empty(m, device=device, dtype=torch.float)

    def bench(case, fn, params, tensors, reference=None):
        def call():
            status = fn(int(torch.npu.current_stream().npu_stream), *params)
            if status:
                raise RuntimeError(f'{case}: launch failed {status}')
        torch.npu.synchronize()
        _, ms = time_ms(torch, call, args.warmup, args.rounds)
        actual = [nd_cpu(npu, t) for t in tensors]
        if reference is not None:
            for before, after in zip(reference, actual, strict=True):
                require_identical(torch, before, after)
        print(f'm={m} seed={seed} {case} median_sync_host_ms={ms:.4f} '
              f'{"bitwise" if reference is not None else "reference"}', flush=True)
        return actual

    x, r, w = random(m, 5120), random(m, 5120), random(5120)
    for emit in (False, True):
        ref = None
        for variant, packed in (('A', False), ('B', False), ('B', True)):
            q, s = outputs(5120, packed)
            ro, y = torch.empty_like(x), torch.empty_like(x) if emit else None
            ptrs = [x.data_ptr(), r.data_ptr(), w.data_ptr(), ro.data_ptr(),
                    y.data_ptr() if emit else None, q.data_ptr(), s.data_ptr()]
            if variant == 'A':
                fn = lib.launch_dense_add_rmsnorm_quant_fp16
                params = ptrs + [m, 5120, 1e-6, 1, 1, emit, 1, 0, 1]
            else:
                fn = lib.launch_dense_v11_norm
                params = ptrs + [m, 1e-6, packed]
            data = bench(f'norm {variant} emit={emit} nz_q={packed}', fn, params,
                         [q, s, ro] + ([y] if emit else []), ref)
            if ref is None:
                ref = data
    gu = random(m, 8704)
    gu_nz = nz(gu)
    ref = None
    for variant, src, packed in [('A', False, False)] + [
            ('B', a, b) for a in (False, True) for b in (False, True)]:
        q, s = outputs(4352, packed)
        ptrs = [(gu_nz if src else gu).data_ptr(), q.data_ptr(), s.data_ptr()]
        if variant == 'A':
            fn = lib.launch_dense_swiglu_quant_fp16
            params = ptrs + [m, 4352, 0, 1]
        else:
            fn = lib.launch_dense_v11_swiglu
            params = ptrs + [m, src, packed]
        data = bench(f'swiglu {variant} nz_gu={src} nz_q={packed}', fn, params, [q, s], ref)
        if ref is None:
            ref = data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lib', type=Path)
    ap.add_argument('--baseline', type=Path)
    ap.add_argument('--rows', nargs='+', type=int, choices=[2048, 1792, 4096, 3584], default=[2048, 1792])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1207, 1208])
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--rounds', type=int, default=15)
    args = ap.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        ap.error('invalid iteration count')
    import torch
    import torch_npu as npu
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    lib = symbols(args.lib, args.baseline)
    for m in args.rows:
        for seed in args.seeds:
            run(torch, npu, lib, args, m, seed)


if __name__ == '__main__':
    main()
