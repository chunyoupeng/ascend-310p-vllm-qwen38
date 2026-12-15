#!/usr/bin/env python3
"""Compare candidate fused vector DSOs directly against deployed dense3.

Use TASK_QUEUE_ENABLE=1. No tensor allocation in timing. Prefetch inputs are
base-aligned, exactly like v11-C0. Every call re-fetches the current stream.
"""
import argparse
import ctypes as ct
from pathlib import Path
from statistics import median
import time

from bench_v11_quant_layout import nd_cpu, require_identical


def bind(path):
    p, u, f = ct.c_void_p, ct.c_uint32, ct.c_float
    lib = ct.CDLL(str(path.resolve()))
    lib.launch_dense_v11_norm.argtypes = [p]*8 + [u, f, u]
    lib.launch_dense_v11_norm_nz.argtypes = [p]*8 + [u, f, p]
    lib.launch_dense_v11_swiglu.argtypes = [p]*4 + [u]*3
    return lib


def run(args, torch, npu, m, seed, libs):
    torch.manual_seed(seed)

    def random(d):
        x = torch.randn((m, d)).half()
        x[::71] = 0
        x[1::11] *= 64
        return x

    gate = random(8704)
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    bits[~torch.isfinite(bits)] = 0
    gate[3:19, :4096] = bits.reshape(16, 4096)
    gate[3:19, 4352:] = 1
    gate[19] = 0
    gate[19, :4352] = -40
    gate[19, 4352:] = 1
    x = random(5120)
    r = random(5120)
    r[1::37] = -x[1::37]
    x[3:19, :4096] = bits.reshape(16, 4096)
    r[3:19, :4096] = 0
    x, r, w = x.npu(), r.npu(), torch.randn(5120).half().npu()
    nz = lambda t: npu.npu_format_cast(t, 29)
    gu, xp = nz(gate.npu()), nz(x)
    if any(npu.get_npu_format(t) != 29 for t in (gu, xp)):
        raise ValueError('need NZ')
    torch.npu.synchronize()

    def make(lib, case):
        d = 4352 if case == 'swiglu' else 5120
        q = npu.empty_with_format((m, d), device=x.device, dtype=torch.int8, acl_format=29)
        if npu.get_npu_format(q) != 29:
            raise ValueError('need NZ output')
        s = torch.empty(m, device=x.device, dtype=torch.float32)
        outputs = [q, s]
        if case == 'swiglu':
            fn = lib.launch_dense_v11_swiglu
            params = [gu.data_ptr(), q.data_ptr(), s.data_ptr(), m, 1, 1]
        else:
            packed = case.startswith('nz')
            ro = torch.empty_like(x)
            outputs.append(ro)
            y = torch.empty_like(x) if case.endswith('fp') else None
            if y is not None:
                outputs.append(y)
            fn = lib.launch_dense_v11_norm_nz if packed else lib.launch_dense_v11_norm
            params = [(xp if packed else x).data_ptr(), r.data_ptr(), w.data_ptr(), ro.data_ptr(),
                      y.data_ptr() if y is not None else None, q.data_ptr(), s.data_ptr(), m, 1e-6,
                      None if packed else 1]

        def call():
            if fn(int(torch.npu.current_stream().npu_stream), *params):
                raise RuntimeError('dense4 launch failed')
        return call, outputs

    for case in args.cases:
        launches = [make(lib, case) for lib in libs]
        times = [[] for _ in libs]
        order = list(range(len(libs)))
        for _ in range(args.rounds):
            for i in order + order[::-1]:
                call, outputs = launches[i]
                for _ in range(3):
                    call()
                torch.npu.synchronize()
                start = time.perf_counter_ns()
                for _ in range(args.iters):
                    call()
                torch.npu.synchronize()
                times[i].append((time.perf_counter_ns()-start)/1000/args.iters)
            order = order[1:] + order[:1]
        ref = [nd_cpu(npu, t) for t in launches[0][1]]
        table = []
        for path, (_, outputs), samples in zip(args.libs, launches, times, strict=True):
            for j, (expected, actual) in enumerate(zip(ref, outputs, strict=True)):
                out = nd_cpu(npu, actual)
                try:
                    require_identical(torch, expected, out)
                except AssertionError as exc:
                    raise AssertionError(f'{path} {case} tensor {j}: {(expected!=out).sum()} mismatches') from exc
            table.append(f'{path.name}={median(samples):.2f}')
        print(f'rows={m} seed={seed} {case} bitwise us ' + ' '.join(table), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('libs', type=Path, nargs='+')
    ap.add_argument('--rows', type=int, nargs='+', choices=[1792, 2048], default=[2048,1792])
    ap.add_argument('--seeds', type=int, nargs='+', default=[1207,1208])
    cases = ['swiglu', 'nz', 'nd', 'ndfp', 'nzfp']
    ap.add_argument('--cases', nargs='+', choices=cases, default=cases)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--iters', type=int, default=12)
    args = ap.parse_args()
    import torch
    import torch_npu as npu
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    libs = list(map(bind, args.libs))
    for m in args.rows:
        for seed in args.seeds:
            run(args, torch, npu, m, seed, libs)
