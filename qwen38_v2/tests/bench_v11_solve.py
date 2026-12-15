#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare v5 A[64,64] with v11, including signed zeros, on one idle 310P3.

PYTHONPATH=../patches QWEN38_310P_PATCHES=0 QWEN38_GDN_ASCENDC_LIB=/lab/libgdn.so \
  python3 -B bench_v11_solve.py /lab/libv11_solve.so
"""
import argparse
import os
from statistics import median
from time import perf_counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=os.path.abspath)
    p.add_argument('--fused64', action='store_true', help='v11 diagonal + v8 merge vs v11_solve64')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--iters', type=int, default=64)
    args = p.parse_args()
    if os.getenv('QWEN38_310P_PATCHES', '0') != '0' or min(args.rounds, args.iters) < 1:
        p.error('use auto patches off and positive rounds / iters')
    import torch
    import torch_npu
    import gdn_ascendc_27b as gdn

    torch.npu.set_device(args.device)
    torch.set_num_threads(1)
    lib = gdn.get_gdn_27b_lib()
    if lib is None:
        p.error('set QWEN38_GDN_ASCENDC_LIB to the original v5 library')
    if args.fused64:
        import v8_merge
        launches = (gdn._v11_solve(os.environ['QWEN38_V11_SOLVE_LIB']),
                    gdn._v11_solve64(args.library))
    else:
        launches = lib.launch_gdn_solve_tril_diag16_fp16, gdn._v11_solve(args.library)
    for n in (384, 336):
        for seed in (0, 337, 6251, 20261215):
            gen = torch.Generator().manual_seed(seed)
            # Zero, synthetic low- and high-magnitude inputs, correlated QK.
            if seed == 20261215:
                key = torch.nn.functional.normalize(torch.randn(n, 64, 128, generator=gen), dim=-1)
                beta = torch.rand(n, 64, 1, generator=gen)
                raw = torch.bmm(key * beta, key.transpose(1, 2))
            else:
                raw = torch.randn(n, 64, 64, generator=gen) * {0: 0., 337: .02, 6251: .5}[seed]
            kk = raw.half().npu()
            g = (-torch.rand(n, 64, generator=gen).cumsum(1) * (8 if seed == 337 else .1)).npu()
            guards = [torch.full((n+2, 64, 64), 42., device=kk.device, dtype=kk.dtype) for _ in launches]
            outputs = [x[1:-1] for x in guards]
            for x in (kk, g, *outputs):
                if not x.is_contiguous() or torch_npu.get_npu_format(x) not in (0, 2):
                    raise RuntimeError('expected ND')
            fixed = kk.data_ptr(), g.data_ptr()

            def run(i, iters=1):
                fn, ptr = launches[i], outputs[i].data_ptr()
                for _ in range(iters):
                    if fn(int(torch.npu.current_stream().npu_stream), *fixed, ptr, n):
                        raise RuntimeError(f'launch failed {i=} {n=}')
                    if args.fused64 and not i:
                        v8_merge.merge(outputs[i])

            def check():
                a, b = [x.cpu() for x in guards]
                for x in (a, b):
                    if not torch.isfinite(x).all() or not x[[0, -1]].eq(42).all():
                        raise AssertionError(f'nonfinite or guard changed {seed=} {n=}')
                    if not x[1:-1].diagonal(dim1=-2, dim2=-1).eq(1).all():
                        raise AssertionError('bad diagonal')
                mismatch = a.view(torch.int16) != b.view(torch.int16)
                if mismatch.any():
                    idx = tuple(mismatch.nonzero()[0].tolist())
                    raise AssertionError(f'{n=} {seed=}: {mismatch.sum()} mismatches; {idx} {a[idx]} vs {b[idx]}')

            run(0)
            run(1)
            check()
            print(f'PASS {n=} {seed=} all FP16 elements and guard rows', flush=True)
        times = [[], []]
        for i in (0, 1, 1, 0) * args.rounds:
            torch.npu.synchronize()
            start = perf_counter()
            run(i, args.iters)
            torch.npu.synchronize()
            times[i].append((perf_counter() - start) * 1e6 / args.iters)
        check()
        ref, test = map(median, times)
        label = 'v11_merge' if args.fused64 else 'v5'
        print(f'{n=} {label}_us={ref:.2f} v11_us={test:.2f} saving_us={ref-test:.2f} samples_us={times}', flush=True)


if __name__ == '__main__':
    main()
