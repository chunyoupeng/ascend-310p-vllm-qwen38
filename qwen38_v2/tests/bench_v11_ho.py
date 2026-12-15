#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""v5/v11 HO ABBA on identical precomputed inputs; compare output + FP32 state.

PYTHONPATH=../patches QWEN38_310P_PATCHES=0 QWEN38_GDN_ASCENDC_LIB=/lab/libgdn.so \
  python3 -B bench_v11_ho.py /lab/libv11_ho.so
"""
import argparse
import os
from statistics import median
from time import perf_counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=os.path.abspath)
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
    fns = lib.launch_gdn_chunk_fwd_ho_fp16, gdn._v11_ho(args.library)
    for n in (2048, 1792):
        chunks = n // 64
        seq = torch.tensor([0, chunks], dtype=torch.int32).npu()
        cmap = torch.tensor([[i*64, 64] for i in range(chunks)], dtype=torch.int32).npu()
        for seed in (0, 337, 6251, 20261215):
            gen = torch.Generator().manual_seed(seed)

            def half(h, factor):
                return (torch.randn(h, n, 128, generator=gen) * factor).half().npu()

            q, k, w, u = half(4, .09), half(4, .09), half(12, .01), half(12, .15)
            decay = {0: 0., 337: 2., 6251: .01, 20261215: .05}[seed]
            g = (-torch.rand(12, chunks, 64, generator=gen).cumsum(-1) * decay).npu()
            init = (torch.randn(12, 128, 128, generator=gen) * (.125 if seed else 0.)).npu()
            src = [q, k, w, u, g, init, seq, cmap]
            buffers = [[torch.full((n+2, 12, 128), 42., device=q.device, dtype=q.dtype),
                        torch.full((14, 128, 128), 42., device=q.device, dtype=init.dtype)] for _ in fns]
            for x in src + sum(buffers, []):
                if not x.is_contiguous() or torch_npu.get_npu_format(x) not in (0, 2):
                    raise RuntimeError('expected ND')
            abi = [(torch.npu.current_stream().npu_stream, *(t.data_ptr() for t in src),
                    y[1].data_ptr(), h[1].data_ptr(), n, 1, chunks, 4, 12, 1, 1, 1, 128**-.5)
                   for y, h in buffers]

            def run(i, iters=1):
                fn, params = fns[i], abi[i]
                for _ in range(iters):
                    if fn(*params):
                        raise RuntimeError(f'launch failed {i=} {n=}')

            def check():
                for j, bits in enumerate((torch.int16, torch.int32)):
                    a, b = [pair[j].cpu() for pair in buffers]
                    for x in (a, b):
                        if not torch.isfinite(x).all() or not x[[0, -1]].eq(42).all() or x[1:-1].eq(42).all():
                            raise AssertionError(f'nonfinite or guard changed {seed=} {n=} {j=}')
                    mismatch = a.view(bits) != b.view(bits)
                    if mismatch.any():
                        idx = tuple(mismatch.nonzero()[0].tolist())
                        raise AssertionError(f'{n=} {seed=} {j=}: {mismatch.sum()} mismatches; {idx} {a[idx]} vs {b[idx]}')

            run(0)
            run(1)
            check()
            print(f'PASS {n=} {seed=} FP16 out, FP32 state, guards', flush=True)
        times = [[], []]
        for i in (0, 1, 1, 0) * args.rounds:
            torch.npu.synchronize()
            start = perf_counter()
            run(i, args.iters)
            torch.npu.synchronize()
            times[i].append((perf_counter() - start) * 1e6 / args.iters)
        check()
        ref, test = map(median, times)
        print(f'{n=} v5_us={ref:.2f} v11_us={test:.2f} saving_us={ref-test:.2f} samples_us={times}', flush=True)


if __name__ == '__main__':
    main()
