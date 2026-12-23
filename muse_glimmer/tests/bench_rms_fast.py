# SPDX-License-Identifier: Apache-2.0
"""On a free 310P3 only: python -m muse_glimmer.tests.bench_rms_fast --lib FILE."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median
import time

from muse_glimmer.tests.bench_gate_prefill import differences


def bind(path):
    fn = C.CDLL(str(path.resolve(strict=True))).launch_muse_rms
    fn.argtypes = [C.c_void_p] * 5 + [C.c_uint32, C.c_float, C.c_float]
    fn.restype = C.c_int
    return fn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lib', type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch_npu
    from muse_glimmer.csrc import ops

    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(6251)
    ref, fast = bind(ops._DIR / 'libmuse_vector.so'), bind(args.lib)
    for n in (1, 2, 15, 16, 17, 1808, 2048, 3616, 4095, 4096):
        x = torch.randn(n, 6656).half()
        x[0].zero_()
        x[1::4] *= 0.0001
        x[2::4] *= 8192
        x = x.npu()
        weight, residual = torch.randn(6656).half().npu(), torch.randn_like(x)
        dst = torch.full((n + 2, 6656), 1234.0, dtype=torch.float16).npu()
        y = dst[1:-1]
        for w, r, eps, offset in [(None, None, 1e-5, 0), (weight, None, 1e-5, 0),
                                  (weight, None, 1e-5, 1), (weight, residual, 1e-8, 1)]:
            def launch(fn):
                stream = int(torch.npu.current_stream().npu_stream)
                rc = fn(stream, x.data_ptr(), w.data_ptr() if w is not None else None,
                        r.data_ptr() if r is not None else None, y.data_ptr(), n, eps, offset)
                if rc:
                    raise RuntimeError(f'RMS launch error {rc}')

            launch(ref)
            expected = y.clone()
            y.fill_(-1234.0)
            launch(fast)
            if not (dst[0].cpu() == 1234).all() or not (dst[-1].cpu() == 1234).all():
                raise RuntimeError('guard overwritten')
            bad = differences(expected, y)
            if bad:
                raise RuntimeError(f'FP16 mismatch: {n=} {offset=} {eps=} {bad=}')
            if n < 1024:
                continue
            aq, asc = torch_npu.npu_dynamic_quant(expected)
            bq, bsc = torch_npu.npu_dynamic_quant(y)
            if differences(aq, bq) or differences(asc, bsc):
                raise RuntimeError(f'quantization mismatch: {n=} {offset=} {eps=}')
            if n in (2048, 3616, 4096) and offset == 1:
                samples = [[], []]
                for index in (0, 1, 1, 0) * 3:
                    fn = (ref, fast)[index]
                    launch(fn)
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    for _ in range(12):
                        launch(fn)
                    torch.npu.synchronize()
                    samples[index].append((time.perf_counter() - start) * 1e6 / 12)
                print(json.dumps(dict(rows=n, residual=r is not None, ref_us=median(samples[0]),
                                      fast_us=median(samples[1]))), flush=True)
    print('RMS bitwise, INT8, scales and guard PASS')


if __name__ == '__main__':
    main()
