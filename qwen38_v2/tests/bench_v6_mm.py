# SPDX-License-Identifier: Apache-2.0
"""Standalone Q8 MM only. From qwen38_v2 on an idle 310P3 in the v5 image:

    bash csrc/build_dense_attn_27b_310p.sh csrc/v5_mm.cpp /tmp/v5_mm.so
    bash csrc/build_dense_attn_27b_310p.sh csrc/v6_mm.cpp /tmp/v6_mm.so
    python3 -Bu tests/bench_v6_mm.py /tmp/v5_mm.so /tmp/v6_mm.so --device 0

A=v5 order 0, B=v6. Both use the same device inputs, including the stride-8
row scales and transposed NZ weights. Check against npu_quant_matmul before
ABBA graph timings. No SHM, sampling, model or end-to-end estimate.
--simulate uses NumPy only; it does not emulate the 310P3 event machinery.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
from pathlib import Path
from statistics import median

if __package__:
    from .bench_v5_mm import SHAPES, capture, make_data, mismatch, refs
else:
    from bench_v5_mm import SHAPES, capture, make_data, mismatch, refs

NAMES = ("down", "out", "gate_up", "qkvz")  # v5 hook excludes QKV and the GDN out op


def simulate(np, k, n):
    """Exercise slot reuse across tile boundaries, K/N tails and strided cast."""
    w, ws, inputs = make_data(np, k, n)
    x, pad = inputs[0]
    wnz = w.reshape(n, k // 32, 32).transpose(1, 0, 2).copy()
    xnz = np.full((k // 32, 16, 32), -1, dtype=np.int8)
    xnz[:, :8] = x.reshape(8, k // 32, 32).transpose(1, 0, 2)
    expected = refs(np, np.einsum('mk,nk->mn', x, w, dtype=np.int32), ws, pad)[0]
    actual = np.full((8, n), np.nan, dtype=np.float16)
    slots = np.empty((2, 512 * 128), dtype=np.int8)
    span = n // 8
    for first in range(0, n, span):
        slots[0] = wnz[:16, first:first + 128].ravel()
        chunk = 0
        for t in range(0, span, 128):
            cols = min(128, span - t)
            c = np.zeros((16, cols), dtype=np.int32)
            for p in range(0, k, 512):
                depth = min(512, k - p)
                nt, pk = (t, p + 512) if p + 512 < k else (t + 128, 0)
                if nt < span:
                    width = min(128, span - nt)
                    src = wnz[pk // 32:pk // 32 + 16, first + nt:first + nt + width]
                    slots[1 - chunk % 2, :src.size] = src.ravel()
                a = xnz[p // 32:(p + depth) // 32]
                b = slots[chunk % 2, :depth * cols].reshape(-1, cols, 32)
                c += np.einsum('kmr,knr->mn', a, b, dtype=np.int32)
                chunk += 1
            dot = c.reshape(16, -1, 16).transpose(1, 0, 2).copy()
            nd = np.empty((8, cols), dtype=np.float32)
            for f in range(cols // 16):
                nd[:, f * 16:f * 16 + 16] = dot[f, :8]
            col = first + t
            actual[:, col:col + cols] = nd * ws[col:col + cols] * pad[:, :1]
    if mismatch(np, actual, expected):
        raise AssertionError("streamed NZ indexing or epilogue mismatch")
    print(f"K={k} N={n} CPU streamed NZ and FP16 order 0 OK", flush=True)


def load(path, version):
    fn = getattr(ct.CDLL(str(path.resolve())), f"launch_dense_{version}_mm")
    fn.argtypes = [ct.c_void_p] * 6 + [ct.c_uint32] * 3
    fn.restype = ct.c_int
    return fn


def run(np, torch, npu, launchers, device, name, args):
    k, n, _ = SHAPES[name]
    w, ws, inputs = make_data(np, k, n)

    def upload(a):
        return torch.from_numpy(a).to(device)

    weight = npu.npu_format_cast(upload(w), 29).T
    q = npu.npu_format_cast(upload(inputs[0][0]), 29)
    scales = upload(ws)
    pad = upload(inputs[0][1])
    token = pad[:, 0]
    for tensor, stride, size, formats in ((weight, (1, k), k * n, (29,)),
                                          (q, (k, 1), 16 * k, (29,)),
                                          (scales, (1,), n * 4, (0, 2)),
                                          (token, (8,), 256, (0, 2))):
        if (tensor.stride() != stride or tensor.untyped_storage().nbytes() != size
                or tensor.storage_offset() or tensor.data_ptr() % 32
                or int(npu.get_npu_format(tensor)) not in formats):
            raise RuntimeError("not the expected v5 NZ/scale layout")

    def project(fn):
        out = torch.empty((8, n), dtype=torch.float16, device=device)
        rc = fn(int(torch.npu.current_stream().npu_stream), q.data_ptr(), weight.data_ptr(),
                scales.data_ptr(), token.data_ptr(), out.data_ptr(), k, n, 0)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed: {rc}")
        return out

    def check(out, stage):
        torch.npu.synchronize()
        errors = mismatch(np, expected, out.cpu().numpy())
        if errors:
            raise AssertionError(f"{name}: {stage}: {errors} differing FP16 elements")

    for i, (x, p) in enumerate(inputs):
        if i:
            q.copy_(npu.npu_format_cast(upload(x), 29))
            pad.copy_(upload(p))
        ref = npu.npu_quant_matmul(q, weight, scales, pertoken_scale=token, output_dtype=torch.float16)
        torch.npu.synchronize()
        expected = ref.cpu().numpy().copy()
        if i and not mismatch(np, previous, expected):
            raise AssertionError("replacement did not change native output")
        previous = expected
        for fn in launchers:
            check(project(fn), f"{fn.__name__} eager input {i}")
        if not i:
            graphs, outputs = zip(*(capture(torch, lambda fn=fn: project(fn), args.unroll)
                                    for fn in launchers))
        for j, graph in enumerate(graphs):
            graph.replay()
            check(outputs[j], f"graph {j} input {i}")

    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for graph in graphs:
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    timings = []
    order = (0, 1, 1, 0) * args.rounds
    for j in order:
        start.record()
        for _ in range(args.iters):
            graphs[j].replay()
        end.record()
        torch.npu.synchronize()
        timings.append(start.elapsed_time(end) * 1000 / (args.iters * args.unroll))
        check(outputs[j], f"graph {j} timed replay")
    a, b = (median(t for t, j in zip(timings, order) if j == i) for i in range(2))
    print(json.dumps(dict(shape=name, k=k, n=n, device=args.device, bitwise=True,
                          rounds=args.rounds, iters=args.iters, unroll=args.unroll,
                          abba_us=timings, v5_median_us=a, v6_median_us=b)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v5", type=Path, nargs="?")
    parser.add_argument("v6", type=Path, nargs="?")
    parser.add_argument("--device", type=int)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--shapes", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--unroll", type=int, default=4)
    args = parser.parse_args()
    if min(args.rounds, args.iters, args.unroll) < 1:
        parser.error("counts must be positive")
    if not args.simulate and (not args.v5 or not args.v6 or args.device is None or args.device < 0):
        parser.error("specify --simulate or both libraries and an idle --device")
    import numpy as np
    if args.simulate:
        for name in args.shapes:
            simulate(np, *SHAPES[name][:2])
        return
    import torch
    import torch_npu
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = True
    launchers = load(args.v5, 'v5'), load(args.v6, 'v6')
    with torch.inference_mode():
        for name in args.shapes:
            run(np, torch, torch_npu, launchers, device, name, args)


if __name__ == "__main__":
    main()
