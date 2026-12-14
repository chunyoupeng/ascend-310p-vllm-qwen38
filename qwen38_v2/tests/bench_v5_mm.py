# SPDX-License-Identifier: Apache-2.0
"""Synthetic, idle 310P3 only. Compare Q8 TP4 projection MM, not the model.

From qwen38_v2 in the v0.34.0rc1-310p image:
    bash csrc/build_dense_attn_27b_310p.sh csrc/v5_mm.cpp /tmp/v5_mm.so
    python3 -Bu tests/bench_v5_mm.py /tmp/v5_mm.so --device 0

A is npu_quant_matmul with the existing row-parallel producer's stride-8
scale and transposed NZ weight. B consumes the same tensors and writes ND.
Only bitwise matched ordering(s) may be timed. Includes no RMSNorm, SHM,
SiLU, draft work, sampling or vLLM. --simulate checks layout on CPU/NumPy.
"""
from __future__ import annotations

import argparse
import ctypes as ct
from pathlib import Path
from statistics import median

# (K,N,number per verification step), per rank. The GDN out projection also
# has (1536,5120); its GEMM lives inside a separate registered custom op.
SHAPES = {"gate_up": (5120, 8704, 64), "down": (4352, 5120, 64),
          "qkvz": (5120, 4096, 48), "qkv": (5120, 3584, 16),
          "out": (1536, 5120, 64)}
ORDERS = ("dot*w*x", "dot*x*w", "dot*(w*x)")


def make_data(np, k, n):
    rng = np.random.default_rng(38000 + k + n)
    w = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
    w[0] = 127
    w[-1] = -128
    ws = rng.uniform(1e-4, 2e-3, n).astype(np.float32)
    # Row 3 dotted with columns 1:4 gives exactly 16002. These FP32
    # scales straddle different FP16 rounding boundaries for the 3 orders.
    w[1:4] = 0
    w[1:4, 0] = 126
    ws[1:4] = [0.00036698501207865775, 0.001760244951583445, 0.001231600996106863]
    inputs = []
    for i in range(3):
        x = rng.integers(-127, 128, size=(8, k), dtype=np.int8)
        x[0] = 0
        x[1] = 127 if i == 0 else -127
        x[2, ::2], x[2, 1::2] = -127, 127
        # Keep only element 0 of each 32-byte producer slot live.
        pad = np.full((8, 8), np.nan, dtype=np.float32)
        pad[:, 0] = rng.uniform(1e-5, 0.04, 8)
        x[3] = 0
        x[3, 0] = 127
        pad[3, 0] = 0.0214
        inputs.append((x, pad))
    return w, ws, inputs


def refs(np, dot, ws, pad):
    d = dot.astype(np.float32)
    s = pad[:, :1]
    return tuple(np.ascontiguousarray(t.astype(np.float16)) for t in
                 (d * ws * s, d * s * ws, d * (s * ws)))


def mismatch(np, a, b):
    if a.shape != b.shape or a.dtype != np.float16 or b.dtype != a.dtype:
        raise AssertionError("wrong logical shape or output type")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError("non-finite output")
    return int(np.count_nonzero(a.view(np.uint16) != b.view(np.uint16)))


def simulate(np, k, n):
    """Validate the blocked reads and ND writes against direct int32 GEMM."""
    w, ws, inputs = make_data(np, k, n)
    x, pad = inputs[0]
    wnz = np.ascontiguousarray(w.reshape(n, k // 32, 32).transpose(1, 0, 2))
    xnz = np.full((k // 32, 16, 32), -1, dtype=np.int8)
    xnz[:, :8] = x.reshape(8, k // 32, 32).transpose(1, 0, 2)
    direct = np.einsum('mk,nk->mn', x, w, dtype=np.int32)
    result = np.zeros_like(direct)
    for core in range(8):
        for col in range(core * 64, n, 8 * 64):
            c = np.zeros((16, 64), dtype=np.int32)
            for step in range(0, k // 32, 16):
                c += np.einsum('kmr,knr->mn', xnz[step:step + 16],
                               wnz[step:step + 16, col:col + 64], dtype=np.int32)
            nz = c.reshape(16, 4, 16).transpose(1, 0, 2).copy()
            for f in range(4):
                j = col + f * 16
                result[:, j:j + 16] = nz[f, :8]
    np.testing.assert_array_equal(result, direct)
    outputs = refs(np, result, ws, pad)
    if not all(mismatch(np, outputs[i], outputs[j]) for i in range(3) for j in range(i)):
        raise AssertionError("inputs do not distinguish FP32 multiplication orders")
    print(f"K={k} N={n} CPU NZ tile indexing and int32 dots OK", flush=True)


def capture(torch, fn, unroll):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(unroll):
            out = fn()
    torch.npu.synchronize()
    return graph, out


def bench(torch, graphs, args):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    timings = [[], []]
    for graph in graphs:
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    for i in (0, 1, 1, 0) * args.rounds:
        start.record()
        for _ in range(args.iters):
            graphs[i].replay()
        end.record()
        torch.npu.synchronize()
        timings[i].append(start.elapsed_time(end) * 1000 / (args.iters * args.unroll))
    return [median(times) for times in timings]


def run(np, torch, npu, launch, device, name, args):
    k, n, count = SHAPES[name]
    w, ws, inputs = make_data(np, k, n)

    def to_device(a):
        return torch.from_numpy(a).to(device)

    weight = npu.npu_format_cast(to_device(w), 29).T
    scales = to_device(ws)
    q = npu.npu_format_cast(to_device(inputs[0][0]), 29)
    pad = to_device(inputs[0][1])
    token = pad[:, 0]
    if (any(int(npu.get_npu_format(t)) != 29 or t.storage_offset() for t in (weight, q))
            or token.stride() != (8,) or not q.is_contiguous() or not weight.T.is_contiguous()):
        raise RuntimeError("expected base-address NZ q, transposed NZ W and stride-8 x scale")

    def ref():
        return npu.npu_quant_matmul(q, weight, scales, pertoken_scale=token, output_dtype=torch.float16)

    def candidate(order):
        y = torch.empty((8, n), dtype=torch.float16, device=device)
        stream = int(torch.npu.current_stream().npu_stream)
        rc = launch(stream, q.data_ptr(), weight.data_ptr(), scales.data_ptr(),
                    token.data_ptr(), y.data_ptr(), k, n, order)
        if rc:
            raise RuntimeError(f"v5_mm launch failed: {rc}")
        return y

    def read(t):
        torch.npu.synchronize()
        return t.cpu().numpy().copy()

    initial = read(ref())
    dot = np.einsum('mk,nk->mn', inputs[0][0], w, dtype=np.int32)
    oracle = refs(np, dot, ws, inputs[0][1])
    cpu_errors = [mismatch(np, initial, r) for r in oracle]
    device_errors = [mismatch(np, initial, read(candidate(i))) for i in range(3)]
    print(f"{name} FP16 differing elements by {ORDERS}: CPU={cpu_errors} Cube={device_errors}", flush=True)
    if device_errors[0] or device_errors.count(0) != 1:
        raise AssertionError("runtime order dot*w*x is not the unique bitwise match; skipping benchmark")
    order = 0
    graphs, outputs = zip(*(capture(torch, fn, args.unroll) for fn in (ref, lambda: candidate(order))))
    for x, p in inputs[1:]:
        # Both captured graphs must reread the live q + row scales.
        q.copy_(npu.npu_format_cast(to_device(x), 29))
        pad.copy_(to_device(p))
        expected = read(ref())
        if not mismatch(np, initial, expected):
            raise AssertionError("input replacement had no effect")
        for i, (g, out) in enumerate(zip(graphs, outputs)):
            g.replay()
            if mismatch(np, expected, read(out)):
                raise AssertionError(f"graph {i} failed bitwise comparison after input replacement")
        initial = expected
    a, b = bench(torch, graphs, args)
    if any(mismatch(np, initial, read(out)) for out in outputs):
        raise AssertionError("failed bitwise comparison after timed replays")
    print(f"{name} Q8 bitwise OK order={ORDERS[order]} median_us={a:.2f}->{b:.2f} "
          f"effective_weight_GB/s={k*n/(a*1000):.1f}->{k*n/(b*1000):.1f} "
          f"count={count}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path, nargs="?")
    parser.add_argument("--device", type=int)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--shapes", choices=SHAPES, nargs="+", default=list(SHAPES))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--unroll", type=int, default=4)
    args = parser.parse_args()
    if min(args.rounds, args.iters, args.unroll) < 1:
        parser.error("counts must be positive")
    if not args.simulate and (args.lib is None or args.device is None or args.device < 0):
        parser.error("specify --simulate or the library path and an idle --device")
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
    launch = ct.CDLL(str(args.lib.resolve())).launch_dense_v5_mm
    launch.argtypes = [ct.c_void_p] * 6 + [ct.c_uint32] * 3
    launch.restype = ct.c_int
    with torch.inference_mode():
        for name in args.shapes:
            run(np, torch, torch_npu, launch, device, name, args)


if __name__ == "__main__":
    main()
