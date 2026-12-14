# SPDX-License-Identifier: Apache-2.0
"""Synthetic TP4 MLP decode A/B on one **idle** 310P3; no model or vLLM engine.

From qwen38_v2 (or qwen38_v2_work), with the current libdense_attn_27b_310p.so:
  python3 tests/bench_w8a8_nz_scale_27b.py --device 0 --rows 48 8 16 24 32

A: deployed T<64 row-parallel producer, FP32 scale [T,8][:,0].
B: same library's grouped producer, FP32 scale [T]. Eight rows per task
   reduce producer parallelism. Only the producer+MM comparison can justify B;
   a faster MM alone does not imply a gain. No changes to serving defaults.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import sys

if __package__:
    from ..patches import dense_attn_ascendc_27b as dense
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from patches import dense_attn_ascendc_27b as dense


SHAPES = {"gate_up": (5120, 8704), "down": (4352, 5120)}


def scale_layout(rows, stride):
    # Both kernels DMA 32 bytes at a time, including the final partial group.
    if stride == 8:
        if dense._scale_params(rows) != (8, (rows, 8)):
            raise ValueError("baseline no longer uses scale stride 8 at this shape")
        return rows, 8
    if stride == 1:
        return (((rows + 7) // 8) * 8,)
    raise ValueError(stride)


def check_equal(torch, baseline, candidate):
    for name, a, b in zip(("int8", "scale", "output", "residual"), baseline, candidate, strict=True):
        if a.dtype != b.dtype or a.shape != b.shape or not torch.isfinite(a).all():
            raise AssertionError(f"{name}: wrong shape, dtype or non-finite baseline")
        if not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
            raise AssertionError(f"{name}: not bitwise equal")


def capture(torch, fn, unroll):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(unroll):
            out = fn()
    torch.npu.synchronize()
    return graph, out


def time_pair(torch, graphs, args):
    # Events bracket device work, not input generation, capture, host copies or validation.
    timings = [[], []]
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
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


def run_case(torch, npu, lib, device, name, rows, args):
    k, n = SHAPES[name]
    # Match maybe_trans_nz(weight[N,K]).transpose(0,1), not cast(weight.T).
    # NPU randint reserves a 512 MiB workspace for this 42.5 MiB weight.
    w = torch.randint(-64, 64, (n, k), dtype=torch.int8).to(device)
    weight = npu.npu_format_cast(w, 29).transpose(0, 1)
    del w
    ws = (torch.rand(n, dtype=torch.float32) * 0.001 + 0.0001).to(device)
    x = torch.randn(rows, k if name == "gate_up" else 2*k, dtype=torch.float16).to(device)
    residual = torch.randn(x.shape, dtype=x.dtype).to(device)
    norm_w = (torch.randn(k, dtype=x.dtype) * 0.1).to(device)
    x[0].zero_()
    residual[0].zero_()

    def variant(stride):
        q = npu.empty_with_format((rows, k), dtype=torch.int8, device=device, acl_format=29)
        if any(int(npu.get_npu_format(t)) != 29 for t in (q, weight)):
            raise RuntimeError("FRACTAL_NZ required for both INT8 tensors")
        pad = torch.empty(scale_layout(rows, stride), dtype=torch.float32, device=device)
        scale = dense._extract_scale_view(pad, rows)
        if scale.stride() != (stride,):
            raise AssertionError(scale.stride())
        res_out = torch.empty_like(x) if name == "gate_up" else torch.empty(0, device=device)

        def mm():
            return npu.npu_quant_matmul(q, weight, ws, pertoken_scale=scale, output_dtype=x.dtype)

        def fused():
            stream = int(torch.npu.current_stream().npu_stream)
            if name == "gate_up":
                rc = lib.launch_dense_add_rmsnorm_quant_fp16(
                    stream, x.data_ptr(), residual.data_ptr(), norm_w.data_ptr(),
                    res_out.data_ptr(), 0, q.data_ptr(), pad.data_ptr(), rows, k,
                    1e-6, 1, 1, 0, 1, 1, stride,
                )
            else:
                rc = lib.launch_dense_swiglu_quant_fp16(
                    stream, x.data_ptr(), q.data_ptr(), pad.data_ptr(), rows, k, 1, stride,
                )
            if rc:
                raise RuntimeError(f"{name}: producer returned {rc}")
            return mm()

        def snapshot(output):
            torch.npu.synchronize()
            # Compare only logical elements, not uninitialized NZ or DMA padding.
            return npu.npu_format_cast(q, 2).cpu(), scale.cpu(), output.cpu(), res_out.cpu()

        return fused, mm, snapshot

    variants = [variant(s) for s in (8, 1)]
    ref = variants[0][2](variants[0][0]())
    check_equal(torch, ref, variants[1][2](variants[1][0]()))
    graphs, outputs = zip(*(capture(torch, fused, args.unroll) for fused, _, _ in variants))
    # Fresh eager reference and a changed live input rule out stale captured buffers.
    x.neg_()
    eager, _, snapshot = variant(8)
    changed = snapshot(eager())
    if torch.equal(ref[2], changed[2]):
        raise AssertionError("mutating input had no effect")
    for graph, output, (_, _, snapshot) in zip(graphs, outputs, variants):
        graph.replay()
        check_equal(torch, changed, snapshot(output))
    a, b = time_pair(torch, graphs, args)
    for output, (_, _, snapshot) in zip(outputs, variants):
        check_equal(torch, changed, snapshot(output))
    mm_graphs = []
    for _, mm, snapshot in variants:
        graph, output = capture(torch, mm, args.unroll)
        graph.replay()
        check_equal(torch, changed, snapshot(output))
        mm_graphs.append(graph)
    ma, mb = time_pair(torch, mm_graphs, args)
    print(f"T={rows:2} {name:7} bitwise=OK median_us stride8->1 "
          f"MM={ma:.2f}->{mb:.2f} producer+MM={a:.2f}->{b:.2f} "
          f"effective_weight_GB/s={k*n/(a*1000):.1f}->{k*n/(b*1000):.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True, help="idle logical NPU index")
    parser.add_argument("--rows", type=int, choices=(8, 16, 24, 32, 48), nargs="+", default=[48, 8])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3, help="ABBA rounds")
    parser.add_argument("--unroll", type=int, default=4, help="calls per captured graph")
    args = parser.parse_args()
    if args.device < 0 or min(args.iters, args.rounds, args.unroll) < 1:
        parser.error("invalid device or nonpositive iteration count")
    import torch
    import torch_npu

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(27)
    lib = dense.get_dense_attn_lib()
    if lib is None:
        parser.error("build libdense_attn_27b_310p.so or set QWEN38_DENSE_ATTN_LIB")
    print(f"{lib._name} device={device} {args.rounds}xABBA {args.iters}x{args.unroll} calls/sample")
    with torch.inference_mode():
        for rows in args.rows:
            for name in SHAPES:
                run_case(torch, torch_npu, lib, device, name, rows, args)


if __name__ == "__main__":
    main()
