# SPDX-License-Identifier: Apache-2.0
r"""Isolated eager gate probe, not a serving plugin. Use one idle 310P3 only.

From the repo root in the 0.34 CANN image (do not overwrite libmuse_vector):

    root=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
    tik=$root/aarch64-linux/tikcpp/tikcfw
    bisheng -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
        -I"$tik" -I"$tik/impl" -I"$tik/interface" -I"$root/include" \
        -L"$root/lib64" -Wl,-rpath,"$root/lib64" -lruntime -lascendcl \
        muse_glimmer/csrc/gate_prefill.cpp -o /tmp/libmuse_gate_prefill.so
    python3 -Bu muse_glimmer/tests/bench_gate_prefill.py --device 0 \
        --lib /tmp/libmuse_gate_prefill.so

Gate against this device's actual FP16 torch.sigmoid(g) * x, NOT the CPU,
FP32 sigmoid, or vector.cpp. Any bit difference fails, including in next
O-proj INT8 activations and FP32 scales. Only then measure eager ABBA.
"""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median
import time


WIDTH = 1024


def bind(lib):
    fn = C.CDLL(str(lib.resolve(strict=True))).launch_muse_gate_prefill
    fn.argtypes = [C.c_void_p] * 4 + [C.c_uint32]
    fn.restype = C.c_int
    return fn


def launch(torch, fn, x, g, y):
    # Requery current stream after preceding torch ops to respect task queues.
    rc = fn(int(torch.npu.current_stream().npu_stream), x.data_ptr(), g.data_ptr(),
            y.data_ptr(), len(x))
    if rc:
        raise RuntimeError(f"launch_muse_gate_prefill returned {rc}")
    return y


def differences(ref, got):
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise AssertionError("shape or dtype mismatch")
    import torch

    # Compare storage bytes per element, including signs of zero.
    def bits(t):
        return t.cpu().contiguous().reshape(-1).view(torch.uint8).view(-1, t.element_size())

    return int((bits(ref) != bits(got)).any(dim=1).sum())


def check(torch, torch_npu, device, fn, rows):
    x, g = torch.randn(2, rows, WIDTH).half().unbind()
    # Probe all 63,488 finite half gate patterns unmasked by multiplication.
    # Use a separate region with the same exhaustive set as the other input.
    if rows >= 128:
        bits = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.float16)
        finite = bits[torch.isfinite(bits)].reshape(62, WIDTH)
        x[:62].fill_(1)
        g[:62].copy_(finite)
        x[62:124].copy_(finite.flip(0))
        x[124].zero_()
        x[125].mul_(0.0001)
        g[126].fill_(60)
        g[127].fill_(-60)
    a, b = x.to(device), g.to(device)
    guarded = torch.full((rows + 16, WIDTH), -321., dtype=a.dtype, device=device)
    dst = guarded[8:-8]
    for t in (a, b, dst):
        if not t.is_contiguous() or t.data_ptr() % 32 or torch_npu.get_npu_format(t) not in (0, 2):
            raise AssertionError("expected 32-byte aligned ND FP16")
    ref = torch.sigmoid(b) * a
    launch(torch, fn, a, b, dst)
    out = guarded.cpu()
    if not (out[:8].eq(-321).all() and out[-8:].eq(-321).all()):
        raise AssertionError("output guard overwritten")
    if differences(x, a) or differences(g, b):
        raise AssertionError("input modified")
    got = out[8:-8]
    expected = ref.cpu()
    diff = {"fp16": differences(expected, got)}
    if rows >= 128:
        diff["sigmoid"] = differences(expected[:62], got[:62])
    if not (torch.isfinite(expected).all() and torch.isfinite(got).all()):
        raise AssertionError("nonfinite result for finite inputs")
    ref_q, ref_scale = torch_npu.npu_dynamic_quant(ref)
    q, scale = torch_npu.npu_dynamic_quant(dst)
    diff.update(int8=differences(ref_q, q), scale=differences(ref_scale, scale))
    record = {"rows": rows, "different_elements": diff}
    if diff["fp16"]:
        i, j = (expected.view(torch.int16) != got.view(torch.int16)).nonzero()[0]
        record["first_mismatch"] = {"x": float(x[i, j]), "g": float(g[i, j]),
                                    "native": float(expected[i, j]), "kernel": float(got[i, j])}
    print(json.dumps(record), flush=True)
    return not any(diff.values())


def bench(torch, device, fn, rows, iters, rounds):
    x, g = (torch.randn(rows, WIDTH).half().to(device) for _ in range(2))

    def native():
        return torch.sigmoid(g) * x

    def candidate():
        return launch(torch, fn, x, g, torch.empty_like(x))

    for _ in range(4):
        native()
        candidate()
    samples = {"native": [], "candidate": []}
    for run in (native, candidate, candidate, native) * rounds:
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            run()
        torch.npu.synchronize()
        samples[run.__name__].append((time.perf_counter() - start) * 1e6 / iters)
    med = {k: round(median(v), 3) for k, v in samples.items()}
    print(json.dumps({"rows": rows, "median_eager_us": med,
                      "speedup": round(med["native"] / med["candidate"], 3)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, default=[2048, 3616, 4096])
    parser.add_argument("--iters", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.device < 0 or args.iters < 1 or args.rounds < 1 or not all(1 <= r <= 204800 for r in args.rows):
        parser.error("device >= 0, positive iters/rounds, 1..204800 rows required")
    import torch
    import torch_npu

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    fn = bind(args.lib)
    with torch.inference_mode():
        passed = True
        for rows in dict.fromkeys([1, 7, 8, 9, 63, 64, 65, 127, 128, 129, *args.rows]):
            passed &= check(torch, torch_npu, device, fn, rows)
        if not passed:
            return 1
        for rows in args.rows:
            bench(torch, device, fn, rows, args.iters, args.rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
