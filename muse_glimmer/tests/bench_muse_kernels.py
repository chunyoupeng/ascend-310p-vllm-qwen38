# SPDX-License-Identifier: Apache-2.0
"""Single-rank NPU graph microbenchmark. Not a model TPS estimate."""

import statistics
import time

import torch
import torch_npu

from muse_glimmer.csrc import ops


def bench(name, fn, repeat=100):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    # Amortize graph dispatch. Record one long prefill or 32 decode ops;
    # wall time includes replay overhead, but no Python op dispatch.
    inner = 32 if repeat >= 32 else 1
    repeat = max(1, repeat // inner)
    with torch.npu.graph(g):
        for _ in range(inner):
            out = fn()
    times = []
    for _ in range(5):
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(repeat):
            g.replay()
        torch.npu.synchronize()
        times.append(1e6 * (time.perf_counter() - start) / (repeat * inner))
    print(
        f"{name}: median {statistics.median(times):.2f} us/op ({inner}/graph)",
        flush=True,
    )
    del out


def main():
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    for k, n in [(6656, 9984), (4992, 6656), (6656, 1280), (6656, 1024), (1024, 6656)]:
        w = torch_npu.npu_format_cast(
            torch.randint(-127, 128, (n, k), dtype=torch.int8).npu(), 29
        ).T
        ws = torch.full((n,), 0.01).npu()
        for m in (8, 16, 32):
            x = torch_npu.npu_format_cast(
                torch.randint(-127, 128, (m, k), dtype=torch.int8).npu(), 29
            )
            xs = torch.full((m,), 0.01).npu()
            bench(f"MM {m}x{k}x{n}", lambda: ops.mm(x, w, ws, xs))
    for page_size in (64, 128):
        table = torch.randperm(20480 // page_size, dtype=torch.int32).npu()
        cache = tuple(
            x.npu() for x in torch.randn(2, 20480 // page_size, 8, page_size, 16).half()
        )
        for m in (1, 16, 4096):
            q = torch.randn(m, 1024).half().npu()
            length = torch.tensor([20480], dtype=torch.int32).npu()
            for window in [2048, 0]:
                bench(
                    f"NZ{page_size} {m}x20480 W={window}",
                    lambda: ops.attention(q, *cache, table, length, window),
                    3 if m > 16 else 50,
                )
    x = torch.randn(16, 6656).half().npu()
    w = torch.randn(6656).half().npu()
    qkv, cs, y = (torch.randn(16, d).half().npu() for d in (1280, 128, 1024))
    logits = torch.randn(16, 50512).npu()
    bench("RMS 16", lambda: ops.rms(x, w, 1e-8, 1))
    bench("QK+RoPE 16", lambda: ops.qk(qkv, cs))
    bench("gate 16", lambda: ops.gate(y, y))
    bench("softcap 16x50512", lambda: ops.softcap(logits))


if __name__ == "__main__":
    main()
