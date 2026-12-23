# SPDX-License-Identifier: Apache-2.0
"""Compare native W8A8 prefill MLP and experimental QuantBatchMatmulV3 path."""

import os
from statistics import median
import time

import torch
import torch_npu as npu
from muse_glimmer.csrc.prefill import qbm, swiglu


def measure(fn):
    fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 200)
    return round(median(samples), 3)


def mm(q, w, ws, xs):
    return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)


def main():
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(int(os.getenv("DEVICE", "0")))
    torch.set_num_threads(4)
    torch.manual_seed(17)

    def w(n, k):
        x = torch.randint(-127, 128, (n, k), dtype=torch.int8).npu()
        return npu.npu_format_cast(x, 29).T, (torch.rand(n) * 0.0003).npu()

    gu, gs = w(9984, 6656)
    dw, ds = w(6656, 4992)
    for m in (64, 4096):
        x = torch.randn(m, 6656).half().npu()
        q, xs = npu.npu_dynamic_quant(x)
        nz = npu.npu_format_cast(q, 29)
        gold = mm(q, gu, gs, xs)
        packed = qbm(nz, gu, gs, xs)
        expected = npu.npu_dynamic_quant(npu.npu_swiglu(gold))
        fused = swiglu(packed)

        def nd(t):
            return npu.npu_format_cast(t, 2).cpu()

        print(
            "qbm", m, "bitwise equal", torch.equal(nd(packed), gold.cpu()), flush=True
        )
        assert torch.equal(nd(packed), gold.cpu())
        diff = (nd(fused[0]).short() - expected[0].cpu().short()).abs()
        print(
            "swiglu",
            m,
            "max",
            int(diff.max()),
            "match",
            float((diff == 0).float().mean()),
            "scale max",
            float((fused[1].cpu() - expected[1].cpu()).abs().max()),
            flush=True,
        )
        assert diff.max() <= 1

        def stock():
            q, xs = npu.npu_dynamic_quant(x)
            q, xs = npu.npu_dynamic_quant(npu.npu_swiglu(mm(q, gu, gs, xs)))
            return mm(q, dw, ds, xs)

        def candidate():
            q, xs = npu.npu_dynamic_quant(x)
            q, xs = swiglu(qbm(npu.npu_format_cast(q, 29), gu, gs, xs))
            return mm(q, dw, ds, xs)

        a, b = stock().cpu().float(), candidate().cpu().float()
        # Summing 27M squared elements in FP32 on Kunpeng can report
        # cosine > 1.0. Accumulate norms/dot in FP64 instead.
        av, bv = a.flatten().double(), b.flatten().double()
        cosine = torch.dot(av, bv) / (av.norm() * bv.norm())
        print(
            "MLP cosine",
            float(cosine),
            "max_diff",
            float((a - b).abs().max()),
            flush=True,
        )
        assert 0.999 < cosine <= 1.0 + 1e-12
        print(
            "rows",
            m,
            "ms stock",
            measure(stock),
            "candidate",
            measure(candidate),
            "gu_stock",
            measure(lambda: mm(q, gu, gs, xs)),
            "gu_qbm",
            measure(lambda: qbm(nz, gu, gs, xs)),
            flush=True,
        )


if __name__ == "__main__":
    main()
