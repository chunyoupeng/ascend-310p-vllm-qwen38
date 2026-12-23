# SPDX-License-Identifier: Apache-2.0
"""Benchmark token-major K/V transfer; isolated rank, eager, no model/socket.

    python3 -B -m muse_glimmer.tests.bench_wave_tokens --cpu
    python3 -B -m muse_glimmer.tests.bench_wave_tokens --device 0 --page-size 128

Checks exact host wire and receiver NZ29 storage including untouched pages.
Times include pack+D2H and H2D+scatter with separate stream fences, not slot
construction, network, local KV write, attention or cross-rank fan-out. Use
--chunk 4096 if the target limits native reshape_and_cache row count.
"""

import argparse
import json
import math
import statistics
import time

import torch

from muse_glimmer.csrc.wave_tokens import TokenPlan, export_tokens
from muse_glimmer.tests.bench_wave_pages import (
    _cache_pair,
    _check_bits,
    _physical,
    _read,
    _slots,
)


def _reject_bad(size):
    for table, start, count in [
        ([-1, 6, 3], size, 3 * size),
        ([-1, 6, 3, 2], size + 1, 2 * size),
        ([-1, 6, 3, 2], size, 2 * size - 1),
        *[([-1, 6, 3, p, 1], size, 3 * size) for p in (-1, 0, 1, 3, 5, 8, 0.5)],
    ]:
        try:
            TokenPlan(
                table,
                start=start,
                count=count,
                page_size=size,
                capacity=8,
                owned={1, 2, 3, 6},
                device="cpu",
            )
        except ValueError:
            continue
        raise AssertionError("invalid mapping or unaligned range accepted")


def _case(args, size, start, count):
    npu = args.device is not None
    device = f"npu:{args.device}" if npu else "cpu"
    # SWA: slice last W out of a longer chunk. Also use a nonzero offset on
    # full layers to catch K/V views accidentally read from the slab base.
    offset = min(start, 5632)
    full = torch.randint(-4096, 4096, (count + offset, 1280), dtype=torch.int16).half()
    full[:, 1152] = -0.0
    original = torch.randint(
        -4096, 4096, (count + offset, 128), dtype=torch.int16
    ).half()
    original[:, 1] = 0.0
    qkv = full.to(device, copy=True)
    keys = original.to(device, copy=True)
    k = keys[offset:]
    v = qkv[offset:, 1152:]
    if v.stride() != (1280, 1):
        raise AssertionError("expected strided V from [rows,1280]")
    want = torch.stack((original[offset:], full[offset:, 1152:])).reshape(2, -1)
    capacity = count // size + 19
    ids = (torch.randperm(capacity - 1)[: count // size + 1] + 1).tolist()
    table = [-1] * (start // size) + ids
    sentinel = torch.full((2, capacity * size, 1, 128), 8192.0, dtype=torch.float16)
    sentinel[1].neg_()
    dst = _cache_pair(sentinel, size, npu)
    expected = sentinel.clone()
    expected[:, _slots(table, torch.arange(start, start + count), size)] = want.view(
        2, count, 1, 128
    )
    storage = torch.full(
        (2 * count * 128 + 512,), 16384.0, dtype=torch.float16, pin_memory=npu
    )
    wire = storage[256:-256].view(2, -1)
    guard = storage[:256].clone()
    if npu:
        torch.npu.synchronize()
    t0 = time.perf_counter_ns()
    plan = TokenPlan(
        table,
        start=start,
        count=count,
        page_size=size,
        capacity=capacity,
        owned=set(ids),
        device=device,
    )
    if npu:
        torch.npu.synchronize()
    plan_us = (time.perf_counter_ns() - t0) * 1e-3

    def verify():
        _check_bits("prefix guard", storage[:256], guard)
        _check_bits("suffix guard", storage[-256:], guard)
        _check_bits("wire", wire, want)
        _check_bits("sender K", keys.cpu(), original)
        _check_bits("sender QKV", qkv.cpu(), full)
        for i in range(2):
            _check_bits(
                "receiver + sentinel", _read(dst[i]), _physical(expected[i], size)
            )

    export_tokens(k, v, wire, size)
    _check_bits("wire before fill", wire, want)
    plan.fill(*dst, wire, chunk=args.chunk)
    verify()
    row = dict(page=size, start=start, count=count, wire_bytes=wire.numel() * 2)
    if not npu:
        return row
    send, recv, both = [], [], []
    torch.npu.synchronize()
    for j in range(args.warmup + args.repeat):
        t0 = time.perf_counter_ns()
        export_tokens(k, v, wire, size)
        t1 = time.perf_counter_ns()
        plan.fill(*dst, wire, chunk=args.chunk)
        t2 = time.perf_counter_ns()
        if j >= args.warmup:
            send.append((t1 - t0) * 1e-6)
            recv.append((t2 - t1) * 1e-6)
            both.append((t2 - t0) * 1e-6)
    verify()
    row.update(
        plan_us=round(plan_us, 2),
        pack_d2h_ms=round(statistics.median(send), 4),
        h2d_scatter_ms=round(statistics.median(recv), 4),
        serial_ms=round(statistics.median(both), 4),
        p95_ms=round(sorted(both)[math.ceil(0.95 * len(both)) - 1], 4),
        under_5ms=statistics.median(both) < 5,
    )
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true", help="offline self test (default)")
    mode.add_argument("--device", type=int, help="single NPU index (e.g. 0)")
    parser.add_argument("--seed", type=int, default=6021)
    parser.add_argument("--page-size", type=int, choices=(64, 128))
    parser.add_argument("--chunk", type=int, choices=(0, 4096), default=0)
    parser.add_argument("--repeat", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    rows = []
    result = dict(
        passed=False,
        device="cpu" if args.device is None else f"npu:{args.device}",
        seed=args.seed,
        chunk=args.chunk,
        cases=rows,
    )
    try:
        if args.repeat < 1 or args.warmup < 0:
            raise ValueError("need repeat>=1 and warmup>=0")
        torch.set_num_threads(2)
        if args.device is not None:
            import torch_npu  # noqa: F401

            torch.npu.config.allow_internal_format = True
            torch.npu.set_device(args.device)
            result.update(repeat=args.repeat, warmup=args.warmup, storage="NZ29")
        torch.manual_seed(args.seed)
        for size in [args.page_size] if args.page_size else [128, 64]:
            _reject_bad(size)
            for start, count in [(5632, 2048), (7680, 6656), (0, 7680), (0, 14336)]:
                result["current"] = [size, start, count]
                rows.append(_case(args, size, start, count))
        result.pop("current")
        result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    print(json.dumps(result, separators=(",", ":")), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
