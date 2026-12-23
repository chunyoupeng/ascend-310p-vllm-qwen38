# SPDX-License-Identifier: Apache-2.0
"""Self-test or benchmark one rank's one-head K+V transfer, no model/network.

    python3 -B -m muse_glimmer.tests.bench_wave_pages --cpu
    python3 -B -m muse_glimmer.tests.bench_wave_pages --device 0

Uses stock _npu_reshape_and_cache to seed real NZ29 physical pages, verifies
against an independent CPU token-level oracle. Timings: hot eager serial
export + fill with a current stream fence at each boundary, same pinned
wire allocation, no socket transfer, rank fan-out or allocation. Planning
is reported separately; no reuse after a block remap. `passed` is bitwise
correctness, not throughput. Do not interpret CPU self-test as NPU evidence.
"""

import argparse
import json
import math
import statistics
import time

import torch

from muse_glimmer.csrc.wave_pages import PagePlan


def _check_bits(tag, actual, expected):
    if actual.shape != expected.shape or not torch.equal(
        actual.view(torch.int16), expected.view(torch.int16)
    ):
        raise AssertionError(f"{tag}: FP16 storage mismatch")


def _physical(tokens, page_size):
    return tokens.view(-1, page_size, 8, 16).transpose(1, 2).contiguous()


def _cache_pair(tokens, page_size, npu):
    if not npu:
        return tuple(_physical(x, page_size) for x in tokens)
    import torch_npu

    shape = (tokens.size(1) // page_size, 8, page_size, 16)
    cache = tuple(
        torch_npu.empty_with_format(
            shape, device="npu", dtype=torch.float16, acl_format=29
        )
        for _ in range(2)
    )
    if not all(torch_npu.get_npu_format(x) == 29 for x in cache):
        raise RuntimeError("failed to allocate NZ29 caches")
    for begin in range(0, tokens.size(1), 4096):
        end = min(begin + 4096, tokens.size(1))
        torch_npu._npu_reshape_and_cache(
            key=tokens[0, begin:end].npu(),
            value=tokens[1, begin:end].npu(),
            key_cache=cache[0],
            value_cache=cache[1],
            slot_indices=torch.arange(begin, end, dtype=torch.int32).npu(),
        )
    return cache


def _read(cache):
    if cache.device.type == "cpu":
        return cache
    import torch_npu

    return torch_npu.npu_format_cast(cache, 2).cpu()


def _negative_checks(size):
    # The unused SWA prefix can be unmapped, but every active page must be
    # live and a unique destination, even w.r.t. pages outside the range.
    table = [-1, 6, 3, 2, 1]
    kwargs = dict(
        start=size, count=3 * size, page_size=size, capacity=8, owned={1, 2, 3, 6}
    )
    PagePlan(torch.tensor(table, dtype=torch.int32), **kwargs)
    for invalid in ([-1, 6, 3], *[[-1, 6, 3, p, 1] for p in (-1, 0, 1, 3, 5, 8, 0.5)]):
        try:
            PagePlan(invalid, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid block table {invalid}")


def _slots(table, positions, size):
    return torch.tensor(table)[positions // size] * size + positions % size


def _case(args, size, start, count):
    npu = args.device is not None
    first = start // size
    stop = (start + count + size - 1) // size
    capacity = stop - first + 19

    def mapping():
        ids = (torch.randperm(capacity - 1)[: stop - first + 1] + 1).tolist()
        return [-1] * first + ids, set(ids)

    src_table, src_live = mapping()
    dst_table, dst_live = mapping()
    meta = dict(page_size=size, start=start, count=count, capacity=capacity)
    before = time.perf_counter_ns()
    tx = PagePlan(src_table, owned=src_live, **meta)
    rx = PagePlan(dst_table, owned=dst_live, **meta)
    plan_us = (time.perf_counter_ns() - before) * 1e-3

    # Finite FP16 payload including +/-zero; full destination sentinel oracle
    # covers prefix/suffix *within* a touched page and all unused physical IDs.
    shape = (2, capacity * size, 1, 128)
    tokens = torch.randint(-4096, 4096, shape, dtype=torch.int16).half()
    tokens[..., 0] = -0.0
    tokens[..., 1] = 0.0
    sentinel = torch.full(shape, 8192.0, dtype=torch.float16)
    sentinel[1].neg_()
    src = _cache_pair(tokens, size, npu)
    dst = _cache_pair(sentinel, size, npu)
    for i in range(2):
        _check_bits("initial sender", _read(src[i]), _physical(tokens[i], size))
        _check_bits("initial receiver", _read(dst[i]), _physical(sentinel[i], size))

    # CPU reference works with individual [token,head,128] vectors, not byte runs.
    positions = torch.arange(start, start + count)
    logical = tokens[:, _slots(src_table, positions, size)]
    expected = sentinel.clone()
    expected[:, _slots(dst_table, positions, size)] = logical
    pieces = []
    for page in range(first, stop):
        lo, hi = max(0, page * size - start), min(count, (page + 1) * size - start)
        pieces.append(
            logical[:, lo:hi].reshape(2, -1, 8, 16).transpose(1, 2).reshape(2, -1)
        )
    expected_wire = torch.cat(pieces, dim=1)
    storage = torch.empty(2 * count * 128 + 512, dtype=torch.float16, pin_memory=npu)
    storage.fill_(16384.0)
    host = storage[256:-256].view(tx.wire_shape)
    guard = storage[:256].clone()

    def verify():
        _check_bits("wire", host, expected_wire)
        _check_bits("prefix guard", storage[:256], guard)
        _check_bits("suffix guard", storage[-256:], guard)
        for i in range(2):
            _check_bits("sender", _read(src[i]), _physical(tokens[i], size))
            _check_bits(
                "receiver + sentinel", _read(dst[i]), _physical(expected[i], size)
            )

    tx.export(*src, host)
    _check_bits("export before fill", host, expected_wire)
    rx.fill(*dst, host)
    verify()
    report = dict(
        page=size,
        start=start,
        count=count,
        wire_bytes=host.numel() * 2,
        copies=[2 * len(tx.runs), 2 * len(rx.runs)],
    )
    if not npu:
        return report
    d2h, h2d, total = [], [], []
    torch.npu.synchronize()
    for j in range(args.warmup + args.repeat):
        t0 = time.perf_counter_ns()
        tx.export(*src, host)
        t1 = time.perf_counter_ns()
        rx.fill(*dst, host)
        t2 = time.perf_counter_ns()
        if j >= args.warmup:
            d2h.append((t1 - t0) * 1e-6)
            h2d.append((t2 - t1) * 1e-6)
            total.append((t2 - t0) * 1e-6)
    verify()
    report.update(
        plan_us=round(plan_us, 2),
        d2h_ms=round(statistics.median(d2h), 4),
        h2d_ms=round(statistics.median(h2d), 4),
        serial_ms=round(statistics.median(total), 4),
        p95_ms=round(sorted(total)[math.ceil(0.95 * len(total)) - 1], 4),
        under_5ms=statistics.median(total) < 5.0,
    )
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--device", type=int, help="single NPU index (e.g. 0)")
    mode.add_argument(
        "--cpu", action="store_true", help="self-test without NPU (default)"
    )
    parser.add_argument(
        "--page-size", type=int, choices=(64, 128), help="default: both"
    )
    parser.add_argument("--seed", type=int, default=6021)
    parser.add_argument("--repeat", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    rows = []
    result = dict(
        device="cpu" if args.device is None else f"npu:{args.device}",
        seed=args.seed,
        passed=False,
        cases=rows,
    )
    try:
        if args.repeat < 1 or args.warmup < 0:
            raise ValueError("need repeat >= 1 and warmup >= 0")
        torch.set_num_threads(2)
        if args.device is not None:
            import torch_npu  # noqa: F401

            torch.npu.config.allow_internal_format = True
            torch.npu.set_device(args.device)
            result.update(repeat=args.repeat, warmup=args.warmup, storage="NZ29")
        torch.manual_seed(args.seed)
        for size in [args.page_size] if args.page_size else [128, 64]:
            _negative_checks(size)
            for start, count in [
                (5632, 2048),
                (7680, 6656),
                (0, 7680),
                (0, 14336),
                (12291, 2048),
                (size - 3, 5),
            ]:
                rows.append(_case(args, size, start, count))
        result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    print(json.dumps(result, separators=(",", ":")), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
