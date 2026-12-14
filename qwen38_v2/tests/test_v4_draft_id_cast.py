# SPDX-License-Identifier: Apache-2.0
"""Exact DFlash2 integer ID packing and global top-k on synthetic TP4 logits.

python3 tests/test_v4_draft_id_cast.py
python3 tests/test_v4_draft_id_cast.py --device npu:0 --bench  # idle 310P only

Simulate ranks 0..2 by their packed rows. Time rank 3 local FP16 top-k,
packing, concatenating the peers and global top-k only. No TP communication,
model weights, or claims about end-to-end throughput.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
from dflash2_opt_27b import _candidate_topk

WIDTH, K = 62080, 16


class _Peers:
    world_size = 4

    def __init__(self, rows, device):
        self.peers = torch.empty(3 * rows, 2 * K, device=device)

    def all_gather(self, packed, dim):
        self.packed = packed
        return torch.cat((self.peers, packed), dim=dim)


def _fixture(rows, case):
    # Each row has 64 clear peaks including both extremes of each shard.
    # Unique global maxima permit a separate oracle; tie ordering is checked
    # against the original device operation, not torch.topk on a different ISA.
    logits = torch.rand(4, rows, WIDTH, dtype=torch.float16)
    for rank in range(4):
        cols = [0, WIDTH - 1] + [11 + case + i * 177 for i in range(K - 2)]
        vals = 120 - 4 * torch.arange(K) - (rank + case) % 4
        if case == 2:
            vals = vals // 8
        logits[rank, :, cols] = vals.half()
    if case == 3:
        logits[3, :, -64:] = -float("inf")
    vals, ids = torch.topk(logits[:3], K)
    ids += torch.arange(3)[:, None, None] * WIDTH
    peers = torch.cat((vals.float(), ids.float()), -1).view(-1, 2 * K)
    truth = torch.topk(logits.transpose(0, 1).reshape(rows, -1), K)
    return logits[3], peers, truth


def _variant(local, group, via_i32):
    def run():
        vals, ids = _candidate_topk(local, K, 3 * WIDTH, group, via_i32)
        return vals, ids, group.packed

    if local.device.type == "cpu":
        return run
    for _ in range(3):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = run()
    torch.npu.synchronize()

    def replay():
        graph.replay()
        return result

    return replay


def _compare(batch, device):
    rows = 7 * batch
    local = torch.zeros(rows, WIDTH, dtype=torch.float16, device=device)
    group = _Peers(rows, device)
    group.peers.zero_()
    runs = [_variant(local, group, flag) for flag in (False, True)]
    for case in range(4):
        fresh, peers, (expected_vals, expected_ids) = _fixture(rows, case)
        local.copy_(fresh)
        group.peers.copy_(peers)
        original, candidate = [tuple(t.cpu() for t in run()) for run in runs]
        for a, b in zip(original, candidate):
            if a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise AssertionError(f"B{batch} case {case}: payload or global top-k differs")
        vals, ids, packed = candidate
        assert vals.dtype == packed.dtype == torch.float32 and ids.dtype == torch.int64
        assert torch.equal(vals, expected_vals.float())
        if case != 2:
            assert torch.equal(ids, expected_ids)
        if case == 0:
            assert ids.min() == 0 and ids.max() == 4 * WIDTH - 1
    # Graph inputs must outlive replay even if the kernels only reference addresses.
    return runs, local, group


def test_exact_topk():
    for batch in (1, 4):
        _compare(batch, torch.device("cpu"))


def _bench(batch, runs):
    times = [[], []]
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for i in (0, 1, 1, 0) * 3:
        torch.npu.synchronize()
        start.record()
        for _ in range(20):
            runs[i]()
        end.record()
        torch.npu.synchronize()
        times[i].append(start.elapsed_time(end) * 1000 / 20)
    a, b = map(median, times)
    print(f"B{batch} local+global topk graph (simulated gather) median {a:.2f} -> {b:.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(294)
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
        torch.npu.config.allow_internal_format = True
        torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device(args.device)
    with torch.inference_mode():
        for batch in (1, 4):
            runs, local, group = _compare(batch, device)
            print(f"PASS B{batch} TP payload, top-k values and token IDs bitwise: ties, padding, boundaries")
            if args.bench and device.type == "npu":
                _bench(batch, runs)
