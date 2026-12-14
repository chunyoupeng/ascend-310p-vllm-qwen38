# SPDX-License-Identifier: Apache-2.0
"""Synthetic DFlash2 context selection checks; no model or NPU required.

python3 qwen38_v2/tests/test_dflash2_ctx_views_27b.py [--bench] [--device npu:0]
The optional benchmark measures only selection + local_aux packing, not GEMM,
attention, or end-to-end token throughput. NPU runs require an idle device.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen38_v2.patches.dflash2_opt_27b import DFlash2Speculator310P, _context_token_indices


def _pack(positions, aux, spans, enabled):
    # TP=4, rank 1 of five 5120-wide auxiliary layers: 3840 + 2560.
    idx = _context_token_indices(spans, len(positions), positions.device, enabled)
    rows = slice(0, len(positions)) if idx is None else idx
    pos = positions if idx is None else positions[rows]
    return pos, torch.cat((aux[0][rows, 1280:], aux[1][rows, :2560]), -1)


def test_selection(device="cpu"):
    n = 32
    pos = torch.arange(n, dtype=torch.int32, device=device) % 8 + 2044
    # Auxiliary tensors may be graph-padded beyond num_tokens.
    aux = [torch.randn(n + 8, 5120, dtype=torch.float16, device=device) for _ in range(2)]
    for spans, expected in [
        ([(7, 0, n)], None),
        ([(7, 0, 8), (2, 8, n)], slice(0, n)),
        ([(7, 5, n)], slice(5, n)),
        ([(7, 3, 8), (2, 8, 19), (5, 19, 29)], slice(3, 29)),
        ([(7, 0, 8), (2, 16, n)], torch.Tensor),
    ]:
        idx = _context_token_indices(spans, n, device, True)
        if expected is torch.Tensor:
            assert isinstance(idx, torch.Tensor)
        else:
            assert idx == expected
        ref = _pack(pos, aux, spans, False)
        actual = _pack(pos, aux, spans, True)
        assert all(torch.equal(a, b) for a, b in zip(actual, ref))


def _ring_updates(enabled):
    # Exercise the actual propose loop up to the chunked-prompt return. Replace
    # only the projection with tagged rows, so wrong slot/column writes show up.
    spec = DFlash2Speculator310P.__new__(DFlash2Speculator310P)
    spec.device = torch.device("cpu")
    spec.enable_ctx_views = enabled
    spec.W, spec.num_spec_tokens = 8, 7
    spec.req_states = SimpleNamespace()
    spec._slot_req_id = [None] * 4
    spec._slot_is_prob = torch.ones(4, 8, dtype=torch.int32)
    spec._ctx_start_cpu = np.zeros(4, dtype=np.int32)
    spec.k_ring = torch.zeros(4, 1, 1, 8, 2)
    spec.v_ring = torch.zeros_like(spec.k_ring)
    spec.ring_pos = torch.full((4, 8), -1, dtype=torch.int32)

    def project(aux, pos, token_indices):
        idx = slice(0, len(pos)) if token_indices is None else token_indices
        k = aux[0][idx].reshape(1, 1, len(pos), 2)
        return k, k + 1

    spec.model = SimpleNamespace(project_context_kv=project)
    states = []
    # Reversed/disjoint slots, skipped prompt chunk, ring wrap and reuse
    # after a prefix cache hit. Each tuple: slot, request, start, count, prompt.
    for rows in [
        [(3, "a", 4, 4, 12), (1, "b", 0, 3, 15), (0, "c", 0, 5, 12)],
        [(1, "b", 3, 10, 15), (0, "c", 5, 4, 12)],
        [(3, "a", 8, 3, 12), (0, "c", 9, 2, 12)],
        [(1, "next", 100, 3, 105)],
    ]:
        slots, ids, starts, counts, prompts = zip(*rows)
        n = sum(counts)
        pos = torch.cat([torch.arange(s, s + c) for s, c in zip(starts, counts)])
        batch = SimpleNamespace(num_reqs=len(rows), num_tokens=n, req_ids=ids,
                                query_start_loc_np=np.cumsum([0, *counts]), positions=pos[None],
                                idx_mapping=torch.tensor(slots), idx_mapping_np=np.array(slots),
                                seq_lens_np=np.add(starts, counts), prefill_len_np=np.array(prompts))
        aux = torch.stack((pos, torch.arange(n)), dim=1).float()
        spec.propose(batch, None, None, None, [aux], None, None, None, None, None, None)
        states.extend(t.clone() for t in (spec.ring_pos, spec.k_ring, spec.v_ring))
    assert sorted(spec.ring_pos[1].tolist()) == [-1] * 5 + [100, 101, 102]
    return states


def test_mixed_verification(device="cpu"):
    spec = DFlash2Speculator310P.__new__(DFlash2Speculator310P)
    spec.device, spec.enable_prob_draft = torch.device(device), True
    spec.K, spec.max_slots, spec.num_spec_tokens = 16, 4, 7
    slots = torch.arange(4, device=device)
    ids = torch.arange(4 * 7 * 16, dtype=torch.int32).reshape(4, 7, 16).to(device)
    spec._slot_cand_ids = torch.zeros(4, 8, 16, dtype=torch.int32, device=device)
    spec._slot_draft_probs = torch.zeros_like(spec._slot_cand_ids, dtype=torch.float32)
    spec._slot_draft_tokens = torch.full((4, 8), -1, dtype=torch.int32, device=device)
    spec._slot_is_prob = torch.zeros_like(spec._slot_draft_tokens)
    spec._store_sparse_draft_probs(slots, ids, ids.float(), ids[:, :, 0].contiguous(),
                                   torch.ones(4, dtype=torch.int32, device=device))
    for lengths in ([7, 7, 7, 7], [3, 3, 3, 3], [0, 5, 7, 3], [1, 0, 2, 0]):
        order = [3, 0, 2, 1]
        cu = np.cumsum([0] + [n + 1 for n in lengths])
        batch = SimpleNamespace(idx_mapping_np=np.array(order), idx_mapping=torch.tensor(order, device=device),
                                num_reqs=4, cu_num_logits_np=cu)
        out = spec.get_sparse_draft_probs(batch, int(cu[-1]))
        tokens = [v for i, n in zip(order, lengths) for v in [*range(i * 112, i * 112 + n * 16, 16), -1]]
        assert out.draft_tokens.cpu().tolist() == tokens
        assert out.valid_mask.cpu().tolist() == [int(v != -1) for v in tokens]
        assert out.cand_ids.cpu()[:, 0].tolist() == [max(0, v) for v in tokens]
        assert torch.equal(out.cand_probs.cpu(), out.cand_ids.cpu().float())


def test_ring_updates():
    assert all(torch.equal(a, b) for a, b in zip(_ring_updates(False), _ring_updates(True)))


def bench(device):
    sync = torch.npu.synchronize if device.startswith("npu") else lambda: None
    for b, q in ((1, 8), (2, 8), (4, 8), (8, 8), (1, 4096)):
        n = b * q
        pos = torch.arange(n, dtype=torch.int32, device=device) % q
        aux = [torch.ones(n, 5120, device=device, dtype=torch.float16) for _ in range(2)]
        # W=2048: the long prefill projects only the retained tail.
        spans = [(7 - i, q * i + max(0, q - 2048), q * (i + 1)) for i in range(b)]
        iterations = 50 if q == 8 else 1
        samples = [[], []]
        for i in range(10):
            for enabled in (i % 2, 1 - i % 2):
                sync()
                start = time.perf_counter()
                for _ in range(iterations):
                    _pack(pos, aux, spans, enabled)
                sync()
                if i:
                    samples[enabled].append((time.perf_counter() - start) * 1e6 / iterations)
        old, new = map(median, samples)
        print(f"{device} B={b} Q={q} pack median: {old:.1f} -> {new:.1f} us ({old / new:.2f}x)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    test_selection(args.device)
    test_mixed_verification(args.device)
    test_ring_updates()
    print("PASS selection and ring updates")
    if args.bench:
        bench(args.device)
