"""Opt-in B1 diagnostic, not part of the performance measurement path.

Reconstruct p from TP4's gathered, post-processed local top-k logits. Store
probabilities only. CPU double precision can differ at a top-p boundary from
the FP32 NPU verifier, so these figures diagnose acceptance, not correctness.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def target(candidates: list[tuple[float, int]], k: int, temperature: float, top_p: float) -> dict[int, float]:
    pairs = sorted(candidates, key=lambda item: -item[0])
    cutoff = pairs[k - 1][0]
    mass = {t: math.exp((v - pairs[0][0]) / temperature) for v, t in pairs if v >= cutoff}
    budget = (1 - top_p) * sum(mass.values())
    for token in reversed(list(mass)[1:]):
        if mass[token] > budget:
            break
        budget -= mass.pop(token)
    total = sum(mass.values())
    return {t: value / total for t, value in mass.items()}


def row_stats(p: dict[int, float], q: dict[int, float], proposed: int) -> tuple[float, float, float, float]:
    if q.get(proposed, 0) <= 0 or not math.isclose(sum(q.values()), 1, abs_tol=1e-5):
        raise ValueError('missing proposal or invalid q mass')
    return (p.get(proposed, 0), q[proposed], sum(min(p.get(t, 0), v) for t, v in q.items()),
            sum(p.get(t, 0) for t in q))


def trace(gathered, sparse, sampled_inputs, num_sampled, width: int, scores) -> None:
    """Rank 0, one explicitly isolated long request, T=.6 / top-k=20 / top-p=.95."""
    candidates = gathered.reshape(4, width, 20, 2).cpu().tolist()
    q_ids = sparse.cand_ids.cpu().tolist()
    q_probs = sparse.cand_probs.cpu().tolist()
    proposals = sampled_inputs.cpu().tolist()[1:]
    if proposals != sparse.draft_tokens.cpu().tolist()[:-1] or not all(sparse.valid_mask.cpu().tolist()[:-1]):
        raise ValueError('stale or misaligned sparse draft rows')
    stats = []
    by_temp = {temperature: [] for temperature in (.3, .45, .6, .75, .9, 1.2)}
    previous = 0
    for i, token in enumerate(proposals):
        p = target([(v, int(t)) for shard in candidates for v, t in shard[i]], 20, .6, .95)
        q = dict(zip(q_ids[i], q_probs[i], strict=True))
        stats.append(row_stats(p, q, token))
        edges = list(zip(scores[i][previous], q_ids[i], strict=True))
        for temperature, curve in by_temp.items():
            proposal = target(edges, len(edges), temperature, 1.0)
            curve.append(sum(min(v, p.get(t, 0)) for t, v in proposal.items()))
        previous = q_ids[i].index(token)
    selected_p, selected_q, agreement, coverage = zip(*stats, strict=True)
    record = dict(p=selected_p, q=selected_q, agreement=agreement, coverage=coverage,
                  accepted=int(num_sampled.item()) - 1, untruncated_q_overlap=by_temp)
    with Path('/tmp/muse-overlap.jsonl').open('a') as out:
        print(json.dumps(record, allow_nan=False), file=out)
