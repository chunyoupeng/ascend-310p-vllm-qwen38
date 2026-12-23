"""Analyze one instrumented, serial B1 request. No timing or counterfactual TPS."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
import sys

from qwen38_v2.tests.v6_block_verify import estimate


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError('missing instrumented steps')
    width = len(records[0]['p'])
    if width not in (3, 5, 7):
        raise ValueError('expected K = 3, 5 or 7')
    for r in records:
        if (not 0 <= r['accepted'] <= width or any(len(r[k]) != width for k in ('p', 'q', 'agreement', 'coverage'))
                or any(not 0 <= a <= c <= 1.000001 for a, c in zip(r['agreement'], r['coverage']))):
            raise ValueError('inconsistent candidate probabilities')
    serial, block = zip(*(estimate(r['p'], r['q']) for r in records), strict=True)
    positions = []
    for i in range(width):
        # Include the first rejected position, never a suffix that wasn't reached.
        live = [r for r in records if r['accepted'] >= i]
        if not live:
            break
        overlap = {t: mean(r['untruncated_q_overlap'][t][i] for r in live)
                   for t in records[0]['untruncated_q_overlap']}
        positions.append(dict(position=i + 1, reached=len(live), accepted=sum(r['accepted'] > i for r in live),
                              missed_target_support=sum(r['p'][i] == 0 for r in live),
                              agreement=mean(r['agreement'][i] for r in live),
                              coverage=mean(r['coverage'][i] for r in live), untruncated_q_overlap=overlap))
    return dict(diagnostic_only=True, k=width, steps=len(records), realized=1 + mean(r['accepted'] for r in records),
                estimated_serial=float(mean(serial)), estimated_block=float(mean(block)), positions=positions)


if __name__ == '__main__':
    print(json.dumps(summarize([json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]),
                     indent=2, allow_nan=False))
