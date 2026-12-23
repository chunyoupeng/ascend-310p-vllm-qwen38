"""Offline, not measured: replay ABC layer dependencies for candidate whole-page shifts.

Input is ONE matched stagger cohort. Preserve each observed layer's local
work, replay the two serialized 1GbE links, and compare predicted deltas to
the same model at the measured partition. Never use this for admission.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from .phase_report import report


def traces(bench: Path, log: Path) -> list[dict]:
    records = [r for r in report(bench, log) if not r['warmup']]
    sessions = {r['session'] for r in records}
    if (len(sessions) < 3 or len(records) != 12 * len(sessions)
            or len({(r['total'], r['effort']) for r in records}) != 1
            or any(r['stagger_layers'] != 52 for r in records)):
        raise ValueError('need at least 3 complete stagger ABC measurements')
    ranks = {}
    for line in log.read_text().splitlines():
        if '[Muse wave] ' not in line:
            continue
        entry = json.loads(line.split('[Muse wave] ', 1)[1])
        ranks[entry['session'], entry['role'], entry['rank']] = entry
    result = []
    trials = [json.loads(line) for line in bench.read_text().splitlines()]
    summary = trials[-1]
    if (summary.get('rounds') != len(sessions) or summary.get('fallback') is not False
            or '3' not in summary.get('median_s', {})
            or len({t['request_sha256'] for t in trials}) != 1):
        raise ValueError('need one completed benchmark with a matching prompt')
    for trial in trials:
        if trial.get('session') not in sessions:
            continue
        # One path per leader pair; the effective link rate below is shared
        # by BOTH independent heads. Do not sum the two rank timelines.
        for rank in (0, 2):
            path = [ranks[trial['session'], role, rank] for role in 'ABC']
            result.append(dict(rows=tuple(e['rows'] for e in path),
                               layers=[e['profile_us']['layers'] for e in path],
                               tail=[e['profile_us']['tail'] for e in path],
                               ahead=path[2]['recv_ahead'],
                               observed=trial['prefill_s'] * 1e6,
                               overhead=trial['prefill_s'] * 1e6 - path[2]['elapsed_s'] * 1e6
                               + path[2]['profile_us']['setup'] + path[2]['profile_us']['close']))
    if len({(x['rows'], x['ahead']) for x in result}) != 1:
        raise ValueError('mixed receive modes or layouts')
    return result


def replay(trace: dict, rows: tuple[int, int, int], rate: float, fixed_spikes: bool) -> float:
    """Microseconds. The two full-duplex NICs may work concurrently.

    Rate is effective B/us (116 MB/s measured by a sequential model copy,
    not assumed TLS throughput). A/B export and start B's own send before
    importing the global A packet. C cannot consume either early. A and B
    wait at close for the C acknowledgement, not before every compute step.
    """
    old, layers = trace['rows'], trace['layers']
    floor = [[min(v[2] for i, v in enumerate(stream) if (i % 4 == 3) == flag)
              for flag in (False, True)] for stream in layers]
    ratio = [n / m for n, m in zip(rows, old)]
    # Difference of median full vs SWA intervals approximates the additional
    # attention cost sensitive to context. Preserve the remainder per row.
    def scale(j, gap, full):
        base = typical[j][full]
        extra = max(0, base - typical[j][0]) if full else 0
        span = sum(rows[:j]) + rows[j] / 2
        prev = sum(old[:j]) + old[j] / 2
        spike = max(0, gap - base * 1.5) if fixed_spikes else 0
        return (gap - spike + extra * (span / prev - 1)) * ratio[j] + spike

    typical = [[median(stream[i][0] for i in range(1, 52) if (i % 4 == 0) == flag)
                for flag in (False, True)] for stream in layers]
    ready = [0., 0., 0.]
    ab = bc = 0.
    for i in range(52):
        full = i % 4 == 3
        for j, stream in enumerate(layers):
            gap, prep = stream[i][:2]
            ready[j] += (scale(j, gap, i % 4 == 0) if i else gap) + prep * ratio[j]
        a_bytes = 1024 * (rows[0] if full else 2048)
        b_bytes = 1024 * (rows[1] if full else 2048)
        ab = max(ab, ready[0]) + a_bytes / rate
        bc = max(bc, ready[1]) + b_bytes / rate
        ready[1] = max(ready[1] + floor[1][full], ab)
        if full:
            bc = max(bc, ready[1]) + a_bytes / rate
        ready[2] = max(ready[2] + floor[2][full], bc)
        for j, stream in enumerate(layers):
            ready[j] += sum(stream[i][3:])
    return max(ready[j] + scale(j, trace['tail'][j], True) for j in range(3)) + trace['overhead']


def fit(bench: Path, log: Path, cap: int, cap_gaps: bool = False) -> dict:
    paths = traces(bench, log)
    if cap_gaps:
        # Sensitivity analysis only: suppress bursts on the simulated path,
        # never on the input benchmark, reference median or reported evidence.
        for path in paths:
            for stream in path['layers']:
                for full in (False, True):
                    ids = [i for i in range(1, 52) if (i % 4 == 0) == full]
                    limit = 1.5 * median(stream[i][0] for i in ids)
                    for i in ids:
                        stream[i][0] = min(stream[i][0], limit)
    old = paths[0]['rows']
    conditions = [(rate, fixed) for rate in (105., 116.) for fixed in (False, True)]
    observed = median(t['observed'] for t in paths)
    def estimates(rows):
        return [median(replay(t, rows, *c) for t in paths) for c in conditions]
    anchor = estimates(old)
    choices = []
    for a in range(old[0], cap + 1, 128):
        for b in range(old[1], cap + 1, 128):
            rows = (a, b, sum(old) - a - b)
            if rows[-1] < 3072:
                break
            delta = [round((x - y) / 1000, 2) for x, y in zip(estimates(rows), anchor)]
            choices.append(dict(rows=rows, shift_pages=((a-old[0])//128, (b-old[1])//128),
                                delta_ms=delta, worst_ms=max(delta)))
    choices.sort(key=lambda x: (x['worst_ms'], median(x['delta_ms'])))
    return dict(benchmark=bench.name, mode='offline_hypothesis_only', original=old, cap_gaps=cap_gaps,
                observed_prefill_ms=round(observed / 1000, 2),
                uncalibrated_anchor_ms=[round(t / 1000, 2) for t in anchor],
                rate_MB_s_fixed_spikes=conditions, candidates=choices[:8])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench', type=Path)
    parser.add_argument('log', type=Path)
    parser.add_argument('--cap', type=int, default=6912)
    parser.add_argument('--cap-gaps', action='store_true', help='simulate a lower-jitter host as a sensitivity check')
    args = parser.parse_args()
    print(json.dumps(fit(args.bench, args.log, args.cap, args.cap_gaps), allow_nan=False))
