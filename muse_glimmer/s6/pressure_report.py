"""Join docker logs -t C0 host phases to CPU cgroup deltas. Diagnostic only."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Iterable


def join(samples: list[dict], lines: Iterable[str]) -> Iterable[dict]:
    for line in lines:
        if '[Muse wave] ' not in line:
            continue
        trace = json.loads(line.split('[Muse wave] ', 1)[1])
        if trace['rank'] != 0 or trace['role'] != 'C':
            continue
        # Container log timestamp is just after close; latency to stdout is unknown.
        end = datetime.fromisoformat(line.split()[0].replace('Z', '+00:00')).timestamp()
        start = end - trace['elapsed_s']
        if samples[0]['ts_ns'] / 1e9 > start or samples[-1]['ts_ns'] / 1e9 < end:
            continue
        p = trace['profile_us']
        t = start + p['setup'] / 1e6
        spans = []
        for i, row in enumerate(p['layers']):
            t += sum(row) / 1e6
            after = p['layers'][i + 1][0] if i < 51 else p['tail']
            spans.append((t, t + after / 1e6, i, after))
        if len(spans) != 52 or abs(spans[-1][1] + p['close'] / 1e6 - end) > 0.00015:
            raise ValueError('incomplete or inconsistent host intervals')
        for a, b in zip(samples, samples[1:]):
            left, right = a['ts_ns'] / 1e9, b['ts_ns'] / 1e9
            if not start <= left < right <= end:
                continue
            dt = right - left
            groups = a['totals_us']
            cores = {k: round((b['totals_us'][k][0] - v[0]) / (dt * 1e6), 2) for k, v in groups.items()}
            waits = [(b['main'][k][1] - v[1]) / 1e6 for k, v in a['main'].items()]
            # Fraction of a window covered by layer work taking >2x the typical
            # 20K SWA (55ms) or Full (125ms). Do not remove any measured sample.
            overlap = [(i, us, min(right, finish) - max(left, begin))
                       for begin, finish, i, us in spans if begin < right and finish > left]
            slow = sum(seconds for i, us, seconds in overlap if us > (250000 if i % 4 == 3 else 110000))
            yield dict(session=trace['session'], rows=trace['rows'], ts_ns=a['ts_ns'],
                       layers=[i for i, _, _ in overlap], slow_fraction=round(slow / dt, 3),
                       cores=cores, max_main_wait_ms=round(max(waits), 3),
                       pressure_ms=round((b['totals_us']['muse'][2] - groups['muse'][2]) / 1000, 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('timestamped_log', type=Path)
    args = parser.parse_args()
    data = list(map(json.loads, args.samples.read_text().splitlines()))
    for item in join(data, args.timestamped_log.read_text().splitlines()):
        print(json.dumps(item, allow_nan=False))
