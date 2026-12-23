"""Replay host-side S6 phases, one JSON line per collaborative request and rank."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

from ..bench_routes import check_ranks
from ..prefill import Segment


def phases(entry: dict) -> dict:
    p = entry['profile_us']
    layers = p['layers']
    if len(layers) != 52 or any(len(row) != 5 for row in layers):
        raise ValueError('missing per-layer phases')
    times = [p['setup'], p['tail'], p['close'], *(x for r in layers for x in r)]
    if (any(type(x) is not int or x < 0 for x in times)
            or abs(sum(times) - entry['elapsed_s'] * 1e6) > len(times) / 2 + 1
            or abs(sum(row[2] for row in layers) - entry['wait_s'] * 1e6) > 27
            or not 0 <= entry['exchange_s'] <= entry['elapsed_s'] < math.inf):
        raise ValueError('host phase accounting mismatch')
    # Arrival gap i+1 belongs to the work *following* cache import i. This
    # includes CPU scheduling and synchronization, not just the attention kernel.
    after = [r[0] for r in layers[1:]] + [p['tail']]
    result = dict(role=entry['role'], rank=entry['rank'], rows=entry['rows'],
                  recv_ahead=entry['recv_ahead'], stagger_layers=entry['stagger_layers'],
                  elapsed_ms=round(entry['elapsed_s'] * 1000, 3),
                  exchange_ms=round(entry['exchange_s'] * 1000, 3),
                  setup_ms=p['setup'] / 1000, first_gap_ms=layers[0][0] / 1000,
                  close_ms=p['close'] / 1000)
    for full, label in ((False, 'swa_ms'), (True, 'global_ms')):
        indices = [i for i in range(52) if (i % 4 == 3) == full]
        rows = [(*layers[i][1:], after[i]) for i in indices]
        result[label] = dict(zip(('prepare', 'wait', 'table', 'fill_submit', 'after'),
                                 (sum(col) / 1000 for col in zip(*rows))))
    return result


def report(bench: Path, log: Path) -> Iterable[dict]:
    logs = [line for line in log.read_text().splitlines() if '[Muse wave] ' in line]
    for line in bench.read_text().splitlines():
        row = json.loads(line)
        if row.get('mode') != 'collaborative':
            continue
        session = row['session']
        records = [line for line in logs if session in line]
        plan = tuple(Segment(**s) for s in row['actual'])
        check_ranks(session, plan, records, expect_stagger_tail=row.get('expect_stagger_tail'),
                    expect_recv_ahead=row.get('expect_recv_ahead'))
        for record in records:
            entry = json.loads(record.split('[Muse wave] ', 1)[1])
            if entry['session'] == session:
                yield dict(session=session, total=row['total'], effort=row['effort'],
                           round=row['round'], warmup=row['warmup'], **phases(entry))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench', type=Path)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    for item in report(args.bench, args.log):
        print(json.dumps(item, allow_nan=False))
