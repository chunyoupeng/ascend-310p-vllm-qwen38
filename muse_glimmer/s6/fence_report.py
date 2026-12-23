"""Replay opt-in C stagger diagnostics. No direct or serving latency claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from .phase_report import phases


STAGES = ('o_head', 'o_mid', 'o_tail', 'down_head', 'down_mid', 'down_tail')


def fences(lines: Iterable[str], session: str) -> list[dict]:
    wave = {}
    calls = {rank: {} for rank in range(4)}
    offsets = {}
    for line in lines:
        if session not in line:
            continue
        if '[Muse wave] ' in line:
            entry = json.loads(line.split('[Muse wave] ', 1)[1])
            if entry['session'] != session or entry['role'] != 'C':
                continue
            phases(entry)
            rank = entry['rank']
            if rank in wave or entry['stagger_layers'] != 52:
                raise ValueError('expected one full C stagger trace per rank')
            wave[rank] = entry
        elif '[Muse fence] ' in line:
            entry = json.loads(line.split('[Muse fence] ', 1)[1])
            if entry['session'] != session:
                continue
            rank = entry['rank']
            offset = entry['wall_offset_us']
            if rank not in calls or offsets.setdefault(rank, offset) != offset:
                raise ValueError('unknown rank or clock origin changed')
            for idx, op in enumerate(entry['calls'], entry['first']):
                if idx in calls[rank]:
                    raise ValueError('duplicate collective')
                calls[rank][idx] = op
    if (wave.keys() != calls.keys() or len({e['rows'] for e in wave.values()}) != 1
            or any(set(ops) != set(range(52 * 6)) for ops in calls.values())):
        raise ValueError('incomplete rank or call coverage')
    rows = wave[0]['rows']
    edge = (rows + 63) // 64 * 16
    widths = (edge, rows - 2 * edge, edge) * 2
    result = []
    prev_end = [0] * 4
    for i in range(52 * 6):
        layer, stage = divmod(i, 6)
        operations = [calls[r][i] for r in range(4)]
        for rank, (index, count, entered, ready, done) in enumerate(operations):
            if (index != layer or count != widths[stage]
                    or not prev_end[rank] <= entered <= ready <= done):
                raise ValueError('unexpected layer, row count, or nonmonotone fence clocks')
        _, _, entered, ready, done = zip(*operations)
        # Latest-rank critical intervals, not a sum of per-rank stalls.
        result.append(dict(session=session, layer=layer, stage=STAGES[stage], rows=widths[stage],
                           last_ready_rank=ready.index(max(ready)),
                           last_enter_wall_us=max(t + offsets[r] for r, t in enumerate(entered)),
                           last_done_wall_us=max(t + offsets[r] for r, t in enumerate(done)),
                           entry_skew_us=max(entered) - min(entered),
                           ready_skew_us=max(ready) - min(ready),
                           exposed_sync_us=max(ready) - max(entered),
                           collective_tail_us=max(done) - max(ready),
                           gap_us=max(entered) - max(prev_end) if i else None,
                           rank_sync_us=[b-a for a, b in zip(entered, ready)]))
        prev_end = done
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('session')
    args = parser.parse_args()
    with args.log.open() as lines:
        for call in fences(lines, args.session):
            print(json.dumps(call, allow_nan=False))
