#!/usr/bin/env python3
"""Compare per-rank v9/v10 B1 20K captures, not TTFT or a communication DAG.

python3 v10_prefill_cycles.py op_summary.csv [--task-time task_time.csv]
    [--baseline old.csv --baseline-task-time old_task_time.csv] [--cycles]

Require an isolated complete request: 4x4096 + 3584 (two WY per GDN), then
32 (one WY per GDN). A cycle runs from the first WY of a GDN/GDN/GDN/full
group to the next group's first WY. Interiors cover 15 cycles per block;
cycle 16 includes the transition to the next block. Tail may include decode.
Compare corresponding interiors, never add the totals to their components.
For --baseline, verify P2 MLP shapes in all 80 cycles and 64 native gate/up
projections on the 32-token tail before reporting candidate minus baseline.
DMA is only what task_time exposes; overlap with op_summary isn't AR time.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import v8_prefill_trace as pre
else:
    import v8_prefill_trace as pre

ROWS = (4096, 4096, 4096, 4096, 3584)
KINDS = {'TransData': 'transdata', 'ConcatD': 'concat', 'Concat': 'concat',
         'ViewCopy': 'view_copy', 'Slice': 'slice', 'StridedSlice': 'slice',
         'StridedCopy': 'strided_copy', 'Transpose': 'transpose', 'Cast': 'cast',
         'TensorMove': 'tensor_move', 'gdn_v8_merge_fp16_kernel': 'gdn_merge'}


def classify(tasks):
    for t in pre.classify(tasks):
        k = 'gdn_conv' if 'conv_prefill' in t.op or 'conv_qkv' in t.op else KINDS.get(t.op, t.kind)
        yield replace(t, kind=k) if k != t.kind else t


def markers(tasks):
    events = [t for t in tasks if t.op in (pre.WY, pre.HO)]
    expected = len(ROWS) * 96 + 48
    if [t.op for t in events] != [pre.WY, pre.HO] * expected or any(
            a.start >= b.start for a, b in zip(events, events[1:])):
        raise ValueError(f'need exactly {expected} ordered WY/HO pairs for one split 20K request; '
                         f'got {sum(t.op == pre.WY for t in events)} WY, {sum(t.op == pre.HO for t in events)} HO')
    return [t.start for t in events[::2]]


def account(tasks, extra, start, end, top):
    aux = None if extra is None else [t for t in extra if t.start < end and t.end > start]
    r = pre.account(tasks, start, end, top, aux)
    out = {k: r[k] for k in ('span_ms', 'kernel_sum_ms', 'kernel_union_ms', 'by_kind')}
    out['uncovered_ms'] = r['disjoint_ms'].get('uncovered', 0)
    out['cross_kind_ms'] = r['disjoint_ms'].get('overlap', 0)
    if top:
        out.update(hot_ops=r['inclusive_ops'], hot_gaps=r['uncovered_between'])
    if aux is not None:
        right, union = start, 0
        for t in aux:  # sorted by start
            if t.kind == 'dma':
                b = min(t.end, end)
                union += max(0, b - max(t.start, right))
                right = max(right, b)
        parts = r['uncovered_breakdown_ms']
        exposed = parts.get('dma', 0)
        out.update(dma_union_ms=pre.trace.ms(union), dma_exposed_ms=exposed,
                   dma_overlap_ms=round(pre.trace.ms(union) - exposed, 6),
                   wait_only_ms=parts.get('wait_only', 0), unattributed_ms=parts.get('unattributed', 0))
    return out


def combine(rows, signs):
    """Sum disjoint interiors, or subtract a matching baseline. Keep signed deltas."""
    result = {}
    for key in sorted(set().union(*(r.keys() for r in rows))):
        if key in ('hot_ops', 'hot_gaps'):
            continue
        if any(isinstance(r.get(key), dict) for r in rows):
            result[key] = combine([r.get(key, {}) for r in rows], signs)
        else:
            result[key] = round(sum(s * r.get(key, 0) for s, r in zip(signs, rows)), 6)
    return result


def report(raw, extra=None, top=8, cycles=False):
    tasks = list(classify(raw))
    extra = sorted(extra, key=lambda t: t.start) if extra is not None else None
    marks = markers(tasks)
    start, end = tasks[0].start, max(t.end for t in tasks)
    blocks = []
    for i, rows in enumerate(ROWS):
        edges = marks[96*i:96*(i+1)+1:6]
        a, b = edges[0], edges[-1]
        current = [t for t in tasks if t.start < b and t.end > a]
        # Gate-up projections should be P2 on all 64 layers. Missing shape
        # metadata is not evidence of the right row count; report it explicitly.
        gates = [(t.start, pre.projection(t.shape)[1]) for t in current if t.kind == 'w8_gate_up']
        sizes = Counter(n for _, n in gates)
        if any(n is not None and n != rows // 2 for n in sizes):
            raise ValueError(f'block {i+1}: expected P2 gate_up rows={rows // 2}, got {sizes}')
        verified = sizes == {rows // 2: 128} and all(
            sum(l <= t < r for t, _ in gates) == 8 for l, r in zip(edges, edges[1:]))
        block = dict(block=i+1, rows=rows, gate_up_verified=verified,
                     interior=account(current, extra, a, edges[-2], top),
                     transition=account(current, extra, edges[-2], b, 0))
        if cycles:
            block['cycles'] = [account(current, extra, l, r, 0) for l, r in zip(edges, edges[1:-1])]
        blocks.append(block)
    tail_gates = sum(t.start >= marks[480] and t.kind == 'w8_gate_up' and
                     pre.projection(t.shape)[1] == 32 for t in tasks)
    return dict(blocks=blocks, interior75=combine([b['interior'] for b in blocks], [1]*len(blocks)),
                tail_gate_up_32=tail_gates, layout_verified=tail_gates == 64 and all(
                    b['gate_up_verified'] for b in blocks),
                leading=account(tasks, extra, start, marks[0], 0) if start < marks[0] else None,
                tail=account(tasks, extra, marks[480], end, 0), capture_span_ms=pre.trace.ms(end-start))


def load(path, aux, top, cycles):
    raw = pre.trace.load(path)
    ext = pre.trace.supplemental(aux, raw) if aux else None
    return {dev: report(tasks, ext.get(dev, []) if ext is not None else None, top, cycles)
            for dev, tasks in raw.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--task-time', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--baseline-task-time', type=Path)
    parser.add_argument('--cycles', action='store_true', help='also emit each of the 15 interior cycles per block')
    parser.add_argument('--top', type=int, default=8)
    args = parser.parse_args()
    if args.top < 0 or (args.baseline_task_time and not args.baseline):
        parser.error('need --top >= 0; --baseline-task-time requires --baseline')
    if args.baseline and bool(args.task_time) != bool(args.baseline_task_time):
        parser.error('use matching task_time files for both runs or neither')
    try:
        runs = load(args.csv, args.task_time, args.top, args.cycles)
        baseline = load(args.baseline, args.baseline_task_time, 0, False) if args.baseline else None
        if baseline and baseline.keys() != runs.keys():
            raise ValueError('baseline devices differ')
        if baseline and not all(row['layout_verified'] for run in (runs, baseline) for row in run.values()):
            raise ValueError('cannot compare: expected eight P2 gate_up per cycle and 64x32 gate_up on tail')
        for dev, row in runs.items():
            if baseline:
                ref = baseline[dev]
                row['baseline'] = str(args.baseline)
                row['delta_capture_ms'] = round(row['capture_span_ms'] - ref['capture_span_ms'], 6)
                row['delta75'] = combine([row['interior75'], ref['interior75']], [1, -1])
                for block, old in zip(row['blocks'], ref['blocks']):
                    block['delta'] = combine([block['interior'], old['interior']], [1, -1])
                    block['delta_transition'] = combine([block['transition'], old['transition']], [1, -1])
            print(json.dumps(dict(path=str(args.csv), device=dev, **row)))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
