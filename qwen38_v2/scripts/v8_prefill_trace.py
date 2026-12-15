#!/usr/bin/env python3
"""Per-rank TP4 prefill accounting from msprof op_summary, not client TTFT.

python3 v8_prefill_trace.py op_summary*.csv [--top 12]
python3 v8_prefill_trace.py op_summary.csv --task-time task_time.csv

Use one isolated B1 capture from before the first layer. Each 48-WY interval
runs from WY #1 to the next block's WY #1, NOT from one request boundary to
another. The leading and open-tail slices are included, not extrapolated;
the tail may include decode. Check marker phase and projection rows before
comparing intervals. Never add ranks, windows to capture, or inclusive sums
to disjoint wall slices. Inferred AR gaps are a subset of uncovered time
(including launch stalls), not measured communication or recoverable time.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import v4_trace as trace
else:
    import v4_trace as trace

WY = 'gdn_prefill_wy_prep_fp16_kernel'
HO = 'gdn_chunk_fwd_ho_fp16_kernel'
PROJECTIONS = {(5120, 8704): 'gate_up', (4352, 5120): 'down', (1536, 5120): 'out',
               (5120, 4096): 'qkvz', (5120, 3584): 'qkv_gate', (5120, 62080): 'lm_head'}


def projection(shape):
    """Recover TP4 [M,K] x [K,N] from ND or 310P int8 NZ input tensors."""
    dims = [tuple(map(int, re.findall(r'-?\d+', s))) for s in shape.split(';')]
    if len(dims) < 2:
        return 'unknown', None
    x, w = dims[:2]
    if len(x) == 2:
        rows, k = x
    elif len(x) == 4 and x[-2:] == (16, 32):
        k = x[0] * 32
        # NZ only exposes the padded row count. Use the per-token scale if present.
        rows = None
        if len(dims) >= 4 and len(dims[3]) == 1 and (dims[3][0] + 15) // 16 == x[1]:
            rows = dims[3][0]
    else:
        return 'unknown', None
    if len(w) == 2 and k in w:
        n = w[1] if w[0] == k else w[0]
    elif len(w) == 4 and w[-2:] == (16, 32) and w[0] * 32 == k:
        n = w[1] * 16
    else:
        return 'unknown', rows
    return PROJECTIONS.get((k, n), 'unknown'), rows


def classify(tasks):
    in_wy = False
    for t in sorted(tasks, key=lambda t: t.start):
        name = re.sub('[^a-z0-9]', '', t.op.lower())
        kind = t.kind
        if t.op == WY:
            kind, in_wy = 'gdn_wy', True
        elif t.op == HO:
            kind, in_wy = 'gdn_ho', False
        elif name.startswith('gdnsolvetril'):
            kind = 'gdn_wy'
        elif name.startswith(('quantbatchmatmul', 'quantmatmul')):
            kind, in_wy = 'w8_' + projection(t.shape)[0], False
        elif in_wy and name.startswith(('batchmatmul', 'batchmm', 'bmm')):
            kind = 'gdn_bmm'
        elif 'attention' in name and kind == 'other':
            kind = 'attention'
        yield replace(t, kind=kind)


def account(tasks, start, end, top, extra):
    # Clip intersecting tasks, including kernels that started in an earlier
    # window. Zero-duration endpoints retain gaps to the exact window edges
    # in v4's disjoint sweep; they aren't counted as tasks.
    clipped = [replace(t, start=max(start, t.start), end=min(end, t.end))
               for t in tasks if t.start < end and t.end > start]
    bounds = [trace.Task(x, x, '', '') for x in (start, end)]
    wall = trace.summary(clipped + bounds, top, extra=extra)
    counts, sums, unions, right = Counter(), Counter(), Counter(), {}
    ar_count, ar_gaps, shapes = Counter(), Counter(), Counter()
    last, candidate = start, None
    for t in clipped:
        k = t.kind
        counts[k] += 1
        sums[k] += t.end - t.start
        unions[k] += max(0, t.end - max(t.start, right.get(k, start)))
        right[k] = max(t.end, right.get(k, start))
        if k.startswith('w8_'):
            shapes[k, t.shape] += 1
        # Only a shape-identified row-parallel projection followed directly
        # (or via output conversion) by residual addition. No decode constants.
        if candidate and t.op in ('dense_add_rmsnorm_quant_fp16_kernel', 'Add'):
            ar_count[candidate] += 1
            ar_gaps[candidate] += max(0, t.start - last)
        if t.op != 'TransData':
            candidate = k if k in ('w8_out', 'w8_down') else None
        last = max(last, t.end)
    gaps = wall['disjoint_ms'].get('uncovered', 0)
    wall.update(
        wy=sum(t.op == WY and start <= t.start < end for t in tasks),
        ho=sum(t.op == HO and start <= t.start < end for t in tasks),
        kernel_sum_ms=trace.ms(sum(sums.values())), kernel_union_ms=round(wall['span_ms'] - gaps, 6),
        by_kind={k: dict(count=counts[k], sum_ms=trace.ms(total), union_ms=trace.ms(unions[k]))
                 for k, total in sums.most_common()},
        projections=[dict(kind=k, shape=shape, rows=projection(shape)[1], count=count)
                     for (k, shape), count in shapes.most_common()],
        inferred_ar={k: dict(sites=n, uncovered_ms=trace.ms(ar_gaps[k])) for k, n in ar_count.items()})
    return wall


def report(tasks, top=12, extra=None):
    tasks = list(classify(tasks))
    start, end = tasks[0].start, max(t.end for t in tasks)
    capture = account(tasks, start, end, top, extra)
    marks = [t.start for t in tasks if t.op == WY][::48]
    warnings = []
    if not marks or capture['wy'] % 48:
        warnings.append('missing or partial 48-WY groups; check capture boundaries')
    if capture['ho'] != capture['wy']:
        warnings.append('WY and HO counts differ')
    if 'w8_unknown' in capture['by_kind']:
        warnings.append('unidentified quantized shapes excluded from inferred AR sites')
    if any('recurrent_decode' in t.op for t in tasks):
        warnings.append('capture includes recurrent decode')
    windows = []
    if marks:
        edges = ([start] if start < marks[0] else []) + marks + [end]
        for a, b in zip(edges, edges[1:]):
            if a >= b:
                raise ValueError('WY boundaries must be distinct')
            label = 'leading' if a < marks[0] else 'open_tail' if b == end else 'wy48'
            row = account(tasks, a, b, top, extra)
            windows.append(dict(window=label, offset_ms=trace.ms(a - start), **row))
    return dict(warnings=warnings, capture=capture, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', type=Path, nargs='+')
    parser.add_argument('--task-time', type=Path, help='matching task_time CSV for one export')
    parser.add_argument('--top', type=int, default=12)
    args = parser.parse_args()
    if args.top < 0 or (args.task_time and len(args.csv) != 1):
        parser.error('need --top >= 0 and only one input CSV with --task-time')
    try:
        for path in args.csv:
            devices = trace.load(path)
            extra = trace.supplemental(args.task_time, devices) if args.task_time else {}
            for dev, tasks in devices.items():
                data = report(tasks, args.top, extra.get(dev, []) if args.task_time else None)
                print(json.dumps(dict(path=str(path), device=dev, **data)))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
