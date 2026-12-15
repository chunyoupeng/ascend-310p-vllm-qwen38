#!/usr/bin/env python3
"""Disjoint v9 P / v10 Y 20K op_summary gap ledger, one complete capture.

Classify the wait at a *consumer*, not its predecessor: e.g. the gap after
MLP0 down before MLP1 norm is at the second OUT reduction, not MLP0's own
reduction. Includes host launch skew, event/stream waits and invisible DMA.
Never interpret these buckets as measured AR durations, TTFT, or savings.
Reject changed layer orders (including v10 X lookahead) rather than guess.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from . import v10_prefill_cycles as cycles
else:
    import v10_prefill_cycles as cycles

NORM = 'dense_add_rmsnorm_quant_fp16_kernel'
MS = cycles.pre.trace.ms


def ledger(raw):
    tasks = list(cycles.classify(raw))
    cycles.markers(tasks)
    wys = [j for j, t in enumerate(tasks) if t.op == cycles.pre.WY]
    right = tasks[0].start
    gaps, busy = [], []
    for t in tasks:
        gaps.append(max(0, t.start - right))
        busy.append(max(0, t.end - max(right, t.start)))
        right = max(right, t.end)
    # Match v10 WY-to-WY windows exactly: pre-WY stalls belong to the
    # previous window. Elsewhere allocate stalls to the consuming task.
    boundary_gaps = {}
    for j in [wys[96*b+k] for b in range(5) for k in (0, 90)] + [wys[480]]:
        boundary_gaps[j], gaps[j] = gaps[j], 0
    labels = {}
    totals, counts, kernels = Counter(), Counter(), Counter()

    def tag(j, label):
        if j in labels:
            raise ValueError(f'ambiguous site {j}')
        labels[j] = label

    def startup(start, stop):
        # Sharded embedding projection / all-reduce is followed by TensorMove.
        for j in range(start, stop):
            if tasks[j].op == 'TensorMove' and tasks[j-1].op == 'MaskedFill':
                tag(j, 'embedding')

    def collect(section, start, stop, other='other'):
        if stop in boundary_gaps:
            k = section, 'before_next_window'
            counts[k] += 1
            totals[k] += boundary_gaps[stop]
        for j in range(start, stop):
            k = section, labels.get(j, other)
            counts[k] += 1
            totals[k] += gaps[j]
            kernels[section] += busy[j]

    def layers(start, stop, parts):
        gates = [j for j in range(start, stop) if tasks[j].kind == 'w8_gate_up']
        downs = [j for j in range(start, stop) if tasks[j].kind == 'w8_down']
        if len(gates) != 64 * parts or len(downs) != len(gates):
            raise ValueError('expected 64 MLPs, P2 then P1')
        norms = [j for j in range(start, stop) if tasks[j].op == NORM]
        if not norms or norms[-1] <= downs[-1]:
            raise ValueError('missing final norm')
        end = next(j for j in norms if j > downs[-1])
        for i in range(64):
            idx = parts * i
            kind = 'full' if i % 4 == 3 else 'gdn'
            for h in range(parts):
                gate, down = gates[idx+h], downs[idx+h]
                prev = downs[idx+h-1] if idx+h else start-1
                before = [j for j in norms if prev < j < gate]
                if not before or gate >= down:
                    raise ValueError('unexpected MLP order')
                tag(before[-1], f'{kind}.out{h}')
                if h or not idx:
                    continue
                parent = 'full' if i % 4 == 0 else 'gdn'
                incoming = before[:-1]
                n = 1 if kind == 'full' else parts
                if len(incoming) != n:
                    raise ValueError(f'layer {i}: expected {n} input norms, got {len(incoming)}')
                for p, j in enumerate(incoming):
                    suffix = '_both' if parts == 2 and n == 1 else str(p)
                    tag(j, parent + '.down' + suffix)
        # Last P2 uses v8.run which waits before concatenating the residual.
        if parts == 2:
            if tasks[end-1].kind != 'concat':
                raise ValueError('missing final P2 residual concat')
            tag(end-1, 'full.down_both')
        else:
            tag(end, 'full.down0')
        return end+1

    tag(1, 'initial')
    startup(1, wys[0])
    collect('leading', 0, wys[0])
    for b in range(5):
        start, edge, stop = (wys[96*b+k] for k in (0, 90, 96))
        end = layers(start, stop, 2)
        collect('interior75', start, edge)
        collect('transition5', edge, end)
        boundary, = (j+1 for j in range(end, stop) if tasks[j].op == 'Index'
                     and tasks[j].shape == '16,7;1;2;1')
        tag(boundary, 'between_steps')
        startup(boundary, stop)
        collect('transition5', end, boundary, 'finish_step')
        collect('transition5', boundary, stop, 'prepare_step')
    start = wys[480]
    end = layers(start, next(j for j in range(start, len(tasks)) if tasks[j].kind == 'w8_lm_head'), 1)
    for j in range(start, end):
        if j not in labels:
            tag(j, 'before_' + tasks[j].op)
    collect('tail32', start, end)
    decodes = [j for j in range(end, len(tasks)) if tasks[j].op == 'ZerosLike' and tasks[j].shape == '7']
    lm = [cycles.pre.projection(t.shape)[1] for t in tasks[end:] if t.kind == 'w8_lm_head']
    if lm != [1, 7] + [8, 7] * len(decodes):
        raise ValueError(f'unexpected target/draft rows: {lm}')
    for i, (a, z) in enumerate(zip([end]+decodes, decodes+[len(tasks)])):
        collect(f'decode{i}' if i else 'sample_draft', a, z)
    if sum(totals.values()) + sum(kernels.values()) != right - tasks[0].start:
        raise ValueError('non-disjoint accounting')
    result = {}
    for section, kernel in kernels.items():
        sites = {label: dict(n=counts[s, label], gap_ms=MS(ns))
                 for (s, label), ns in totals.most_common() if s == section}
        gap = sum(ns for (s, _), ns in totals.items() if s == section)
        result[section] = dict(span_ms=MS(kernel+gap), kernel_union_ms=MS(kernel),
                               uncovered_ms=MS(gap), sites=sites)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    for dev, raw in cycles.pre.trace.load(args.csv).items():
        if not cycles.report(raw, top=0)['layout_verified']:
            parser.error('need verified B1 20K layout')
        print(json.dumps(dict(device=dev, sections=ledger(raw))))
