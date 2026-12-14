#!/usr/bin/env python3
"""Measure *one rank at a time* on a drained vLLM/310P replica.

Pass --profiler-config '{"profiler":"torch","ignore_frontend":true,
"torch_profiler_dir":"/trace","torch_profiler_with_stack":false,
"delay_iterations":3,"max_iterations":12}' to the isolated server. Use a
writable, fresh bind mount. After warm-up run bench_v4_decode.py --case trace
--profile --tokens 128 on the loopback test port; always stop the profile.
This invokes torch_npu's Level1 export. Never profile customer traffic. Don't
use the profiled client wall as an uninstrumented speed or acceptance sample.

python3 scripts/v4_trace.py /trace/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv
Daemon worker? Run msprof --export=on --output=/absolute/copy/PROF_... on
an offline copy; then python3 scripts/v4_trace.py --decode op_summary*.csv.
Each file/device is independent. --decode checks the reference B1 Q8 pattern
and infers exposed gaps at 128 target + 10 draft TP reduction sites. These
are a subset of uncovered time, including dispatch, not callback durations.
Add --task-time task_time_*.csv from the same export to partition uncovered
into visible DMA, event waits and unattributed gaps. Do not align host and
device epoch timestamps: we measured ~0.24% clock drift on this platform.
Inspect kernel counts first. To exclude partial first/last steps, select a
known repeating marker with --anchor REGEX [--period MATCHES_PER_STEP].
Only use step figures for uninterrupted, homogeneous decode; cross-check the
count and individual intervals. The async worker need not emit Step Id.

Disjoint wall accounting, not a causal DAG: gaps are time with no recorded
kernel, not necessarily idle hardware or host compute. In particular SHM v7
uses a host callback and copies, not a named HCCL kernel. Never add Wait Time,
host launch time or inclusive op totals to these wall slices.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path


@dataclass(frozen=True)
class Task:
    start: int  # ns; float microseconds lose precision at Unix epoch scale
    end: int
    op: str
    kind: str
    shape: str = ''


def kind(label: str) -> str:
    name = re.sub('[^a-z0-9]', '', label.lower())
    if any(x in name for x in ('hccl', 'allreduce', 'allgather', 'reducescatter', 'shmhccl')):
        return 'communication'
    if any(x in name for x in ('gdn', 'gateddelta', 'causalconv1d')):
        return 'gdn'
    if name in ('splitq8', 'mergeq8') or any(
            x in name for x in ('pagedattention', 'flashattention', 'splitfuse', 'fullattn')):
        return 'attention'
    if any(x in name for x in ('matmul', 'gemm', 'batchmm')):
        return 'mm'
    if any(x in name for x in ('memcpy', 'memset', 'sdma')):
        return 'copy'
    return 'other'


def ns(value: str) -> int:
    return int((Decimal(value.strip()) * 1000).to_integral_value())


def load(path: Path) -> dict[str, list[Task]]:
    by_device = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        headers = rows.fieldnames or []
        if 'Task Start Time(us)' in headers:
            ts, dur, op, typ, core = 'Task Start Time(us)', 'Task Duration(us)', 'Op Name', 'OP Type', 'Task Type'
        else:
            ts, dur, op, typ, core = 'Start Time(us)', 'Duration(us)', 'Name', 'Type', 'Accelerator Core'
        if ts not in headers or dur not in headers or not ({op, typ} & set(headers)):
            raise ValueError(f'{path}: expected kernel_details or op_summary task rows, not aggregates')
        for row in rows:
            try:
                start = ns(row[ts])
                length = ns(row[dur])
                if length < 0:
                    raise ValueError('negative duration')
                if not length:
                    continue
            except (ValueError, InvalidOperation, AttributeError, OverflowError) as e:
                raise ValueError(f'{path}:{rows.line_num}: invalid task timestamp or duration') from e
            device = (row.get('Device_id') or row.get('Device ID') or '?').strip()
            name = (row.get(op) or '').strip()
            desc = (row.get(typ) or '').strip()
            # The API name can embed MatMul even for separate Slice and
            # TransData kernels. Trust OP Type when available.
            label = desc if desc not in ('', 'N/A') else name or row.get(core) or 'unknown'
            shape = (row.get('Input Shapes') or '').strip('" ')
            by_device[device].append(Task(start, start + length, label, kind(label), shape))
    if not by_device:
        raise ValueError(f'{path}: no positive-duration tasks')
    return by_device


def supplemental(path: Path, devices: dict[str, list[Task]]) -> dict[str, list[Task]]:
    """Use only DMA and waits absent from op_summary, never duplicate compute."""
    extra = defaultdict(list)
    missing = {dev: {t.start for t in tasks} for dev, tasks in devices.items()}
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        required = {'Device_id', 'kernel_type', 'kernel_name', 'task_start(us)', 'task_time(us)'}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f'{path}: expected msprof task_time per-task rows')
        for row in rows:
            dev = row['Device_id'].strip()
            if dev not in devices:
                continue
            try:
                start = ns(row['task_start(us)'])
                length = ns(row['task_time(us)'])
            except (ValueError, InvalidOperation, AttributeError, OverflowError) as e:
                raise ValueError(f'{path}:{rows.line_num}: invalid task_time entry') from e
            missing[dev].discard(start)
            typ = row['kernel_type']
            if typ == 'EVENT WAIT':
                group = 'event_wait'
            elif typ == 'MEMCPY_ASYNC' or row['kernel_name'] == 'MemcopyAsync':
                group = 'dma'
            else:
                continue
            if length > 0:
                extra[dev].append(Task(start, start + length, typ, group))
    if any(missing.values()):
        raise ValueError('task_time must contain all op_summary timestamps for the same device')
    return extra


def ms(t: float) -> float:
    return round(t / 1e6, 6)


def decode_sites(tasks: list[Task], marks: list[int]) -> dict:
    """Profile the reference graph only, never derive generic communication from wait time."""
    # Require the expected layers and both draft markers in *each* interval.
    # Count only the exposed part of the gap from the end of all prior tasks.
    exposed = Counter()
    pos = 0
    for left, right in zip(marks, marks[1:]):
        seen = Counter()
        prev = before = ''
        end = left
        while pos < len(tasks) and tasks[pos].start < right:
            t = tasks[pos]
            pos += 1
            if t.start >= left:
                site = None
                if (prev == 'TransData' and before == 'QuantBatchMatmulV3'
                        and t.op in ('dense_add_rmsnorm_quant_fp16_kernel', 'Add')):
                    site = 'target'
                elif (prev in ('TransData', 'MatMulV2')
                      and t.op == 'dflash2_grouped_conv_finish_add_norm_310p_kernel'):
                    site = 'draft'
                if site:
                    seen[site] += 1
                    exposed[site] += max(0, t.start - end)
                seen[t.op] += 1
            before, prev = prev, t.op
            end = max(end, t.end)
        for key, count in [('target', 128), ('draft', 10), ('QuantBatchMatmulV3', 268),
                           ('dflash2_sampling_topk_reject_310p_kernel', 1), ('dflash2_selector_walk_310p_kernel', 1)]:
            if seen[key] != count:
                raise ValueError(f'not a v3-safe decode interval: {key} {seen[key]} != {count}; use --anchor instead')
    return {k: ms(total / (len(marks) - 1)) for k, total in exposed.items()}


def summary(tasks: list[Task], top: int, anchor: re.Pattern | None = None, period: int = 1,
            decode: bool = False, extra: list[Task] | None = None) -> dict:
    tasks = sorted(tasks, key=lambda t: t.start)
    result = {}
    steps = 1
    start, end = tasks[0].start, max(t.end for t in tasks)
    if decode:
        anchor, period = re.compile('^gdn_recurrent_decode_fp16_kernel$'), 48
    if anchor:
        matches = [t.start for t in tasks if anchor.search(t.op)]
        marks = matches[::period]
        if len(marks) < 2 or any(a == b for a, b in zip(marks, marks[1:])):
            raise ValueError('need at least two distinct step markers; check anchor and period')
        start, end = marks[0], marks[-1]
        steps = len(marks) - 1
        result.update(anchor_matches=len(matches), step_ms=[ms(b - a) for a, b in zip(marks, marks[1:])])
        if decode:
            result['uncovered_at_inferred_ar_sites_ms'] = decode_sites(tasks, marks)

    # Sweep half-open intervals. Same-kind overlap contributes once, different
    # kinds go to a separate slice: don't arbitrarily give one stream priority.
    events = []
    durations, counts = Counter(), Counter()
    mm_time, mm_count = Counter(), Counter()
    gaps, gap_count = Counter(), Counter()
    last_end, prev_op = start, ''
    for t in tasks:
        a, b = max(t.start, start), min(t.end, end)
        if b <= a:
            continue
        if a > last_end:
            pair = (prev_op, t.op)
            gaps[pair] += a - last_end
            gap_count[pair] += 1
        if b > last_end:
            last_end, prev_op = b, t.op
        events.extend(((a, 1, t.kind), (b, -1, t.kind)))
        durations[t.kind, t.op] += b - a
        counts[t.kind, t.op] += 1
        if t.kind == 'mm' and t.shape:
            mm_time[t.op, t.shape] += b - a
            mm_count[t.op, t.shape] += 1

    if last_end < end:
        pair = (prev_op, '<next marker>')
        gaps[pair] += end - last_end
        gap_count[pair] += 1
    for t in extra or ():
        a, b = max(t.start, start), min(t.end, end)
        if b > a:
            events.extend(((a, 1, t.kind), (b, -1, t.kind)))
    events.append((end, 0, 'end'))
    active, wall = Counter(), Counter()
    aux, gap_parts = Counter(), Counter()
    prev = start
    for at, count, group in sorted(events):
        if at != prev:
            key = 'overlap' if len(active) > 1 else next(iter(active), 'uncovered')
            wall[key] += at - prev
            if not active:
                # A stream waiting while another copies isn't device idle.
                uncovered = 'dma' if aux['dma'] else 'wait_only' if aux['event_wait'] else 'unattributed'
                gap_parts[uncovered] += at - prev
            prev = at
        counter = aux if group in ('dma', 'event_wait') else active
        counter[group] += count
        if not counter[group]:
            del counter[group]
    if extra is not None:
        result['uncovered_breakdown_ms'] = {k: ms(v / steps) for k, v in gap_parts.items()}
    assert sum(wall.values()) == end - start
    result.update(
        units='mean per marker interval' if anchor else 'capture',
        span_ms=ms((end-start) / steps),
        disjoint_ms={k: ms(ns / steps) for k, ns in wall.most_common()},
        inclusive_mm_shapes=[dict(op=k[0], shape=k[1], count=mm_count[k] / steps, ms=ms(total / steps))
                             for k, total in mm_time.most_common(top)],
        inclusive_ops=[dict(kind=k[0], op=k[1], count=counts[k] / steps, ms=ms(total / steps))
                       for k, total in durations.most_common(top)],
        uncovered_between=[dict(before=k[0], after=k[1], count=gap_count[k] / steps, ms=ms(total / steps))
                           for k, total in gaps.most_common(top)],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', nargs='+', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--decode', action='store_true', help='validate and summarize v3-safe decode steps')
    group.add_argument('--anchor', help='case-insensitive regex on reported op labels')
    parser.add_argument('--task-time', type=Path, help='matching msprof task_time*.csv, one export only')
    parser.add_argument('--period', type=int, default=1)
    parser.add_argument('--top', type=int, default=12, help='inclusive ops and uncovered transitions to show')
    args = parser.parse_args()
    if args.top < 0 or args.period < 1 or (args.period != 1 and not args.anchor):
        parser.error('need --top >= 0, --period >= 1 and --anchor for custom periods')
    try:
        anchor = re.compile(args.anchor, re.I) if args.anchor else None
        if args.task_time and len(args.csv) != 1:
            parser.error('pass exactly one op_summary CSV when using --task-time')
        for path in args.csv:
            devices = load(path)
            extra = supplemental(args.task_time, devices) if args.task_time else {}
            for device, tasks in devices.items():
                aux = extra.get(device, []) if args.task_time else None
                report = summary(tasks, args.top, anchor, args.period, args.decode, aux)
                print(json.dumps(dict(path=str(path), device=device, **report)))
    except (ValueError, OSError, csv.Error, re.error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
