#!/usr/bin/env python3
"""Validate and compare two offline Sprint v6 decode runs (short/extra/long/after.jsonl).

Example: python3 compare_v6_decode.py logs/ref-ABCD logs --cand-prefix combo-
Pair by recorded inputs. The original logs cannot prove document identity or
which libraries ran. Timing is from first to last text chunk, not device time.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

SHORT = ('coding', 'reasoning', 'math')
LONG = ('100k-1', '100k-2')
INPUTS = ('temperature', 'prompt', 'cached', 'output')
REPLAY = ('sha256', 'steps', 'accepted_per_pos')


def validate_row(row: dict) -> None:
    """Check one unprofiled bench_v4_decode.run result under the v6 protocol."""
    if not isinstance(row, dict) or not isinstance(row.get('case'), str) or not row['case']:
        raise ValueError('expected an object with a case name')
    if row.get('profile') is not False or row.get('temperature') != 0.6:
        raise ValueError('need profile=false, temperature=0.6')
    for field in ('seed', 'prompt', 'cached', 'output', 'steps', 'accepted'):
        if type(row.get(field)) is not int:
            raise ValueError(f'expected integer {field}')
    if not 0 <= row['cached'] < row['prompt'] or row['output'] != 192:
        raise ValueError('invalid prompt/cached or output != 192')
    # bench_v4_decode writes ttft to four places and decode_s to seven.
    for field, resolution in (('ttft', 1e-4), ('decode_s', 1e-7)):
        n = row.get(field)
        if type(n) not in (int, float) or not resolution <= n < math.inf:
            raise ValueError(f'invalid {field}')
    digest = row.get('sha256')
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('invalid sha256')
    steps, pos = row['steps'], row.get('accepted_per_pos')
    if (not isinstance(pos, list) or len(pos) != 7 or any(type(n) is not int for n in pos)
            or not all(a >= b for a, b in zip([steps] + pos, pos + [0]))
            or sum(pos) != row['accepted']):
        raise ValueError('invalid accepted_per_pos or accepted total')
    # First token comes from prefill. Only the last 1+7 step may be clipped.
    tokens = row['output'] - 1
    if not 0 < steps <= tokens <= steps + row['accepted'] <= tokens + 7:
        raise ValueError('inconsistent steps and accepted for 192 tokens')


def _unique_fields(items: list) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError('duplicate JSON field')
    return obj


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding='utf-8') as source:
        for line_no, line in enumerate(source, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields)
                validate_row(row)
            except ValueError as exc:
                raise ValueError(f'{path}:{line_no}: {exc}') from exc
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Use effective output, not rounded per-row rates or pre-clipping tok_step."""
    count = len(rows)
    if not count:
        raise ValueError('empty group')
    seconds = math.fsum(r['decode_s'] for r in rows)
    ttft = math.fsum(r['ttft'] for r in rows)
    steps = sum(r['steps'] for r in rows)
    tokens = sum(r['output'] - 1 for r in rows)
    return dict(count=count, tps=tokens / seconds, steps=steps, ms_step=seconds * 1000 / steps,
                tok_step=tokens / steps, below_40=sum(r['output'] - 1 < 40 * r['decode_s'] for r in rows),
                mean_ttft_s=ttft / count, mean_completion_s=(ttft + seconds) / count)


def check_pair(label: str, left: dict, right: dict, fields: tuple) -> None:
    for field in fields:
        if left[field] != right[field]:
            raise ValueError(f'{label}: {field} mismatch: {left[field]} vs {right[field]}')


def load_run(directory: Path, prefix: str = '') -> dict:
    lengths = {}

    def load(name, cases, seeds):
        path = directory / f'{prefix}{name}.jsonl'
        missing = {(case, seed) for case in cases for seed in seeds}
        rows = {}
        for i, row in enumerate(read_rows(path), 1):
            case = row['case']
            key = (case, row['seed'])
            if key not in missing:
                raise ValueError(f'{path}:{i}: duplicate or unexpected {key}')
            missing.remove(key)
            prompt = row['prompt']
            if lengths.setdefault(case, prompt) != prompt:
                raise ValueError(f'{path}:{i}: inconsistent prompt length for {case}')
            if name == 'long':
                if not 99840 < prompt < 99840 + 512 or row['cached'] != (0 if i == 1 else 99840):
                    raise ValueError(f'{path}:{i}: expected 100K, first cold then cached=99840')
                if i == 1 and key != ('100k-1', 6251):
                    raise ValueError(f'{path}: wrong first cold request: {key}')
            elif prompt >= 512:
                raise ValueError(f'{path}:{i}: expected a short prompt')
            rows[key] = row
        if missing:
            raise ValueError(f'{path}: missing {sorted(missing)}')
        return rows

    short = load('short', SHORT, range(6251, 6253))
    extra = load('extra', SHORT, range(6253, 6261))
    long = load('long', LONG, range(6251, 6255))
    after = load('after', SHORT, range(6251, 6253))
    for key, row in short.items():
        check_pair(f'{directory}/{prefix}after.jsonl {key}', row, after[key], INPUTS + REPLAY)
    return {**short, **extra, **long}


def compare(ref: dict, cand: dict) -> str:
    """Both runs have the exact required case/seed sets. Never join by line number."""
    for key in ref:
        check_pair(str(key), ref[key], cand[key], INPUTS)
    short = [key for key in ref if key[0] in SHORT]
    long = [key for key in ref if key[0] in LONG]
    groups = [(case, [k for k in short if k[0] == case]) for case in SHORT]
    groups += [('short-6', [k for k in short if k[1] < 6253]), ('short', short), ('100K', long),
               ('100K-cold', [k for k in long if not ref[k]['cached']]),
               ('100K-hot', [k for k in long if ref[k]['cached']])]
    lines = ['Both runs: short/after 6/6 identical (sha256, steps, accepted_per_pos); 100K 1 cold + 7 hot (99840).',
             'group      run   n    tok/s   steps  ms/step tok/step  <40  avgTTFT(s) avgFinish(s)  deltaTPS   faster']
    for group, keys in groups:
        a, b = (summarize([run[k] for k in keys]) for run in (ref, cand))
        wins = sum(cand[k]['decode_s'] < ref[k]['decode_s'] for k in keys)
        for label, s in [('ref', a), ('cand', b)]:
            line = (f"{group:<10} {label:4} {s['count']:2} {s['tps']:8.3f} {s['steps']:7} {s['ms_step']:8.3f} "
                    f"{s['tok_step']:8.3f} {s['below_40']:4} {s['mean_ttft_s']:11.3f} {s['mean_completion_s']:12.3f}")
            if label == 'cand':
                line += f" {b['tps'] / a['tps'] - 1:+9.2%}   {wins}/{len(keys)}"
            lines.append(line)
        if group in ('short', '100K', '100K-hot'):
            # Paired output lengths match, so the token sums cancel in the TPS ratio.
            deltas = []
            for omitted in keys:
                left, right = (math.fsum(run[k]['decode_s'] for k in keys if k != omitted)
                               for run in (ref, cand))
                deltas.append((left / right - 1, omitted))
            low, (case, seed) = min(deltas)
            high, _ = max(deltas)
            lines.append(f'  Leave-one-pair-out deltaTPS: {low:+.2%} to {high:+.2%}; '
                         f'min when omitting {case} seed={seed} (not a confidence interval)')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ref', type=Path)
    parser.add_argument('cand', type=Path)
    parser.add_argument('--ref-prefix', default='')
    parser.add_argument('--cand-prefix', default='')
    args = parser.parse_args()
    try:
        print(compare(load_run(args.ref, args.ref_prefix), load_run(args.cand, args.cand_prefix)))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
