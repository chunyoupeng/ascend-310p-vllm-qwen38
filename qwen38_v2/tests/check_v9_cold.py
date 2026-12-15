#!/usr/bin/env python3
"""Validate an isolated v9 20K run, optionally including the online QA logs."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import bench_v7_prefill as bench, compare_v6_decode as decode
else:
    import bench_v7_prefill as bench
    import compare_v6_decode as decode


PROMPT = '493484e645ce6a9fc48b132e33625ad2427eeb9b84e7e39613176f5a6d7166b2'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return [json.loads(line, object_pairs_hook=decode._unique_fields) for line in Path(path).read_text().splitlines()]


def cold(rows):
    require(len(rows) == 4, 'expected one warmup and three cold trials')
    for i, row in enumerate(rows):
        n = 512 if not i else 20000
        require(row['round'] == i and row['warmup'] is (not i) and row['prompt'] == n,
                f'round {i}: invalid order or length')
        require(not i or row['prompt_sha256'] == PROMPT, 'unexpected 20K document')
        require(row['model'] == bench.MODEL and not row['enable_thinking'] and row['seed'] == 6251
                and all(row[k] == v for k, v in bench.SAMPLING.items()), 'sampling mismatch')
        require(row['max_tokens'] == 8 and 0 < row['output'] <= 8 and row['answer_ok'] is True
                and row['cached'] in (None, 0), 'unexpected usage or answer')
        delta = row['metrics_delta']
        expected = {**bench.COUNTS, bench.COMPUTED: n, **dict.fromkeys(bench.IDLE, 0)}
        require(all(delta[k] == v for k, v in expected.items()), 'non-isolated or cached sample')
        for field, metric in [('queue_s', bench.QUEUE), ('prefill_s', bench.PREFILL),
                              ('server_ttft_s', bench.TTFT)]:
            require(math.isfinite(row[field]) and row[field] == delta[metric + '_sum'], field)
        require(0 <= row['queue_s'] < .01 and 0 < row['prefill_s'] <= row['server_ttft_s'],
                'queue >=10ms or invalid engine timing')
        require(0 < row['http_first_byte_s'] <= row['first_sse_s'] <= row['first_content_s']
                and row['server_ttft_s'] <= row['first_content_s'] < math.inf, 'invalid client timing')
    return {k: median(r[k] for r in rows[1:]) for k in ('first_content_s', 'prefill_s', 'queue_s')}


def quality(prefix, baseline):
    def load(case):
        return read(f'{prefix}-{case}.jsonl')

    def by_input(path):
        rows = decode.read_rows(Path(path))
        index = {(r['case'], r['seed']): r for r in rows}
        require(len(rows) == 6 and set(index) == {(c, s) for c in decode.SHORT for s in (6251, 6252)}
                and all(r['prompt'] < 512 and r['cached'] == 0 for r in rows), 'invalid short coverage')
        return index

    short, ref = by_input(f'{prefix}-short.jsonl'), by_input(baseline)
    for key, row in short.items():
        decode.check_pair(str(key), row, ref[key], decode.INPUTS + decode.REPLAY)
    salt = load('salt')
    require([r['cached'] for r in salt] == [0, 6656, 0, 6656, 0, 6656, 0]
            and all(r['ok'] for r in salt[:4]), 'salt or edited prefix')
    long = [r for r in load('long') if 'ok' in r]
    mixed, support = load('mixed'), load('b16')
    require(all(r['ok'] for r in long + mixed + support), 'online QA failure')
    require([(r['case'], r['target'], r['cached'] > 0) for r in long] == [
        (kind, n, kind == 'long-warm') for n in (20000, 30000) for kind in ('long', 'long-warm')],
        'long recall/followup coverage')
    require([(r['case'], r.get('target'), r['n']) for r in mixed] == [
        ('mixed-long', 6000, 1), ('mixed-support', None, 4),
        ('mixed-long', 20000, 1), ('mixed-support', None, 4)], 'mixed coverage')
    require([r['stagger_ms'] for r in support] == [0, 35, 120]
            and all(r['n'] == r['batch'] == 16 and r['cached'] > 0 for r in support), 'B16 coverage')
    return decode.summarize(list(short.values()))['tps']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', help='path without .jsonl')
    parser.add_argument('--baseline', help='also require QA and compare against this v5 short JSONL')
    args = parser.parse_args()
    result = cold(read(args.prefix + '.jsonl'))
    if args.baseline:
        result['verified_decode_tps'] = quality(args.prefix, args.baseline)
    print(json.dumps(result, allow_nan=False))
    if result['first_content_s'] > 13:
        raise SystemExit('above 13.000 seconds')


if __name__ == '__main__':
    main()
