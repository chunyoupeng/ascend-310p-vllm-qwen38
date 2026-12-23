# SPDX-License-Identifier: Apache-2.0
"""Diagnostic, isolated three-host prefill. No SLA verdict based on client data alone.

Forward each private endpoint to loopback, then pass ports in causal A,B,C
order. A/B receive token IDs ending exactly at their partition boundary. C
uses the unchanged chat template. Only C generates the user-visible reply.
Always reconcile all 12 worker logs for this session before accepting a run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import secrets
from time import perf_counter

from muse_glimmer.bench import bench_muse_vs_qwen38 as bench
from muse_glimmer.bench.bench_cold_20k import MODEL, TOKENS, OUTPUT
from muse_glimmer.csrc.wave_runtime import token_digest
from qwen38_v2.tests import bench_v7_prefill as cold


def prefix(port, ids, opts):
    body = dict(model=MODEL, prompt=ids, add_special_tokens=False, max_tokens=1,
                seed=6251, vllm_xargs=opts, **cold.SAMPLING)
    with cold.request(port, '/v1/completions', body) as (resp, _, _):
        usage = json.load(resp)['usage']
    if usage['prompt_tokens'] != len(ids):
        raise ValueError('helper changed its input length')
    return usage['prompt_tokens']


def measure(ports, rows, prompt, ids, audit, expected='OK'):
    a, b, c = ports
    x, y = rows[0], sum(rows[:2])
    if len(ids) != TOKENS or sum(rows) != TOKENS or len(set(ports)) != 3:
        raise ValueError('wrong wave inputs')
    opts = dict(muse_wave=secrets.token_hex(16), wave_a=token_digest(ids[:x]),
                wave_ab=token_digest(ids[:y]), wave_tail=rows[2], wave_audit=int(audit))
    payload = dict(prompt, **cold.SAMPLING, seed=6251, max_tokens=OUTPUT, vllm_xargs=opts,
                   stream=True, stream_options={'include_usage': True})
    url = f'http://127.0.0.1:{c}'
    with ThreadPoolExecutor(3) as executor:
        before = list(executor.map(cold.snapshot, ports))
        spec = bench.get_spec_metrics(url)
        # Include submission of both helpers, client encoding and all network
        # waits. Do not restart the stopwatch after an upstream prefill.
        start = perf_counter()
        helpers = [executor.submit(prefix, p, ids[:end], opts) for p, end in ((a, x), (b, y))]
        with cold.request(c, '/v1/chat/completions', payload) as (resp, _, _):
            result = bench.parse_sse_chat_stream(resp, t0=start)
        for task in helpers:
            task.result()
        after = list(executor.map(cold.snapshot, ports))
        end = bench.get_spec_metrics(url)
    counts = []
    for i, (old, new, n) in enumerate(zip(before, after, (x, y, len(ids)))):
        delta = {k: new[k] - old[k] for k in cold.METRICS}
        for key, count in {**cold.COUNTS, cold.COMPUTED: n}.items():
            if delta[key] != count:
                raise ValueError(f'{i=} {key}: {delta[key]} != {count}')
        counts.append(dict(scheduled_prefix=n, prefill_s=delta[cold.PREFILL + '_sum'],
                           queue_s=delta[cold.QUEUE + '_sum']))
    draft = bench._spec_batch_stats(spec, end, result['completion_tokens'], 1, 8)
    if (result['prompt_tokens'] != TOKENS or result['cached_tokens'] != 0
            or bench._counter_delta(spec, end, 'prefix_cache_hits_total') != 0
            or not result['ttft_first_content_s'] or result['content'].strip() != expected
            or result['finish_reason'] != 'stop' or bench.find_framing_leaks(result['content'], result['reasoning'])
            or not draft['spec_valid'] or draft['draft_tokens'] != 7 * draft['drafts']):
        raise ValueError(f'unexpected output or counters: {result["content"][:120]!r}, {draft}')
    return dict(session=opts['muse_wave'], prompt=TOKENS, partitions=rows, audit=audit,
                prompt_sha256=hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest(),
                scheduled=counts, cached=0, preemptions=0, completion=result['completion_tokens'],
                ttft_body_s=result['ttft_first_content_s'], ttft_delta_s=result['ttft_first_token_s'],
                prefill_s=counts[-1]['prefill_s'], diagnostic=True, passed=None, **draft)


def verify_ranks(row, logs):
    expected = {(role, rank) for role in 'ABC' for rank in range(4)}
    matching = [r for r in logs if r['session'] == row['session']]
    ranks = {(r['role'], r['rank']): r for r in matching}
    if len(matching) != 12 or ranks.keys() != expected:
        raise ValueError('incomplete or duplicate wave ranks')
    for (role, _), r in ranks.items():
        i = 'ABC'.index(role)
        if (r['layers'] != 52 or r['start'] != sum(row['partitions'][:i])
                or r['rows'] != row['partitions'][i]):
            raise ValueError('incorrect layer or row coverage')
    if sum(r['rows'] for (role, rank), r in ranks.items() if rank == 0) != TOKENS:
        raise ValueError('non-exhaustive partition')
    if row['audit']:
        for role in 'AB':
            d = [ranks[role, rank]['kv'] for rank in range(4)]
            if not d[0] or not d[2] or d[0] != d[1] or d[2] != d[3] or d[0] == d[2]:
                raise ValueError(f'KV replicas do not match for {role}')
    return matching


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ports', type=int, nargs=3, required=True)
    parser.add_argument('--prefix-rows', type=int, nargs=2, default=(6912, 6912))
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    rows = [*args.prefix_rows, TOKENS - sum(args.prefix_rows)]
    if (not 1 <= args.repeat <= 5 or not 3072 <= rows[2] <= 8192
            or any(n % 128 or not 2048 <= n <= 8192 for n in rows[:2])):
        parser.error('invalid partition or repeat count')
    for port in args.ports:
        with cold.request(port, '/v1/models') as (resp, _, _):
            if not any(m['id'] == MODEL and m['max_model_len'] >= 150000 for m in json.load(resp)['data']):
                raise RuntimeError('wrong endpoint or insufficient context')
    prompt = cold.calibrate(args.ports[2], TOKENS, OUTPUT, model=MODEL,
                            chat_template_kwargs={'reasoning_effort': 'low'})
    with cold.request(args.ports[2], '/tokenize', prompt) as (resp, _, _):
        ids = json.load(resp)['tokens']
    for _ in range(args.repeat):
        print(json.dumps(measure(args.ports, rows, prompt, ids, args.audit)), flush=True)


if __name__ == '__main__':
    main()
