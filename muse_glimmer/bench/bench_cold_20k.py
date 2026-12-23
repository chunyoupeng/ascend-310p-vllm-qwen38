# SPDX-License-Identifier: Apache-2.0
"""Cold B1 text gate on an isolated Muse replica; keep ViT and DFlash2 loaded.

Run on the NPU host: python3 -m muse_glimmer.bench.bench_cold_20k
One warmup, then three cache-salted requests with the same calibrated document.
Only visible, correct answer latency counts towards the target.
"""

import argparse
import hashlib
import json
import secrets
import statistics
import time

from muse_glimmer.bench import bench_muse_vs_qwen38 as bench
from qwen38_v2.tests import bench_v7_prefill as cold

PORT = 18004
URL = f'http://127.0.0.1:{PORT}'
MODEL = 'Muse-Glimmer-1.5-30B'
TOKENS = 20_000
OUTPUT = 256


def measure(prompt, seed, *, port=PORT, require_wave=False):
    payload = dict(prompt, **cold.SAMPLING, seed=seed, max_tokens=OUTPUT,
                   cache_salt=secrets.token_hex(24), stream=True, stream_options={'include_usage': True})
    url = f'http://127.0.0.1:{port}'
    spec = bench.get_spec_metrics(url)
    before = cold.snapshot(port)
    with cold.request(port, '/v1/chat/completions', payload) as (response, start, _):
        session = response.getheader('X-Muse-Wave') if require_wave else None
        result = bench.parse_sse_chat_stream(response, t0=start)
    if require_wave and not session:
        raise ValueError('expected a three-host wave, got a fallback')
    after = cold.snapshot(port)
    end = bench.get_spec_metrics(url)
    delta = {key: after[key] - before[key] for key in cold.METRICS}
    for key, count in {**cold.COUNTS, cold.COMPUTED: TOKENS}.items():
        if delta[key] != count:
            raise ValueError(f'{key} delta {delta[key]}, expected {count}')
    if (result['prompt_tokens'] != TOKENS or result['cached_tokens'] != 0
            or bench._counter_delta(spec, end, 'prefix_cache_hits_total') != 0
            or not result['ttft_first_content_s'] or result['content'].strip() != 'OK'
            or result['finish_reason'] != 'stop' or bench.find_framing_leaks(result['content'], result['reasoning'])):
        raise ValueError('Invalid length, cache hit, missing or incorrect visible answer')
    prefill = delta[cold.PREFILL + '_sum']
    if prefill <= 0 or delta[cold.QUEUE + '_sum'] < 0:
        raise ValueError('Invalid server timing counters')
    draft = bench._spec_batch_stats(spec, end, result['completion_tokens'], 1, 8)
    if not draft['spec_valid'] or draft['draft_tokens'] != 7 * draft['drafts']:
        raise ValueError('Missing or inconsistent DFlash2 1+7 counters')
    return dict(session=session, prompt=TOKENS, tokens_computed=delta[cold.COMPUTED], cached=0, preemptions=0,
                prompt_sha256=hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest(),
                ttft_body_s=result['ttft_first_content_s'], ttft_delta_s=result['ttft_first_token_s'],
                prefill_s=prefill, prefill_tps=TOKENS / prefill, queue_s=delta[cold.QUEUE + '_sum'],
                server_ttft_s=delta[cold.TTFT + '_sum'], completion=result['completion_tokens'], **draft)


def cool(timeout):
    deadline = time.monotonic() + timeout
    while True:
        temps = bench.check_npu_temperatures()
        if len(temps) != 4:
            raise RuntimeError('Need four healthy NPU temperature readings')
        if max(temps) < 60:
            return temps
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Not a cooled sample: {temps}')
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cool-seconds', type=int, default=300)
    parser.add_argument('--diagnostic', action='store_true',
                        help='No cooldown; keep all correctness/cold-KV gates but never certify the SLA.')
    args = parser.parse_args()
    with cold.request(PORT, '/v1/models') as (response, _, _):
        models = json.load(response)['data']
    if not any(m['id'] == MODEL and m['max_model_len'] >= 150000 for m in models):
        raise RuntimeError('Expected a Muse replica with at least 150000 tokens')
    prompt = cold.calibrate(PORT, TOKENS, OUTPUT, model=MODEL,
                            chat_template_kwargs={'reasoning_effort': 'low'})
    times = []
    for i in range(4):
        temps = cool(args.cool_seconds) if i and not args.diagnostic else bench.check_npu_temperatures()
        row = measure(prompt, seed=6251)
        print(json.dumps(dict(row, sample=i, warmup=i == 0, temperatures=temps)), flush=True)
        if i:
            times.append(row['ttft_body_s'])
    median = statistics.median(times)
    print(json.dumps(dict(median_body_s=median, target_s=6, diagnostic=args.diagnostic,
                          passed=None if args.diagnostic else median <= 6)))
    return int(not args.diagnostic and median > 6)


if __name__ == '__main__':
    raise SystemExit(main())
