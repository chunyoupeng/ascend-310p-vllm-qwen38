#!/usr/bin/env python3
"""Measure SSE time to first content, inter-token decode, and group throughput."""
import argparse
import concurrent.futures
import json
import threading
import time
import urllib.request


def run(url, barrier, index, tokens, repeat):
    prompt = f'Experiment {index}: ' + 'A small robot crossed a quiet field. ' * repeat
    prompt += 'Write a detailed 1000-word science fiction story on the next events.'
    body = dict(model='openbmb/MiniCPM-o-5_5', messages=[dict(role='user', content=prompt)],
                max_tokens=tokens, stream=True, stream_options={'include_usage': True},
                temperature=.6, top_p=.95, top_k=20, seed=42 + index)
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    barrier.wait()
    start = time.monotonic()
    first = last = usage = None
    text = ''
    with urllib.request.urlopen(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b'data: ') or b'[DONE]' in line:
                continue
            obj = json.loads(line[6:])
            if obj.get('usage'):
                usage = obj['usage']
            for choice in obj.get('choices', []):
                content = choice.get('delta', {}).get('content')
                if content:
                    last = time.monotonic()
                    first = first or last
                    text += content
    if not first or not usage or last <= first or '\ufffd' in text:
        raise RuntimeError(f'Bad SSE: {usage} {text[:120]!r}')
    n = usage['completion_tokens']
    return dict(start=start, first=first, last=last, prompt=usage['prompt_tokens'], output=n,
                ttft_s=round(first-start, 4), decode_tps=round((n-1)/(last-first), 3), sample=text[:60])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:18004')
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--repeat', type=int, default=32)
    p.add_argument('--batches', type=int, nargs='+', default=[1, 4])
    args = p.parse_args()
    for batch in args.batches:
        barrier = threading.Barrier(batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
            rows = list(pool.map(lambda i: run(args.url, barrier, i, args.tokens, args.repeat), range(batch)))
        end = max(r['last'] for r in rows)
        total = sum(r['output'] for r in rows)
        print(json.dumps(dict(batch=batch, rows=rows,
                              aggregate_decode_tps=round((total-batch)/(end-min(r['first'] for r in rows)), 3),
                              end_to_end_tps=round(total/(end-min(r['start'] for r in rows)), 3))), flush=True)


if __name__ == '__main__':
    main()
