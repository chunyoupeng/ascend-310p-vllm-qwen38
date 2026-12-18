#!/usr/bin/env python3
"""Run on the host of one drained TP4 test container with prefix history on."""
from __future__ import annotations

import argparse
import json
import secrets
import subprocess

if __package__:
    from . import bench_v4_decode as decode
else:
    import bench_v4_decode as decode


def restores(container: str) -> int:
    logs = subprocess.check_output(['docker', 'logs', container], stderr=subprocess.STDOUT)
    return logs.count(b'[DraftPrefix] restored H=')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('container')
    parser.add_argument('--port', type=int, default=18004)
    args = parser.parse_args()
    if args.port == 8080 or args.container.startswith('-'):
        parser.error('specify a drained replica and its container')
    base = f'http://127.0.0.1:{args.port}'
    a, b = secrets.token_hex(24), secrets.token_hex(24)
    codes = secrets.SystemRandom().sample(range(100000, 1000000), 4)
    doc = ''.join(f'网点{i:04d}：签收异常先核对订单和物流记录，登记处理进度，不得承诺退款。\n'
                  for i in range(284))
    # With 1-slot v5 pool, a second salt evicts the single draft snapshot (expected=0);
    # with Track C1's 64-slot LRU pool, salt B misses (0) while salt A stays resident (4).
    for i, (salt, hit, expected) in enumerate([(a, False, (0,)), (a, True, (4,)), (b, False, (0,)), (a, True, (0, 4))]):
        before = decode.counters(base)
        count = restores(args.container)
        messages = [
            {'role': 'system', 'content': doc + '只原样返回当前订单的6位取件码，禁止输出其他任何字符。'},
            {'role': 'user', 'content': f'订单号 AB{871250+i}，本次取件码是{codes[i]}。取件码是什么？'}]
        payload = dict(model=decode.MODEL, cache_salt=salt, temperature=0, max_tokens=32,
                       chat_template_kwargs={'enable_thinking': False}, messages=messages)
        with decode.suite._post(base, '/v1/chat/completions', payload) as response:
            r = json.load(response)
        after = decode.counters(base)
        if after[decode.FINISHED] - before[decode.FINISHED] != 1:
            raise ValueError('other requests completed during isolation test')
        cached = r['usage']['prompt_tokens_details']['cached_tokens']
        delta = restores(args.container) - count
        ok = r['choices'][0]['message']['content'].strip() == str(codes[i])
        print(json.dumps(dict(case=i, ok=ok, cached=cached, prompt=r['usage']['prompt_tokens'],
                              restores=delta)), flush=True)
        if not ok or (cached > 0) != hit or delta not in expected:
            raise ValueError(f'prefix isolation failed at case {i}')

    with decode.suite._post(base, '/tokenize', dict(model=decode.MODEL, prompt=doc)) as response:
        ids = json.load(response)['tokens']
    salt = secrets.token_hex(24)
    payload = dict(prompt=ids, cache_salt=salt)
    count = restores(args.container)
    first = decode.run(base, 'tokens-first', payload, 32, 6251, 0.6, False)
    repeat = decode.run(base, 'tokens-repeat', payload, 32, 6251, 0.6, False)
    boundary = repeat['cached']
    if first['cached'] or not 2048 <= boundary < len(ids) or restores(args.container) - count != 4:
        raise ValueError('missing native prefix or unexpected restore count')
    # The only changed token is the last one of the previously matched block.
    ids[boundary - 1] = next(token for token in ids if token != ids[boundary - 1])
    changed = decode.run(base, 'tokens-edited', payload, 32, 6251, 0.6, False)
    if changed['cached'] >= boundary or restores(args.container) - count != 4:
        raise ValueError('edited prefix reused a stale checkpoint')


if __name__ == '__main__':
    main()
