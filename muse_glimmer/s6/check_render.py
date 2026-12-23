"""No generation. Check text iff C's actual chat renderer, /tokenize and ID replay agree."""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets

from muse_glimmer.bench_prefill import calibrate, lab_port
from muse_glimmer.bench_session import snapshot, tokenize
from muse_glimmer.client import request


def render(port: int, body: dict) -> dict:
    with request(port, '/v1/chat/completions/render', body) as (response, _):
        return json.load(response)


def check(port: int, model: str, effort: str, target: int) -> dict:
    body, _ = calibrate(port, model, effort, target, 2048)
    ids = tokenize(port, body)
    body.update(cache_salt=secrets.token_hex(24), stream=True, stream_options={'include_usage': True})
    direct = render(port, body)
    replay = render(port, dict(body, kv_transfer_params={'prompt_token_ids': ids}))
    if (len(ids) != target or direct.get('token_ids') != ids or replay.get('token_ids') != ids
            or direct.get('features') is not None or direct.get('model') != model
            or direct['sampling_params']['max_tokens'] != body['max_tokens']
            or direct.get('cache_salt') != body['cache_salt']):
        raise ValueError(f'render mismatch: {target} {effort}')
    for key in ('model', 'features', 'sampling_params', 'cache_salt', 'parse_context',
                'reasoning_ended', 'reasoning_parser_kwargs'):
        if direct.get(key) != replay.get(key):
            raise ValueError(f'replay changed {key}: {target} {effort}')
    digest = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    return dict(model=model, effort=effort, total=target, digest=digest, max_tokens=body['max_tokens'],
                same_ids=True, same_sampling=True, same_parser=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=lab_port, default=18004)
    parser.add_argument('--model', default='Muse-Glimmer-1.5-30B')
    parser.add_argument('--lengths', type=int, nargs='+', default=[13849, 14000, 20000, 20080])
    args = parser.parse_args()
    before = snapshot(args.port)
    for target in args.lengths:
        rows = [check(args.port, args.model, effort, target) for effort in ('low', 'high')]
        if rows[0]['digest'] == rows[1]['digest']:
            raise ValueError('rendered thinking levels do not differ')
        for row in rows:
            print(json.dumps(row), flush=True)
    after = snapshot(args.port)
    if before['request_success_total'] != after['request_success_total']:
        raise ValueError('generation overlapped renderer check')
    print(json.dumps(dict(generations=0, request_success_total=after['request_success_total'])))


if __name__ == '__main__':
    main()
