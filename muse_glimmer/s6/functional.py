"""Run the S6 prototype's seven existing functional checks, not a speed test.

Set PYTHONPATH to an independent engine copy containing the original bench/
and this project's benchmark modules. Run only on an isolated C host.
"""
from __future__ import annotations

import argparse
import json
import secrets
import socket
from dataclasses import asdict
from unittest.mock import patch

from muse_glimmer.bench import gate_s6_quality as qa
from muse_glimmer.bench_prefill import COMPUTED, COUNT, EXTRA, SAMPLING, snapshot
from muse_glimmer.cooldown import wait_until_cool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-host', required=True)
    parser.add_argument('--short-only', action='store_true', help='defer the separate 20K document')
    args = parser.parse_args()
    if args.isolated_host != socket.gethostname() or qa.URL != 'http://127.0.0.1:18004':
        parser.error('requires isolated prototype on local port 18004')
    original_post = qa.bench.http_post
    samples = []

    def guarded_post(base_url: str, path: str, payload: dict, timeout: int = 900):
        if base_url != qa.URL:
            raise ValueError('unexpected endpoint')
        if path == '/v1/chat/completions':
            if (any(payload.get(k) != v for k, v in SAMPLING.items())
                    or payload['chat_template_kwargs']['reasoning_effort'] != 'low'):
                raise ValueError('unexpected sampling or reasoning effort')
            payload = dict(payload, reasoning_effort='low', cache_salt=secrets.token_hex(24))
            gate = wait_until_cool()
            if not gate.ready:
                raise RuntimeError(f'cooldown failed: {gate}')
            samples.append(asdict(gate))
        return original_post(base_url, path, payload, timeout=timeout)

    checks = [qa.chinese, qa.coding, qa.tool, qa.multiturn, qa.chart, qa.ocr]
    if not args.short_only:
        checks.append(qa.long_document)
    failed = []
    with patch.object(qa.bench, 'http_post', guarded_post):
        for check in checks:
            samples.clear()
            before = snapshot(18004, extra=EXTRA)
            error = None
            try:
                check(SAMPLING['seed'])
            except qa.Failure as exc:
                error = str(exc)
            after = snapshot(18004, extra=EXTRA)
            delta = {k: after[k] - before[k] for k in (COUNT, COMPUTED, 'request_success_total',
                                                      'prompt_tokens_cached_total', 'num_preemptions_total')}
            if (not samples or delta[COUNT] != len(samples) or delta['request_success_total'] != len(samples)
                    or delta['prompt_tokens_cached_total'] or delta['num_preemptions_total']):
                raise ValueError(f'unexpected engine counters: {delta}')
            print(json.dumps(dict(check=check.__name__, **SAMPLING, effort='low', passed=not error,
                                  error=error, cooldown=samples, delta=delta)), flush=True)
            if error:
                failed.append(check.__name__)
    if failed:
        raise SystemExit(f'failed checks: {failed}')


if __name__ == '__main__':
    main()
