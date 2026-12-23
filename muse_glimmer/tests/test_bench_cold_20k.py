# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest

from muse_glimmer.bench import bench_cold_20k as gate


@pytest.mark.parametrize('fault', [None, 'short', 'hidden', 'hit', 'preempt', 'draft', 'wrong'])
def test_measure(monkeypatch, fault):
    stats = dict.fromkeys(gate.cold.METRICS, 0)
    stats.update(gate.cold.COUNTS)
    stats[gate.cold.PREFILL + '_sum'] = 4.3
    stats[gate.cold.TTFT + '_sum'] = 4.4
    stats[gate.cold.COMPUTED] = 19999 if fault == 'short' else 20000
    stats['num_preemptions_total'] = int(fault == 'preempt')
    counters = {'vllm:prefix_cache_hits_total': int(fault == 'hit'),
                'vllm:spec_decode_num_drafts_total': 5,
                'vllm:spec_decode_num_draft_tokens_total': 30 if fault == 'draft' else 35,
                'vllm:spec_decode_num_accepted_tokens_total': 10}
    start = iter([dict.fromkeys(stats, 0), stats])
    spec = iter([dict.fromkeys(counters, 0), counters])
    monkeypatch.setattr(gate.cold, 'snapshot', lambda port: next(start))
    monkeypatch.setattr(gate.bench, 'get_spec_metrics', lambda url: next(spec))

    @contextmanager
    def request(port, path, payload):
        assert port == 18004 and path == '/v1/chat/completions'
        assert payload['cache_salt'] and payload['temperature'] == 0.6
        yield [], 0, 0

    monkeypatch.setattr(gate.cold, 'request', request)
    monkeypatch.setattr(gate.bench, 'parse_sse_chat_stream', lambda response, t0: dict(
        prompt_tokens=20000, cached_tokens=0, completion_tokens=16, finish_reason='stop',
        content='wrong' if fault == 'wrong' else 'OK', reasoning='OK',
        ttft_first_content_s=None if fault == 'hidden' else 6.9, ttft_first_token_s=4.4))
    if fault:
        with pytest.raises(ValueError):
            gate.measure({}, 6251)
    else:
        row = gate.measure({}, 6251)
        assert row['ttft_body_s'] == 6.9 and row['prefill_s'] == 4.3


def test_calibration_uses_muse_template(monkeypatch):
    @contextmanager
    def request(port, path, payload):
        assert payload['model'] == gate.MODEL and path == '/tokenize'
        assert payload['chat_template_kwargs'] == {'reasoning_effort': 'low'}
        count = 19990 + payload['messages'][0]['content'].count(' data')
        yield NS(read=lambda: '{"count": %d}' % count), 0, 0

    monkeypatch.setattr(gate.cold, 'request', request)
    body = gate.cold.calibrate(gate.PORT, gate.TOKENS, gate.OUTPUT, model=gate.MODEL,
                               chat_template_kwargs={'reasoning_effort': 'low'})
    assert body['messages'][0]['content'].count(' data') == 10
