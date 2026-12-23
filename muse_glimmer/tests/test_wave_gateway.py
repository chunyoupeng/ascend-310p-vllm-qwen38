# SPDX-License-Identifier: Apache-2.0
import io
import json
from types import SimpleNamespace as NS

import pytest

from muse_glimmer.bench import gate_wave_20k as gate
from muse_glimmer.bench import wave_gateway as gateway
from muse_glimmer.csrc.wave_runtime import token_digest


@pytest.mark.parametrize('change', [
    {'model': 'other'}, {'n': 2}, {'messages': []}, {'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}]}]},
    {'prompt_logprobs': 1}, {'truncate_prompt_tokens': 100}, {'chat_template': 'override'},
    {'add_special_tokens': False}, {'prompt_embeds': []}, {'response_format': {'type': 'json_object'}},
])
def test_no_partition_for_other_workloads(change):
    body = dict(model=gateway.MODEL, messages=[{'role': 'user', 'content': 'hello'}])
    body.update(change)
    assert gateway.prepare(body, (6912, 6912, 6912)) is None


@pytest.mark.parametrize('length,active', [(16864, False), (16896, True), (20000, True),
                                           (20080, False), (20736, True), (20768, False)])
def test_prepare_does_not_crop_or_pad(monkeypatch, length, active):
    ids = list(range(length))
    payload = dict(model=gateway.MODEL, messages=[dict(role='user', content='查包裹')],
                   tools=[{'type': 'function'}], chat_template_kwargs={'reasoning_effort': 'low'})
    snapshot = json.dumps(payload)

    class Backend:
        def request(self, method, path, data, headers):
            assert (method, path) == ('POST', '/tokenize')
            assert json.loads(data) == payload

        def getresponse(self):
            r = io.BytesIO(json.dumps({'tokens': ids}).encode())
            r.status = 200
            return r

        def close(self):
            pass

    monkeypatch.setattr(gateway, 'HTTPConnection', lambda *a, **kw: Backend())
    result = gateway.prepare(payload, (6912, 6912, 6912))
    assert json.dumps(payload) == snapshot
    if not active:
        assert result is None
    else:
        opts, (first, second) = result
        assert first == ids[:6912] and second == ids[:13824]
        assert opts['wave_tail'] == length - 13824
        assert opts['wave_a'] == token_digest(first) and opts['wave_ab'] == token_digest(second)


def test_every_card_must_be_below_sixty(monkeypatch):
    readings = [[51, 55, 59, 59], [51, 56, 50, 53], [50, 52, 55, 56]]
    monkeypatch.setattr(gate, 'ssh', lambda i, cmd: '\n'.join(
        f'| 0 310P3 | OK | NA  {t} |' for t in readings[i]))
    assert gate.cool(range(3), 0) == readings
    readings[1][3] = 60
    with pytest.raises(TimeoutError):
        gate.cool(range(3), 0)
    readings[1].pop()
    with pytest.raises(RuntimeError, match='telemetry'):
        gate.cool(range(3), 0)


def test_single_post_refuses_unmarked_fallback(monkeypatch):
    from contextlib import contextmanager
    from muse_glimmer.bench import bench_cold_20k as single

    @contextmanager
    def request(port, path, payload):
        assert port == 18005 and path == '/v1/chat/completions'
        assert 'vllm_xargs' not in payload
        yield NS(getheader=lambda name: None), 0, 0

    monkeypatch.setattr(single.cold, 'request', request)
    monkeypatch.setattr(single.cold, 'snapshot', lambda port: {})
    monkeypatch.setattr(single.bench, 'get_spec_metrics', lambda url: {})
    monkeypatch.setattr(single.bench, 'parse_sse_chat_stream', lambda response, t0: {})
    with pytest.raises(ValueError, match='fallback'):
        single.measure({}, 6251, port=18005, require_wave=True)
