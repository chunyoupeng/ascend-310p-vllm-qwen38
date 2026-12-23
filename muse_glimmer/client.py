"""Loopback-only vLLM client shared by the isolated Muse experiments."""
from __future__ import annotations

import http.client
import json
from contextlib import closing, contextmanager
from time import perf_counter


@contextmanager
def request(port: int, path: str, body: dict | None = None, *, timeout: float = 600):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    with closing(http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)) as conn:
        start = perf_counter()
        conn.request('GET' if data is None else 'POST', path, data, {'Content-Type': 'application/json'})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f'{path}: HTTP {response.status}: {response.read(512)!r}')
            yield response, start


def stream(port: int, body: dict, *, wave: bool = False, timeout: float = 600) -> dict:
    payload = dict(body, stream=True, stream_options={'include_usage': True})
    first_sse = first_event = first_content = first_tool = last_event = None
    usage = finish = None
    text = []
    tools: dict[int, dict[str, str]] = {}
    with request(port, '/v1/chat/completions', payload, timeout=timeout) as (response, start):
        metadata = {'session': response.getheader('X-Muse-Wave')} if wave else {}
        for line in response:
            if not line.startswith(b'data:') or not line[5:].strip():
                continue
            elapsed = perf_counter() - start
            if line[5:].strip() == b'[DONE]':
                break
            event = json.loads(line[5:])
            if 'error' in event:
                raise ValueError(event['error'])
            if first_sse is None:
                first_sse = elapsed
            usage = event.get('usage') or usage
            for choice in event.get('choices') or []:
                if choice.get('index', 0) != 0:
                    raise ValueError('only one choice supported')
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta') or {}
                content = delta.get('content') or ''
                calls = delta.get('tool_calls') or []
                if calls or content or delta.get('reasoning') or delta.get('reasoning_content'):
                    if first_event is None:
                        first_event = elapsed
                    last_event = elapsed
                if content.strip() and first_content is None:
                    first_content = elapsed
                text.append(content)
                for call in calls:
                    if first_tool is None:
                        first_tool = elapsed
                    item = tools.setdefault(call['index'], dict(id='', name='', arguments=''))
                    fn = call.get('function') or {}
                    item['id'] += call.get('id') or ''
                    item['name'] += fn.get('name') or ''
                    item['arguments'] += fn.get('arguments') or ''
        else:
            raise ValueError('missing SSE terminator')
    answer = ''.join(text)
    if not usage or first_event is None or not finish:
        raise ValueError('incomplete response')
    if any(x in answer for x in ('\ufffd', '<think>', '</think>', '<|im_start|>', '<|im_end|>')):
        raise ValueError('invalid character or leaked template in answer')
    return dict(**metadata, first_sse_s=first_sse, first_event_s=first_event, first_content_s=first_content,
                first_tool_s=first_tool, last_event_s=last_event, finish_reason=finish,
                usage=usage, text=answer, tool_calls=[tools[i] for i in sorted(tools)])
