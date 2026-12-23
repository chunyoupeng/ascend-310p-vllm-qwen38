"""Matched text / screenshot / chart trials on one isolated loopback TP4 replica."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import secrets
import socket
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import monotonic

if __package__:
    from .bench_decode import DECODE, SAMPLING, snapshot
    from .bench_prefill import COMPUTED, COUNT, EXTRA, PREFILL, QUEUE, lab_port
    from .client import request, stream
    from .cooldown import wait_until_cool
else:
    from bench_decode import DECODE, SAMPLING, snapshot
    from bench_prefill import COMPUTED, COUNT, EXTRA, PREFILL, QUEUE, lab_port
    from client import request, stream
    from cooldown import wait_until_cool

CASES = ('text', 'single', 'multi', 'reverse')
IMAGE_TOKEN_ID = 200092  # Muse-Glimmer-1.5-30B-w8a8-310p/config.json
# Optional, request-level lab instrumentation, not standard vLLM histograms.
STAGES = ('body_receive', 'mm_preprocess', 'vit', 'feature_transfer', 'lm_prefill')
STAGE_METRICS = tuple(f'request_{s}_time_seconds_{suffix}' for s in STAGES for suffix in ('sum', 'count'))
ENCODED = 'mm_images_encoded_total'
QUERIES = 'mm_cache_queries_total'
CACHED = 'mm_cache_hits_total'
TOOL = dict(type='function', function=dict(name='submit', description='提交核验结果',
            parameters=dict(type='object', properties={'result': {'type': 'string'}}, required=['result'])))


@dataclass(frozen=True)
class Image:
    data: bytes
    answer: str

    @property
    def size(self) -> tuple[int, int]:
        if not self.data.startswith(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR') or len(self.data) < 24:
            raise ValueError('expected PNG with an IHDR header')
        return struct.unpack('>II', self.data[16:24])

    def part(self) -> dict:
        url = 'data:image/png;base64,' + base64.b64encode(self.data).decode('ascii')
        return dict(image_url=url, uuid=hashlib.sha256(self.data).hexdigest())


def image_slots(tokens: list[int], hashes: list[str]) -> list[dict]:
    """Pair ordered image digests with template slots, not with unverified worker features."""
    runs = []
    for i, token in enumerate(tokens):
        if type(token) is not int or token < 0:
            raise ValueError('invalid token ID')
        if token == IMAGE_TOKEN_ID:
            if not runs or runs[-1][1] != i:
                runs.append([i, i + 1])
            else:
                runs[-1][1] += 1
    if len(runs) != len(hashes) or len({end - start for start, end in runs}) > 1:
        raise ValueError('unexpected Muse placeholder count or unequal fixed-resolution slots')
    return [dict(start=start, end=end, image_sha256=sha) for (start, end), sha in zip(runs, hashes)]


def calibrate(port: int, model: str, effort: str, target: int, budget: int, case: str,
              screenshot: Image, chart: Image, tool: bool) -> tuple[dict, str, list[dict]]:
    if screenshot.size != chart.size or min(screenshot.size) <= 0 or screenshot.data == chart.data:
        raise ValueError('use distinct screenshot and chart PNGs with the same resolution')
    if (screenshot.answer == chart.answer or any(not a or ',' in a or a.strip() != a
                                               for a in (screenshot.answer, chart.answer))):
        raise ValueError('need distinct, non-empty answer fields without commas or outer whitespace')
    code = str(random.Random(target).randrange(100000, 1000000))
    sources = [screenshot, chart]
    if case == 'reverse':
        sources.reverse()
    expected = ','.join([code, *(s.answer for s in sources)])
    n_images = {'text': 0, 'single': 1, 'multi': 2, 'reverse': 2}[case]
    hashes = [hashlib.sha256(s.data).hexdigest() for s in sources[:n_images]]
    parts = [s.part() if i < n_images else dict(type='text', text=f'\n文字资料：{s.answer}。\n')
             for i, s in enumerate(sources)]
    question = ('\n请先给出文首批号，再按两份资料的出现顺序提取答案：截图取验证码，'
                '柱状图取最高柱的横轴标签，文字资料直接取冒号后的值。三个字段用半角逗号分隔。'
                + ('只调用 submit，result 为该字符串。' if tool else '只输出该字符串，不要解释。'))
    template = dict(model=model, chat_template_kwargs={'reasoning_effort': effort})
    if tool:
        template.update(tools=[TOOL])
    # Measure the real template including both source slots before adding background.
    line = '档案记录：各站点按时间顺序记录排队时长、设备负载与处理进度。\n'
    lines = extra = 0
    for attempt in range(8):
        content = [dict(type='text', text=f'本批号：{code}。\n' + line * (lines // 2)), parts[0],
                   dict(type='text', text='\n' + line * (lines - lines // 2) + 'END' + ' data' * extra + '\n'),
                   parts[1], dict(type='text', text=question)]
        template['messages'] = [dict(role='user', content=content)]
        with request(port, '/tokenize', template) as (response, _):
            result = json.load(response)
        if target + budget > (result.get('max_model_len') or 0):
            raise ValueError('unknown or insufficient window for the complete prompt and output budget')
        gap = target - result['count']
        if not gap:
            body = dict(template, reasoning_effort=effort, max_tokens=budget, **SAMPLING)
            if tool:
                body['tool_choice'] = 'auto'
            if len(result['tokens']) != target:
                raise ValueError('token count does not match the actual template')
            return body, expected, image_slots(result['tokens'], hashes)
        if attempt == 0:
            if gap < 0:
                raise ValueError('template and sources alone exceed the requested length')
            initial_gap = gap
            lines = gap // 64
            if lines:
                continue
        elif attempt == 1 and lines and initial_gap > gap > 64:
            lines = lines * initial_gap // (initial_gap - gap)
            continue
        if extra + gap < 0:
            lines, extra = lines // 2, 0
        else:
            extra += gap
    raise ValueError(f'cannot calibrate {case} to {target} tokens')


def timings(before: dict[str, float], after: dict[str, float], total: int, first_event: float,
            images: int, stages: bool) -> dict:
    checks = {COUNT: 1, 'request_success_total': 1, 'request_decode_time_seconds_count': 1,
              'prompt_tokens_cached_total': 0, 'num_preemptions_total': 0, COMPUTED: total,
              QUERIES: images, CACHED: 0}
    if stages:
        checks[ENCODED] = images
        checks.update({f'request_{s}_time_seconds_count': 1 for s in STAGES})
    delta = {k: after[k] - before[k] for k in before if k in after}
    for key, value in checks.items():
        if delta[key] != value:
            raise ValueError(f'{key}: expected {value}, got {delta[key]}')
    if (delta[QUEUE] < 0 or delta[PREFILL] <= 0 or delta[DECODE] < 0
            or delta[PREFILL] + delta[QUEUE] > first_event):
        raise ValueError('inconsistent queue, prefill or decode timing')
    result = dict(queue_s=delta[QUEUE], prefill_s=delta[PREFILL], decode_s=delta[DECODE],
                  vit_plus_lm_s=None, **{s + '_s': None for s in STAGES})
    if stages:
        elapsed = {s: delta[f'request_{s}_time_seconds_sum'] for s in STAGES}
        if (min(elapsed.values()) < 0 or elapsed['lm_prefill'] <= 0
                or (images and elapsed['vit'] <= 0)
                or (not images and any(elapsed[s] for s in ('vit', 'mm_preprocess', 'feature_transfer')))
                or sum(elapsed.values()) + delta[QUEUE] > first_event):
            raise ValueError('inconsistent exclusive stage timings')
        result.update({s + '_s': v for s, v in elapsed.items()})
        result['vit_plus_lm_s'] = elapsed['vit'] + elapsed['lm_prefill']
    return result


def run(port: int, body: dict, expected: str, total: int, images: int, stages: bool) -> dict:
    gate = wait_until_cool()
    if not gate.ready:
        raise RuntimeError(f'cooldown failed: {gate}')
    metrics = (*EXTRA, QUERIES, CACHED)
    if stages:
        metrics += (*STAGE_METRICS, ENCODED)
    # KV cache_salt does not isolate the multimodal processor cache.
    salt = secrets.token_hex(24)
    message, = body['messages']
    content = [dict(p, uuid=f'{salt}-{i}') if 'image_url' in p else p
               for i, p in enumerate(message['content'])]
    before = snapshot(port, extra=metrics)
    timeout = 3600 if body.get('vllm_xargs', {}).get('muse_capacity_guard') == 1 else 600
    started = monotonic()
    row = stream(port, dict(body, cache_salt=salt, messages=[dict(message, content=content)]), timeout=timeout)
    if timeout == 3600:
        row['guarded_wall_s'] = monotonic() - started
    after = snapshot(port, extra=metrics)
    usage = row['usage']
    if (usage['prompt_tokens'] != total or not 0 < usage['completion_tokens'] <= body['max_tokens']
            or (usage.get('prompt_tokens_details') or {}).get('cached_tokens')):
        raise ValueError(f'unexpected usage: {usage}')
    calls = row['tool_calls']
    if 'tools' in body:
        if (row['finish_reason'] != 'tool_calls' or len(calls) != 1 or not calls[0]['id'].strip()
                or calls[0]['name'] != 'submit' or json.loads(calls[0]['arguments']) != {'result': expected}):
            raise ValueError('incorrect multimodal tool call')
    elif (row['finish_reason'] != 'stop' or calls or row['first_content_s'] is None
          or row['text'].strip() != expected):
        raise ValueError(f'incorrect batch number, OCR, chart or source order; or abnormal finish: '
                         f"{row['finish_reason']} {row['text'][:256]!r} {usage}")
    times = timings(before, after, total, row['first_event_s'], images, stages)
    return dict(row, **times, cooldown=asdict(gate), cached=0, new=total, preemptions=0,
                mm_cache_hits=0, mm_cache_queries=images, encoded_images=images if stages else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-host', required=True)
    parser.add_argument('--port', type=lab_port, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--screenshot', type=Path, required=True)
    parser.add_argument('--ocr', required=True, help='verification code in the screenshot')
    parser.add_argument('--chart', type=Path, required=True)
    parser.add_argument('--label', required=True, help='x-axis label of the tallest bar')
    parser.add_argument('--lengths', type=int, nargs='+', default=[20000])
    parser.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--efforts', choices=['low', 'high'], nargs='+', default=['low', 'high'])
    parser.add_argument('--tokens', type=int, default=2048)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--tool', action='store_true')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--tokenize-only', action='store_true', help='verify template slots without generating')
    checks.add_argument('--capacity-only', action='store_true', help='one isolated functional POST; no latency sample')
    parser.add_argument('--capacity-guard', action='store_true', help='require isolated per-chunk temperature checks')
    parser.add_argument('--stages', action='store_true', help='require lab-only stage and visual cache counters')
    args = parser.parse_args()
    if args.isolated_host != socket.gethostname() or args.port < 1024:
        parser.error('run only on the named isolated replica with a dedicated loopback port')
    if args.rounds < 3 or min(args.lengths) < 512 or args.tokens <= 0:
        parser.error('need >=3 rounds, >=512 prompt tokens and a positive output budget')
    if args.capacity_only and (len(args.lengths) != 1 or len(args.efforts) != 1 or args.cases != ['single']
                               or args.tool or args.stages):
        parser.error('capacity requires one length, one effort and --cases single')
    if not args.tokenize_only and max(args.lengths) >= 150000 and not args.capacity_guard:
        parser.error('long-context generation now requires an isolated per-chunk guard')
    if args.capacity_guard and (not args.capacity_only or args.port != 18004
                                or os.getenv('MUSE_CAPACITY_VERIFIED') != '1'
                                or os.getenv('MUSE_LAB_MAX_C') != '68'):
        parser.error('use the guarded capacity launcher on a verified 18004 instance')
    screenshot = Image(args.screenshot.read_bytes(), args.ocr)
    chart = Image(args.chart.read_bytes(), args.label)
    for total in args.lengths:
        for effort in args.efforts:
            for case in args.cases:
                body, expected, slots = calibrate(args.port, args.model, effort, total, args.tokens,
                                                  case, screenshot, chart, args.tool)
                if args.capacity_guard:
                    body['vllm_xargs'] = dict(muse_capacity_guard=1)
                group = dict(case=case, total=total, effort=effort, model=args.model, max_tokens=args.tokens,
                             mode='single', network='loopback', host=args.isolated_host, port=args.port,
                             tool=args.tool, stages=args.stages, image_slots=slots, resolution=screenshot.size,
                             request_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
                             **SAMPLING)
                if args.tokenize_only:
                    print(json.dumps(dict(group, tokenize_only=True)), flush=True)
                    continue
                if args.capacity_only:
                    row = run(args.port, body, expected, total, len(slots), False)
                    details = row['usage']['prompt_tokens_details']
                    if details['multimodal_tokens'] != {'image': slots[0]['end'] - slots[0]['start'] + 2}:
                        raise ValueError('unexpected image token count in capacity trial')
                    evidence = {k: row[k] for k in ('usage', 'finish_reason', 'text', 'cooldown', 'cached', 'new',
                                                   'preemptions', 'mm_cache_hits', 'mm_cache_queries')}
                    if args.capacity_guard:
                        evidence['guarded_wall_s'] = row['guarded_wall_s']
                    print(json.dumps(dict(group, capacity_only=True, capacity_guard=args.capacity_guard,
                                          **evidence), allow_nan=False), flush=True)
                    continue
                measured = []
                for i in range(args.rounds + 1):
                    row = run(args.port, body, expected, total, len(slots), args.stages)
                    print(json.dumps(dict(group, **row, round=i, warmup=i == 0), allow_nan=False), flush=True)
                    if i:
                        measured.append(row)
                keys = ('queue_s', 'prefill_s', 'decode_s', 'first_event_s',
                        'first_tool_s' if args.tool else 'first_content_s', 'vit_plus_lm_s',
                        *(s + '_s' for s in STAGES))
                summary = {k: median(r[k] for r in measured) if measured[0][k] is not None else None for k in keys}
                print(json.dumps(dict(group, median_s=summary, rounds=args.rounds), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
