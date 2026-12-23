# SPDX-License-Identifier: Apache-2.0
"""Functional gate for an exclusive Muse replica on 127.0.0.1:18004.

Run: python3 -m muse_glimmer.bench.gate_s6_quality [--seed 6251]
This is not the exact-length latency benchmark (see bench_cold_20k).
Only fixed check names, counts and status are exported, never model text.
"""

import argparse
import ast
import json
import random
import re
import secrets
import warnings

from muse_glimmer.bench import bench_muse_vs_qwen38 as bench
from muse_glimmer.bench import probe_long_vision as vision

URL, MODEL = vision.URL, vision.MODEL
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
LONG = 20_000
BAD = re.compile(
    r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd\u200b\ufeff]'
    r'|锟斤拷|ï¿½|Ã.|â€|<\||\|>|</?(?:atem:|think|reasoning|analysis|tool_call)'
    r'|\bto\s*=\s*[\w.]|(?:^|\n)\s*(?:assistant|analysis|reasoning|思考过程)\s*[:：]', re.I)


class Failure(Exception):
    """Only raised with fixed local reason codes, never server strings."""


def require(ok, reason):
    if not ok:
        raise Failure(reason)


def clean(content, reasoning):
    require(not bench.find_framing_leaks(content, reasoning)
            and not BAD.search(content) and not BAD.search(reasoning), 'encoding_or_leak')
    require(not bench.detect_refusal(content) and bench.rep_ratio(content) < 0.30, 'refusal_or_repeat')
    return content.strip()


def chat(messages, seed, *, tools=None, cold=False):
    extra = {'seed': seed, 'chat_template_kwargs': {'reasoning_effort': 'low'}}
    if cold:
        extra['cache_salt'] = secrets.token_hex(16)
    result = bench.stream_chat(URL, MODEL, messages, **SAMPLING, tools=tools, max_tokens=512,
                               extra_body=extra, collect_metrics=cold)
    require(result['finish_reason'] == 'stop' and not result['tool_calls']
            and result['completion_tokens'] > 0 and result['ttft_first_content_s'] is not None,
            'incomplete')
    if cold:
        require(LONG <= result['prompt_tokens'] <= LONG + 512, 'length')
        require(result['cached_tokens'] in (None, 0) and result['prefix_cache_hits_delta'] == 0
                and result['preemptions_delta'] == 0, 'not_cold')
    text = clean(result['content'], result['reasoning'])
    require(text, 'empty')
    return text


def user(content):
    return {'role': 'user', 'content': content}


def chinese(seed):
    question = '书架原有32本书，借出7本，归还3本。请用“书架上还剩”开头的完整中文句子回答现在有几本书。只写答案，用阿拉伯数字。'
    answer = chat([user(question)], seed)
    require(re.fullmatch(r'书架上还剩(?:下)?\s*28\s*本书[。！.!]?', answer), 'answer')


def coding(seed):
    task = 'Write only Python code: def square(n): with a single return statement computing the square of integer n. No comments, annotations or docstrings.'
    answer = chat([user(task)], seed)
    fence = re.fullmatch(r'```(?:python|py)?\s*\n(.*?)\n```', answer, re.S | re.I)
    # Match syntax trees only. Never execute or import code from a completion.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        tree = ast.dump(ast.parse(fence[1] if fence else answer))
    require(any(tree == ast.dump(ast.parse('def square(n): return ' + expr))
                for expr in ('n*n', 'n**2', 'pow(n,2)')), 'code')


def multiturn(seed):
    red, blue, replacement = random.Random(seed).sample(range(100000, 1000000), 3)
    messages = [user(f'请记住：红队编号是{red}，蓝队编号是{blue}。只回复“已记录”。')]
    first = chat(messages, seed)
    require(first.rstrip('。.') == '已记录', 'ack')
    messages += [{'role': 'assistant', 'content': first},
                 user(f'更正：蓝队编号改为{replacement}。请依次输出蓝队和红队的最新编号，只写数字，空格分隔。')]
    require(chat(messages, seed).split() == [str(replacement), str(red)], 'history')


def tool(seed):
    name, parcel = 'lookup_parcel', 'BX-714'
    tools = [{'type': 'function', 'function': {
        'name': name, 'description': 'Look up a parcel pickup code by parcel_id.',
        'parameters': {'type': 'object', 'properties': {'parcel_id': {'type': 'string'}},
                       'required': ['parcel_id'], 'additionalProperties': False}}}]
    messages = [user(f'请调用一次 lookup_parcel 查询包裹 {parcel}，拿到结果后仅输出六位数字取件码，不要任何其他文字。')]
    # The SSE helper can synthesize missing IDs/types; validate the raw call instead.
    response = bench.post_json(URL, '/v1/chat/completions', dict(
        model=MODEL, messages=messages, tools=tools, tool_choice='auto', stream=False,
        max_tokens=512, seed=seed, chat_template_kwargs={'reasoning_effort': 'low'}, **SAMPLING))
    choice, = response['choices']
    msg = choice['message']
    require(choice['finish_reason'] == 'tool_calls' and msg['role'] == 'assistant', 'tool_finish')
    require(not clean(msg.get('content') or '', msg.get('reasoning') or msg.get('reasoning_content') or ''),
            'tool_preface')
    calls = msg['tool_calls']
    require(isinstance(calls, list) and len(calls) == 1, 'call_count')
    call = calls[0]
    call_id, fn = call['id'], call['function']
    require(isinstance(call_id, str) and re.fullmatch(r'[\w.:-]+', call_id, re.ASCII)
            and call['type'] == 'function' and fn['name'] == name, 'call_structure')
    # Preserve duplicate keys: json.loads normally accepts the last value silently.
    args = fn['arguments']
    require(isinstance(args, str) and json.loads(args, object_pairs_hook=tuple) == (('parcel_id', parcel),),
            'arguments')
    code = str(random.Random(seed).randint(100000, 999999))
    history = [*messages, {'role': 'assistant', 'content': None, 'tool_calls': calls},
               {'role': 'tool', 'name': name, 'tool_call_id': call_id,
                'content': json.dumps({'pickup_code': code})}]
    require(chat(history, seed, tools=tools) == code, 'tool_result')


def long_document(seed):
    # build_salted_prompt draws a six-digit salt from Random(seed); do not echo it.
    codes = random.Random(f'codes:{seed}').sample(range(100000, 1000000), 3)
    facts = [(pos, f'{label}站的验收编号是{code}。')
             for pos, label, code in zip((0.08, 0.50, 0.92), '甲乙丙', codes)]
    doc = bench.build_salted_prompt(URL, MODEL, LONG, seed, needles=facts)
    answer = chat([user(doc + '\n依次给出甲站、乙站、丙站的验收编号，只写三组六位数字，用空格分隔。')], seed, cold=True)
    require(answer.split() == list(map(str, codes)), 'recall')


def chart(seed):
    # The combined OCR probe reports numbers only. Also check a whole visual answer.
    image, truth = bench.make_chart_png()
    parts = [{'type': 'image_url', 'image_url': {'url': bench._b64_data_uri(image, 'image/png')}},
             {'type': 'text', 'text': 'Return the largest and smallest bar values, in that order. Only two numbers separated by a space.'}]
    require(chat([user(parts)], seed).split() == [truth['max_value'], truth['min_value']], 'chart')


def ocr(seed):
    require(vision.probe(0, seed, 8)['passed'], 'ocr_or_dflash2')


def run(seed):
    failures = {}
    checks = (chinese, coding, tool, multiturn, long_document, chart, ocr)
    for index, check in enumerate(checks):
        try:
            check((seed + index) % (1 << 31))
        except Failure as exc:
            failures[check.__name__] = str(exc)
        except Exception as exc:
            # Do not include exception messages: e.g. SyntaxError may echo the answer.
            failures[check.__name__] = type(exc).__name__
    return dict(passed=not failures, seed=seed, checks=len(checks), failures=failures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=secrets.randbits(31))
    report = run(parser.parse_args(argv).seed)
    print(json.dumps(report), flush=True)
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
