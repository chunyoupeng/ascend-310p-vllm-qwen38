# SPDX-License-Identifier: Apache-2.0
"""Verify facts and a tool round trip across real KV boundaries via the lab gateway."""

import argparse
import json
import random
import re
import secrets

from . import gate_s6_quality as qa
from .bench_cold_20k import MODEL, TOKENS, bench, cold


def aligned(port, messages, *, tools=None):
    """Extend the first user's document before the question, never delete any input."""
    prompt = dict(model=MODEL, messages=[dict(m) for m in messages], chat_template_kwargs={'reasoning_effort': 'low'})
    if tools:
        prompt['tools'] = tools
    message = prompt['messages'][0]
    head, tail = message['content'].split('<FILL>')
    pad = 0
    for _ in range(4):
        message['content'] = head + ' data' * pad + tail
        with cold.request(port, '/tokenize', prompt) as (resp, _, _):
            n = json.load(resp)['count']
        if n == TOKENS:
            return prompt
        if n > TOKENS:
            raise ValueError('oversized input')
        pad += TOKENS - n
    raise ValueError('could not calibrate the chat prompt')


def chat(port, prompt, seed, sessions):
    body = dict(prompt, max_tokens=512, seed=seed, stream=False, **cold.SAMPLING)
    if 'tools' in body:
        body['tool_choice'] = 'auto'
    with cold.request(port, '/v1/chat/completions', body) as (resp, _, _):
        session = resp.getheader('X-Muse-Wave')
        result = json.load(resp)
    qa.require(session is not None and session not in sessions, 'missing_wave')
    sessions.append(session)
    usage = result['usage']
    qa.require(usage['prompt_tokens'] == TOKENS and usage['completion_tokens'] > 0, 'length')
    qa.require((usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) == 0, 'cache_hit')
    choice, = result['choices']
    msg = choice['message']
    text = qa.clean(msg.get('content') or '', msg.get('reasoning') or msg.get('reasoning_content') or '')
    qa.require(msg['role'] == 'assistant', 'role')
    return text, msg.get('tool_calls') or [], choice['finish_reason']


def run(port, seed):
    sessions = []
    base = f'http://127.0.0.1:{port}'
    rng = random.Random(f'wave:{seed}')
    codes = rng.sample(range(100000, 1000000), 3)
    facts = [(pos, f'{label}站的验收编号是{code}。')
             for pos, label, code in zip((.08, .50, .92), '甲乙丙', codes)]
    doc = bench.build_salted_prompt(base, MODEL, 19200, seed, needles=facts)
    positions = []
    for _, fact in facts:
        with cold.request(port, '/tokenize', dict(model=MODEL, prompt=doc[:doc.index(fact)])) as (resp, _, _):
            positions.append(json.load(resp)['count'])
    qa.require(positions[0] < 6500 and 7000 < positions[1] < 13500 and 14000 < positions[2] < 19500, 'locations')
    messages = [qa.user(doc + '\nEND<FILL>\n依次给出甲站、乙站、丙站的验收编号，只写三组六位数字，用空格分隔。')]
    text, calls, finish = chat(port, aligned(port, messages), seed, sessions)
    qa.require(text.split() == list(map(str, codes)) and not calls and finish == 'stop', 'recall')
    parcel = f'BX-{rng.randrange(100, 999)}'
    name = 'lookup_parcel'
    tools = [{'type': 'function', 'function': {
        'name': name, 'description': 'Look up a parcel pickup code by parcel_id.',
        'parameters': {'type': 'object', 'properties': {'parcel_id': {'type': 'string'}},
                       'required': ['parcel_id'], 'additionalProperties': False}}}]
    messages = [qa.user(f'待查的包裹编号是 {parcel}。\n' + doc +
                        '\nEND<FILL>\n请用文首给出的包裹编号调用一次 lookup_parcel。拿到结果后仅输出六位数字取件码。')]
    prompt = aligned(port, messages, tools=tools)
    text, calls, finish = chat(port, prompt, seed, sessions)
    qa.require(not text and finish == 'tool_calls' and len(calls) == 1, 'tool_finish')
    call, = calls
    fn = call['function']
    qa.require(call['type'] == 'function' and re.fullmatch(r'[\w.:-]+', call['id'], re.ASCII)
               and fn['name'] == name and json.loads(fn['arguments'], object_pairs_hook=tuple) == (('parcel_id', parcel),),
               'tool_structure')
    code = str(rng.randint(100000, 999999))
    # Preserve the actual previous user message and tool-call ID on backfill.
    history = [*prompt['messages'], {'role': 'assistant', 'content': None, 'tool_calls': calls},
               {'role': 'tool', 'name': name, 'tool_call_id': call['id'],
                'content': json.dumps({'pickup_code': code})}]
    result = qa.bench.post_json(base, '/v1/chat/completions', dict(
        model=MODEL, messages=history, tools=tools, tool_choice='auto', max_tokens=512,
        stream=False, seed=seed, chat_template_kwargs={'reasoning_effort': 'low'}, **cold.SAMPLING))
    choice, = result['choices']
    msg = choice['message']
    answer = qa.clean(msg.get('content') or '', msg.get('reasoning') or msg.get('reasoning_content') or '')
    qa.require(choice['finish_reason'] == 'stop' and not msg.get('tool_calls') and answer == code, 'tool_backfill')
    return dict(passed=True, seed=seed, sessions=sessions, document_offsets=positions,
                prompt_tokens=TOKENS, recall=True, tool_call=True, backfill=True,
                backfill_tokens=result['usage']['prompt_tokens'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=18005)
    p.add_argument('--seed', type=int, default=secrets.randbits(31))
    args = p.parse_args()
    print(json.dumps(run(args.port, args.seed)))
