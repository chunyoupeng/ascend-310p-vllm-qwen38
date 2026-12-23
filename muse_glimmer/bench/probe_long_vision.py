# SPDX-License-Identifier: Apache-2.0
"""Isolated TP4 gate: retrieve an early text needle and read a screenshot together."""

import argparse
import json
import random
import re
import secrets

from muse_glimmer.bench import bench_muse_vs_qwen38 as bench

URL = 'http://127.0.0.1:18004'
MODEL = 'Muse-Glimmer-1.5-30B'


def _decode(content: list[dict], salt: str, seed: int, width: int, tokens: int) -> dict:
    """Same long prefix, different task. Report actual reuse rather than assuming a hit."""
    task = {'type': 'text', 'text': 'Implement a lock-free ring buffer in C++17 with acquire-release '
            'memory ordering and explain false sharing prevention.'}
    before = bench.get_spec_metrics(URL)
    r = bench.stream_chat(
        URL, MODEL, [{'role': 'user', 'content': [*content[:-1], task]}],
        max_tokens=tokens, ignore_eos=True,
        extra_body={'cache_salt': salt, 'seed': seed,
                    'chat_template_kwargs': {'reasoning_effort': 'low'}},
        collect_metrics=False, timeout=1500,
    )
    after = bench.get_spec_metrics(URL)
    stats = bench._spec_batch_stats(before, after, r['completion_tokens'], 1, width)
    preempts = bench._counter_delta(before, after, 'num_preemptions_total')
    passed = (
        r['completion_tokens'] == tokens and r['decode_s'] > 0
        and not r['framing_leaks'] and preempts == 0 and stats['spec_valid']
        and stats['draft_tokens'] == stats['drafts'] * (width - 1)
        and stats['drafts'] + stats['accepted'] >= tokens - 1
    )
    return dict(passed=passed, prompt=r['prompt_tokens'], completion=r['completion_tokens'],
                cached=r['cached_tokens'], preemptions=preempts,
                ttft_delta_s=r['ttft_first_token_s'], ttft_body_s=r['ttft_first_content_s'],
                total_s=r['total_s'], decode_tok_s=r['decode_tok_s'],
                tokens_per_step=1 + stats['accepted'] / stats['drafts'] if stats['spec_valid'] else None,
                **stats)


def _calibrate_total(content, target):
    # The document builder is approximate; include image placeholders and the
    # actual chat template. Only extend the input, never trim an oversized one.
    original = content[0]['text'].removesuffix('\n')
    pad = 0
    for _ in range(4):
        content[0]['text'] = original + ' data' * pad + '\n'
        result = bench.post_json(URL, '/tokenize', dict(model=MODEL,
            messages=[{'role': 'user', 'content': content}], chat_template_kwargs={'reasoning_effort': 'low'}))
        if result.get('max_model_len') and target + 256 > result['max_model_len']:
            raise ValueError('insufficient generation budget')
        if result['count'] == target:
            return
        if result['count'] > target:
            raise ValueError('start with a smaller text target')
        pad += target - result['count']
    raise ValueError('could not calibrate multimodal prompt')


def probe(text_tokens: int, seed: int, width: int, decode_tokens: int = 0, *, prompt_tokens: int = 0) -> dict:
    rng = random.Random(seed)
    png, truth = bench.make_gui_ocr_screenshot_png(err_code=str(rng.randint(1000, 9999)))
    code = str(rng.randint(100000, 999999))
    document = bench.build_salted_prompt(URL, MODEL, text_tokens, seed) if text_tokens else ''
    content = [
        {'type': 'text', 'text': f'The reference number is {code}. Remember it.\n{document}\n'},
        {'type': 'image_url', 'image_url': {'url': bench._b64_data_uri(png, 'image/png')}},
        {'type': 'text', 'text': 'Return the six-digit reference number at the start, then the '
         'ERR_CODE of the ALERT row in this screenshot. Answer with just the two numbers.'},
    ]
    if prompt_tokens:
        _calibrate_total(content, prompt_tokens)
    salt = secrets.token_hex(16)
    temperatures = bench.check_npu_temperatures()
    before = bench.get_spec_metrics(URL)
    r = bench.stream_chat(
        URL, MODEL, [{'role': 'user', 'content': content}], max_tokens=256,
        extra_body={'cache_salt': salt, 'seed': seed,
                    'chat_template_kwargs': {'reasoning_effort': 'low'}},
        collect_metrics=False, timeout=1500,
    )
    after = bench.get_spec_metrics(URL)
    stats = bench._spec_batch_stats(before, after, r['completion_tokens'], 1, width)
    hits = bench._counter_delta(before, after, 'prefix_cache_hits_total')
    preempts = bench._counter_delta(before, after, 'num_preemptions_total')
    numbers = re.findall(r'\d+', r['content'])
    passed = (
        numbers == [code, truth['err_code']] and not r['framing_leaks']
        and r['finish_reason'] == 'stop' and r['ttft_first_content_s'] is not None
        and r['cached_tokens'] in (None, 0) and hits == preempts == 0 and stats['spec_valid']
        and stats['accepted'] > 0 and stats['draft_tokens'] == stats['drafts'] * (width - 1)
        and stats['drafts'] + stats['accepted'] >= r['completion_tokens'] - 1
        and (r['prompt_tokens'] == prompt_tokens if prompt_tokens
             else text_tokens <= r['prompt_tokens'] <= text_tokens + 4608)
    )
    record = dict(passed=passed, seed=seed, text_target=text_tokens, prompt=r['prompt_tokens'],
                completion=r['completion_tokens'], cached=r['cached_tokens'], prefix_hits=hits,
                preemptions=preempts, recalled=code in numbers, ocr=truth['err_code'] in numbers,
                finish=r['finish_reason'], temperatures=temperatures,
                ttft_delta_s=r['ttft_first_token_s'], ttft_body_s=r['ttft_first_content_s'],
                total_s=r['total_s'], **stats)
    if decode_tokens:
        record['decode'] = _decode(content, salt, seed, width, decode_tokens)
        record['passed'] = passed and record['decode']['passed']
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text-tokens', type=int, default=0)
    parser.add_argument('--prompt-tokens', type=int, default=0, help='exact mixed total including template and image')
    parser.add_argument('--seed', type=int, default=secrets.randbits(31))
    parser.add_argument('--width', type=int, choices=(8, 16), default=8)
    parser.add_argument('--decode-tokens', type=int, default=0)
    args = parser.parse_args()
    if min(args.text_tokens, args.decode_tokens, args.prompt_tokens) < 0:
        parser.error('token counts must be nonnegative')
    record = probe(args.text_tokens, args.seed, args.width, args.decode_tokens, prompt_tokens=args.prompt_tokens)
    print(json.dumps(record), flush=True)
    return int(not record['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
