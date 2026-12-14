#!/usr/bin/env python3
"""Paired B1 on a drained replica. Each pair has identical prompt and seed.

The first request computes at least one full draft window, the second reuses
most of that prompt. Do not equate this with changing only draft history:
target prefill and numerical rounding may differ as well. Use a fresh tag
per run on an existing server, or the same tag after restarting for A/B.
"""
from __future__ import annotations

import argparse

if __package__:
    from . import bench_v4_decode as decode
else:
    import bench_v4_decode as decode


def check_pair(first: dict, repeat: dict) -> None:
    for key in ('seed', 'temperature', 'prompt', 'output'):
        if first[key] != repeat[key]:
            raise ValueError(f'unmatched pair: {key}')
    if not 0 <= first['cached'] <= first['prompt'] - 2048:
        raise ValueError(f'first request did not fill draft window: {first}')
    if not 0 < repeat['prompt'] - repeat['cached'] < 2048:
        raise ValueError(f'repeat did not reuse enough prefix: {repeat}')


def business(tag: str, index: int, lines: int) -> dict:
    rules = ''.join(f'网点{i:04d}：签收异常先核对订单和物流记录，登记处理进度，不得承诺退款。\n'
                    for i in range(lines))
    task = ('请写一份给客户的中文答复，解释物流记录矛盾的可能原因、需补充的材料和下一步处理流程。'
            if index % 2 == 0 else
            '你是工单处理助手。按执行顺序写出查单、异常登记、回访三个工具的参数 JSON 和失败处理说明。')
    return {'messages': [
        {'role': 'system', 'content': f'内部流程版本 {tag}-{index}。\n{rules}'},
        {'role': 'user', 'content': f'订单 AB{781200 + index} 显示网点0007已签收，但我没收到货。{task}'}]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18004)
    parser.add_argument('--case', choices=('business', 'business-long', '100k'), required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--pairs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=6251)
    parser.add_argument('--tokens', type=int, default=192)
    args = parser.parse_args()
    if args.pairs < 1 or args.tokens < 8 or args.port == 8080:
        parser.error('need a drained replica, at least one pair and eight tokens')
    base = f'http://127.0.0.1:{args.port}'
    if args.case == '100k':
        doc = decode.document(base, 6251)
        cut = doc.rindex('\n', 0, len(doc) * 97 // 100) + 1
    for index in range(args.pairs):
        if args.case == '100k':
            question = ('请总结上述技术档案的核心优化方向。', '请对比 GDN 与全注意力的显存与带宽收益。')[index % 2]
            prompt = doc[:cut] + f'附录版本 {args.tag}-{index}。\n' + doc[cut:]
            payload = {'prompt': prompt + f'\n\n问题{index % 2 + 1}：{question}\n答：'}
        else:
            payload = business(args.tag, index, 284 if args.case == 'business-long' else 108)
        rows = [decode.run(base, f'{args.case}-{index}-{phase}', payload, args.tokens,
                           args.seed + index, 0.6, False) for phase in ('first', 'repeat')]
        check_pair(*rows)


if __name__ == '__main__':
    main()
