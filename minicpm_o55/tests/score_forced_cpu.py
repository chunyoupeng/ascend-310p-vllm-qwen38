#!/usr/bin/env python3
"""Private MiniCPM-o prefill parity probe. Run *inside* the lab container.

Never sets prompt_logprobs, echo, or logprobs on MRv2 (Triton not present).
Use the same unquantized FP16 embedding and output table for both variants.
The LM-head projection and normalization are re-evaluated on CPU in FP32;
this measures decoder hidden-state drift, not device sampler/head drift.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from minicpm_o55.patches.canvas_bridge import publish, read_result, request_id


def score(hidden, tokens, head, rows=16):
    """Row i predicts token i+1. Token zero is unconditioned, not scored."""
    if not (2 <= len(tokens) == len(hidden)) or rows < 1:
        raise ValueError('Need >=2 tokens with aligned final hidden states')
    logp = [None]
    top = [None]
    ids = torch.tensor(tokens, device='cpu', dtype=torch.int64)
    for i in range(0, len(tokens) - 1, rows):
        j = min(i + rows, len(tokens) - 1)
        logits = torch.nn.functional.linear(hidden[i:j].float(), head)
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite CPU head logits')
        values = torch.log_softmax(logits, dim=-1).gather(1, ids[i+1:j+1, None])
        logp.extend(values.flatten().tolist())
        top.extend(f'token_id:{x}' for x in logits.argmax(dim=-1).tolist())
    return logp, top


def capture(tokens, embedding, backend):
    n = len(tokens)
    if not 2 <= n <= 512:
        raise ValueError('Use prompts with 2–512 tokens (single prefill chunk)')
    prompt = SimpleNamespace(token_ids=tokens, embeddings=embedding.index_select(0, torch.tensor(tokens)),
                             position_ids=torch.arange(n).expand(3, -1), rope_delta=0)
    with publish(prompt, (0, n)) as path:
        payload = dict(model='openbmb/MiniCPM-o-5_5', request_id=request_id(path),
                       prompt=tokens, add_special_tokens=False, max_tokens=1, temperature=0.)
        request = urllib.request.Request(backend + '/v1/completions', data=json.dumps(payload).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
        if result['usage']['prompt_tokens'] != n:
            raise RuntimeError('Unexpected prompt length from vLLM')
        return read_result(path, (0, n))


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts', type=Path, required=True, help='Plain UTF-8, one prompt per line')
    p.add_argument('--weights', type=Path, default=Path(os.environ['O55_WEIGHTS']).parent
                   if 'O55_WEIGHTS' in os.environ else Path('/home/models/MiniCPM-o-5_5-w8a8'))
    args = p.parse_args()
    root = args.weights
    mapping = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    weight = 'model.embed_tokens.weight'
    with safe_open(root / mapping[weight], framework='pt', device='cpu') as file:
        embedding = file.get_tensor(weight)
    with safe_open(root / mapping['lm_head.weight'], framework='pt', device='cpu') as file:
        head = file.get_tensor('lm_head.weight').float()
    if embedding.shape != head.shape or embedding.shape != (248168, 2048):
        raise RuntimeError('Incompatible MiniCPM-o weight geometry')
    prompts = [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
    if not prompts:
        raise ValueError('No prompts')
    records = []
    for i, text in enumerate(prompts):
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        hidden = capture(tokens, embedding, os.environ['O55_BACKEND'])
        logp, top = score(hidden, tokens, head)
        records.append(dict(prompt_id=f'p{i}', prompt=text, tokens=[f'token_id:{x}' for x in tokens],
                            token_logprobs=logp, top1_tokens=top))
    for record in records:
        print(json.dumps(record, ensure_ascii=False, allow_nan=False))
    print(f'CPU FP32 head: {len(records)} prompts, {sum(len(r["tokens"])-1 for r in records)} scored tokens',
          file=sys.stderr)


if __name__ == '__main__':
    main()
