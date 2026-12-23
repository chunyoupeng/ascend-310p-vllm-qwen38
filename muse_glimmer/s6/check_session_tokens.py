"""CPU only: real Muse tokenizer + chat template. Never a model TTFT benchmark."""
import asyncio
from contextlib import nullcontext
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from muse_glimmer import bench_prefill, bench_session
from muse_glimmer.s6.session_tokens import START, START_ID, TOKENIZER_SHA256, _patch


def main():
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template

    model = Path('/models/muse')
    tokenizer_path = model / 'tokenizer.json'
    assert sha256(tokenizer_path.read_bytes()).hexdigest() == TOKENIZER_SHA256
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    template = _compile_jinja_template((model / 'chat_template.jinja').read_text())

    def render(body):
        return template.render(messages=body['messages'], add_generation_prompt=True,
                               current_date='2026-12-23', bos_token='<|begin_of_text|>',
                               **body['chat_template_kwargs'])

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def calibrate_request(port, path, body):
        assert port == 0 and path == '/tokenize'
        return nullcontext((StringIO(json.dumps({'count': len(encode(render(body)))})), 0))

    params = SimpleNamespace(add_special_tokens=False, return_token_offsets=False,
                             truncate_prompt_tokens=None, needs_detokenization=False, max_input_tokens=169984)

    class Renderer:
        def __init__(self):
            self.tokenizer = SimpleNamespace(is_fast=True, get_vocab=tokenizer.get_vocab)
            self._tokenize_prompt_async = self.full

        async def full(self, prompt, params):
            self.encoded_chars = len(prompt['prompt'])
            return dict(prompt, prompt_token_ids=encode(prompt['prompt']))

        async def render_chat_async(self, conversations, chat_params, *, prompt_extras):
            return await self._tokenize_prompt_async({'prompt': self.rendered}, params)

    _patch(SimpleNamespace(BaseRenderer=Renderer))

    async def check(effort):
        renderer = Renderer()
        with patch.object(bench_prefill, 'request', calibrate_request):
            root, answer = bench_prefill.calibrate(0, 'Muse-Glimmer-1.5-30B', effort, 13849, 2048)
        cases = {'opening': root, **{k: b for k, (b, _) in bench_session.text_branches(root, answer, answer).items()}}
        cases['changed'] = dict(root, messages=[dict(role='user', content='改' + root['messages'][0]['content'][1:])])
        cases['new_salt'] = cases['short']
        cases['unicode'] = dict(root, messages=[*cases['short']['messages'][:-1],
            dict(role='user', content='\u0301\n 🛰️\t汉字<|start|>\r\n\u200d')])
        out = {case: [] for case in cases}
        for i in range(4):
            for case, body in cases.items():
                salt = f'{effort}-{i}' + ('-other' if case == 'new_salt' else '')
                text = renderer.rendered = render(body)
                start = perf_counter_ns()
                reference = encode(text)
                direct_us = (perf_counter_ns() - start) / 1000
                start = perf_counter_ns()
                result = await renderer.render_chat_async([body['messages']],
                    SimpleNamespace(chat_template_kwargs=body['chat_template_kwargs']), prompt_extras={'cache_salt': salt})
                reused_us = (perf_counter_ns() - start) / 1000
                assert reference == result['prompt_token_ids'] and text == result['prompt']
                reused = renderer.encoded_chars < len(text)
                assert reused == (case not in ('opening', 'new_salt', 'changed')), case
                if i:
                    out[case].append((direct_us, reused_us))
                if not i:
                    print(json.dumps(dict(case=case, effort=effort, count=len(reference), equal=True, reused=reused,
                        digest=sha256(json.dumps(reference, separators=(',', ':')).encode()).hexdigest(),
                        chars=len(text), encoded_chars=renderer.encoded_chars)))
        for case, pairs in out.items():
            print(json.dumps(dict(effort=effort, case=case, cpu_only=True, pairs_us=pairs,
                                 median_us=[median(t) for t in zip(*pairs)])))

    assert encode(START) == [START_ID]
    for effort in ('low', 'high'):
        asyncio.run(check(effort))


if __name__ == '__main__':
    main()
