import asyncio
from types import SimpleNamespace
import unittest

from muse_glimmer.s6.session_tokens import _patch, START, START_ID


def ids(text):
    return [START_ID if ch == '\0' else ord(ch) for ch in text.replace(START, '\0')]


class PrefixTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        class Renderer:
            def __init__(self):
                self.tokenizer = SimpleNamespace(is_fast=True, get_vocab=lambda: {START: START_ID})
                self._tokenize_prompt_async = self.encode

            async def encode(self, prompt, params):
                await asyncio.sleep(0)
                text = prompt['prompt']
                return dict(prompt, prompt_token_ids=ids(text), encoded=text)

            async def render_chat_async(self, conversations, chat_params, *, prompt_extras):
                await asyncio.sleep(0)
                text = conversations[0][0]['content']
                return await self._tokenize_prompt_async({'prompt': text}, chat_params)

        _patch(SimpleNamespace(BaseRenderer=Renderer))
        self.renderer = Renderer()
        self.root = START + 'user 甲' + START + 'assistant'
        self.next = self.root + ' to=user\n答案。' + START + 'user 补充' + START + 'assistant'

    async def render(self, text, salt='a', **overrides):
        options = dict(add_special_tokens=False, return_token_offsets=False, truncate_prompt_tokens=None,
                       needs_detokenization=False, max_input_tokens=1000, chat_template_kwargs={})
        result = await self.renderer.render_chat_async([[dict(role='user', content=text)]],
            SimpleNamespace(**{**options, **overrides}), prompt_extras={'cache_salt': salt})
        self.assertEqual(result['prompt_token_ids'], ids(text))
        self.assertEqual(result['prompt'], text)
        return result['encoded']

    async def test_salt_and_boundary_are_both_required(self):
        await self.render(self.root)
        left, right = await asyncio.gather(self.render(self.next), self.render(self.next, 'b'))
        self.assertEqual(left, self.next[len(START + 'user 甲'):])
        self.assertEqual(right, self.next)
        for changed in (self.next.replace('甲', '乙'), self.next.replace('甲' + START, '甲?')):
            self.assertEqual(await self.render(changed), changed)
        self.assertEqual(await self.render(self.next, None), self.next)

    async def test_options_and_full_budget_keep_native_path(self):
        await self.render(self.root)
        for option in (dict(add_special_tokens=True), dict(return_token_offsets=True),
                       dict(truncate_prompt_tokens=8), dict(needs_detokenization=True),
                       dict(chat_template_kwargs={'tools': ['lookup']}), dict(max_input_tokens=4)):
            self.assertEqual(await self.render(self.next, **option), self.next)
