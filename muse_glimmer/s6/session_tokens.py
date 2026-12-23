"""Opt-in R2 text renderer experiment. Cache exact token IDs, never model KV."""
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path


TOKENIZER_SHA256 = 'c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d'
START, START_ID = '<|start|>', 200022
_scope: ContextVar[str | None] = ContextVar('muse_text_session', default=None)


@dataclass(frozen=True)
class Prefix:
    salt: str
    text: str  # includes the delimiter, so a change at the boundary invalidates reuse
    ids: tuple[int, ...]  # excludes it: the original tokenizer sees the delimiter again


class Prefixes:
    def __init__(self):
        self.entries: deque[Prefix] = deque(maxlen=8)

    def match(self, salt: str, text: str) -> Prefix | None:
        return max((p for p in self.entries if p.salt == salt and text.startswith(p.text)),
                   key=lambda p: len(p.text), default=None)

    def remember(self, salt: str, text: str, ids: list[int]) -> None:
        cut = text.rfind(START)
        if not 0 < cut <= 1_048_576 or not 1 <= len(ids) <= 204800 or text.count(START) != ids.count(START_ID):
            return
        index = next(i for i in range(len(ids) - 1, -1, -1) if ids[i] == START_ID)
        prefix = Prefix(salt, text[:cut + len(START)], tuple(ids[:index]))
        if prefix not in self.entries:
            self.entries.append(prefix)


def _patch(module, marker: Path | None = None):
    cls = module.BaseRenderer
    original_init, original_chat = cls.__init__, cls.render_chat_async

    @wraps(original_chat)
    async def render(self, conversations, chat_params, *args, **kwargs):
        if marker is not None and not marker.is_file():
            return await original_chat(self, conversations, chat_params, *args, **kwargs)
        salt = (kwargs.get('prompt_extras') or {}).get('cache_salt')
        if (not isinstance(salt, str) or not 0 < len(salt) <= 256 or len(conversations) != 1
                or chat_params.chat_template_kwargs.get('tools')
                or any(m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str)
                       or m.get('tool_calls') for m in conversations[0])):
            salt = None
        token = _scope.set(salt)
        try:
            return await original_chat(self, conversations, chat_params, *args, **kwargs)
        finally:
            _scope.reset(token)

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not self.tokenizer or not self.tokenizer.is_fast or self.tokenizer.get_vocab().get(START) != START_ID:
            return
        cache = Prefixes()
        encode = self._tokenize_prompt_async

        async def tokenize(prompt, params):
            salt = _scope.get()
            if (not salt or set(prompt) != {'prompt'} or params.add_special_tokens or params.return_token_offsets
                    or params.truncate_prompt_tokens is not None or params.needs_detokenization):
                return await encode(prompt, params)
            text = prompt['prompt']
            hit = cache.match(salt, text)
            if hit is None:
                out = await encode(prompt, params)
            else:
                suffix = text[len(hit.text) - len(START):]
                out = await encode({'prompt': suffix}, params)
                tail = out['prompt_token_ids']
                if not tail or tail[0] != START_ID:
                    return await encode(prompt, params)
                out = dict(out, prompt=text, prompt_token_ids=[*hit.ids, *tail])
            ids = out['prompt_token_ids']
            if params.max_input_tokens is not None and len(ids) > params.max_input_tokens:
                return await encode(prompt, params) if hit else out
            cache.remember(salt, text, ids)
            if marker is not None:
                digest = sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
                print('[Muse session tokens] ' + json.dumps(dict(rows=len(ids), digest=digest,
                      reused=len(hit.ids) if hit else 0)), flush=True)
            return out

        self._tokenize_prompt_async = tokenize

    cls.render_chat_async, cls.__init__ = render, init


def install():
    from register_muse_glimmer_310p import on_module_imported

    if sha256(Path('/models/muse/tokenizer.json').read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError('session token reuse requires the validated Muse tokenizer')
    marker = Path('/tmp/muse-session-tokens')
    on_module_imported('vllm.renderers.base', lambda module: _patch(module, marker))
