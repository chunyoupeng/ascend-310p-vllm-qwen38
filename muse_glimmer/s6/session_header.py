"""Optional R2 Glimmer-only lab plugin; do not enable on other tokenizers."""
from functools import wraps
from hashlib import sha256
from pathlib import Path

from .session_tokens import START_ID, TOKENIZER_SHA256


def _patch(module):
    cls = module.MuseGlimmerReasoningParser
    original = cls.is_reasoning_end

    @wraps(original)
    def is_reasoning_end(self, input_ids):
        # _current_assistant_turn discards everything up to the final header.
        # Keep the original parser and all streaming / tool logic intact.
        if (self._glimmer_compat and isinstance(input_ids, list) and len(input_ids) > 2
                and input_ids[-2] == START_ID and input_ids[-1] == self.vocab.get('assistant')
                and self.model_tokenizer.decode(input_ids[-2:]) == '<|start|>assistant'):
            return original(self, input_ids[-2:])
        return original(self, input_ids)

    cls.is_reasoning_end = is_reasoning_end


def install():
    from register_muse_glimmer_310p import on_module_imported

    if sha256(Path('/models/muse/tokenizer.json').read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError('session header requires the validated Muse tokenizer')
    on_module_imported('vllm.reasoning.muse_glimmer_reasoning_parser', _patch)
