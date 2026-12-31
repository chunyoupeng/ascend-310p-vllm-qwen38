"""Selective loader for a *trusted local* MiniCPM-o 5.5 repository, never the MoE."""
import importlib
import json
import sys
import types
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


@lru_cache(maxsize=4)
def _model_code(root: Path):
    # Keep checkpoint-relative imports working without adding its directory to
    # sys.path (utils.py, in particular, is a very common module name).
    name = f'_minicpmo55_{abs(hash(root)):x}'
    package = types.ModuleType(name)
    package.__path__ = [str(root)]
    sys.modules.setdefault(name, package)
    return importlib.import_module(f'{name}.modeling_minicpmo')


def _index(root):
    return json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']


class Checkpoint:
    def __init__(self, model_dir, device, dtype, weights_dir=None):
        self.root = Path(model_dir).resolve(strict=True)
        self.weights = self.root if weights_dir is None else Path(weights_dir).resolve(strict=True)
        self.index = _index(self.weights)
        self.dtype = dtype
        self.device = torch.device(device)
        if dtype not in (torch.float16, torch.float32) or (
            self.device.type == 'npu' and dtype != torch.float16
        ):
            raise ValueError('Use FP16 on 310P; CPU also supports FP32')
        self.code = _model_code(self.root)

    def shell(self):
        # MiniCPMO.__init__ unconditionally instantiates the entire 35B MoE.
        # Instead, reuse only its factories and multimodal forward methods.
        cls = self.code.MiniCPMO
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        config = self.code.MiniCPMOConfig.from_pretrained(str(self.root), local_files_only=True)
        if str(config.version) != '5.5' or config.mrope_mode != 'canvas':
            raise ValueError('Expected a MiniCPM-o 5.5 canvas checkpoint')
        config._attn_implementation = 'sdpa' if self.device.type == 'cpu' else 'eager'
        model.config = config
        model.embed_dim = config.hidden_size
        model._cached_special_token_ids = None
        return model.eval()

    def embedding(self):
        key = 'llm.model.embed_tokens.weight'
        # The optional FP16 ancillary export deliberately excludes all LLM weights.
        with safe_open(self.root / _index(self.root)[key], framework='pt') as f:
            weight = f.get_tensor(key).to(self.device, self.dtype)
        return nn.Embedding.from_pretrained(weight, freeze=True)

    def load(self, prefix, module):
        groups = defaultdict(list)
        for key, shard in self.index.items():
            if key.startswith(prefix + '.'):
                groups[shard].append(key)
        state = {}
        for shard, keys in groups.items():
            with safe_open(self.weights / shard, framework='pt') as f:
                for key in keys:
                    tensor = f.get_tensor(key)
                    state[key[len(prefix) + 1:]] = tensor.to(dtype=self.dtype)
        # Preserve nonpersistent init-time buffers, e.g. FP32 rotary frequencies.
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval().requires_grad_(False).to(self.device)


def voice_path(model_dir, voice):
    # A public voice name must never be treated as a file path or URL.
    if voice not in ('en', 'zh'):
        raise ValueError("voice must be 'en' or 'zh'")
    return Path(model_dir) / 'assets' / f'ref_audio_{voice}.wav'
