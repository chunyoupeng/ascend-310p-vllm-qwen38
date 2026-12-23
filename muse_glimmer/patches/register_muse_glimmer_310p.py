# SPDX-License-Identifier: Apache-2.0
"""Lazy Muse Glimmer integration for vllm-ascend:v0.34.0rc1-310p (62d4bc3).

The image already registers both architectures and both parser names. Keep
those registrations (including the registry subprocess and parser lazy import
paths), and change only the named modules below. No files in site-packages or
/vllm-workspace are modified.
"""

from __future__ import annotations

import importlib
import os
import sys
from importlib.machinery import PathFinder
from importlib.util import spec_from_file_location
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_CONFIGS = "vllm.transformers_utils.configs"
_TYPES = {
    "muse_glimmer": "MuseGlimmerConfig",
    "muse_glimmer_vision": "MuseGlimmerVisionConfig",
    "muse_glimmer_text": "MuseGlimmerTextConfig",
    "muse_glimmer_assistant": "MuseGlimmerAssistantConfig",
}
_OVERLAYS = {
    f"{_CONFIGS}.muse_glimmer": "configs/muse_glimmer.py",
    "vllm.transformers_utils.processors.muse_glimmer": "processors/muse_glimmer.py",
    "vllm.reasoning.muse_glimmer_reasoning_parser": "muse_glimmer_reasoning_parser.py",
    "vllm.tool_parsers.muse_glimmer_tool_parser": "muse_glimmer_tool_parser.py",
}


class _Loader:
    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, key):
        return getattr(self.loader, key)

    def exec_module(self, module):
        self.loader.exec_module(module)
        for callback in _finder.callbacks.pop(module.__name__, ()):
            callback(module)


class _Finder:
    def __init__(self):
        self.callbacks = {}

    def find_spec(self, fullname, path, target=None):
        overlay = _OVERLAYS.get(fullname)
        if overlay:
            spec = spec_from_file_location(fullname, _ROOT / overlay)
        elif fullname in self.callbacks:
            spec = PathFinder.find_spec(fullname, path, target)
        else:
            return None
        if spec and spec.loader and fullname in self.callbacks:
            spec.loader = _Loader(spec.loader)
        return spec


_finder = _Finder()


def on_module_imported(fullname, callback):
    """Run a plugin callback after the requested module is ready, in order."""
    if fullname in sys.modules:
        callback(sys.modules[fullname])
    else:
        _finder.callbacks.setdefault(fullname, []).append(callback)


def _export_configs(module):
    for name in _TYPES.values():
        module._CLASS_TO_MODULE[name] = f"{_CONFIGS}.muse_glimmer"
        if name not in module.__all__:
            module.__all__.append(name)


def _install_model(module):
    from muse_glimmer_310p import patch_model

    patch_model(module)


def _install_prompt_logprobs(module):
    from muse_prompt_logprobs import patch

    patch(module)


def install():
    if _finder in sys.meta_path:
        return
    sys.meta_path.insert(0, _finder)
    on_module_imported(_CONFIGS, _export_configs)
    on_module_imported(
        "vllm.transformers_utils.config", lambda m: m._CONFIG_REGISTRY.update(_TYPES)
    )
    on_module_imported("vllm.model_executor.models.muse_glimmer", _install_model)
    on_module_imported(
        "vllm.v1.worker.gpu.sample.prompt_logprob", _install_prompt_logprobs
    )
    names = os.getenv("MUSE_GLIMMER_PLUGINS", "").split(",")
    for name in dict.fromkeys(n.strip() for n in names if n.strip()):
        importlib.import_module(name).install()
