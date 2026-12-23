"""Opt-in lab-only rank-0 wall time for Muse image embedding; no model changes."""
from __future__ import annotations

import json
import os
from functools import wraps
from time import perf_counter, time_ns


def _patch(module):
    cls = module.MuseGlimmerForCausalLM
    original = cls.embed_multimodal
    if getattr(original, '_muse_vit_timer', False):
        return

    @wraps(original)
    def embed(self, **kwargs):
        if kwargs.get('pixel_values') is None:
            return original(self, **kwargs)
        from vllm.distributed import get_tensor_model_parallel_rank
        if get_tensor_model_parallel_rank() != 0:
            return original(self, **kwargs)
        import torch
        torch.npu.synchronize()
        start = perf_counter()
        result = original(self, **kwargs)
        torch.npu.synchronize()
        elapsed = perf_counter() - start
        print('[Muse ViT timing] ' + json.dumps(dict(
            rank=0, role=os.getenv('MUSE_WAVE_ROLE'), end_ns=time_ns(), elapsed_s=elapsed,
            shapes=[list(x.shape) for x in result], video='pixel_values_videos' in kwargs,
        )), flush=True)
        return result

    embed._muse_vit_timer = True
    cls.embed_multimodal = embed


def install():
    from register_muse_glimmer_310p import on_module_imported
    on_module_imported('vllm.model_executor.models.muse_glimmer', _patch)
