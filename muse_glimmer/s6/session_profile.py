"""Isolated R2 TP4 only: one synchronizing profile, never a latency sample."""
from functools import wraps
import json
import os
from pathlib import Path


def _patch(module):
    import torch
    from muse_glimmer.csrc.profile_plugin import _profile

    cls = module.MuseGlimmerModel
    original = cls.forward
    marker = Path('/tmp/muse-profile-session')
    done = False

    @wraps(original)
    def forward(self, input_ids, positions, *args, **kwargs):
        nonlocal done
        if (not done and 32 < positions.numel() <= 128 and positions.device.type == 'npu'
                and not torch.npu.is_current_stream_capturing() and marker.is_file()
                and int(positions.reshape(-1)[0].item()) == 13824):
            done = True
            result = _profile(self, lambda: original(self, input_ids, positions, *args, **kwargs))
            report = json.loads(Path(f'/tmp/muse-4k-{os.getpid()}.json').read_text())
            report.update(start=13824, rows=positions.numel(), synchronized=True)
            print('[Muse session profile] ' + json.dumps(report), flush=True)
            return result
        return original(self, input_ids, positions, *args, **kwargs)

    cls.forward = forward


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported('vllm.model_executor.models.muse_glimmer', _patch)
