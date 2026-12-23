# SPDX-License-Identifier: Apache-2.0
"""Single-chunk diagnostic, opt in with MUSE_GLIMMER_PLUGINS.

After warmup, touch /tmp/muse-profile-4k *in the test container*, then send
one uncached >=20480-token request with 4096-row chunks. Each worker profiles
only the chunk starting at position 16384. The fixed trigger is for isolated
lab containers only. No token IDs, tensors or text are written to disk.
"""

from collections import Counter
from contextlib import ExitStack
import functools
import json
import os
from pathlib import Path
import time
from unittest.mock import patch


class Timings:
    """Exclusive elapsed wall time, including host and synchronization costs."""

    def __init__(self, sync):
        self.sync = sync
        self.seconds = Counter()
        self.calls = Counter()
        self.stack = []

    def measure(self, name, fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            self.sync()
            start = time.perf_counter()
            self.stack.append(0.0)
            try:
                return fn(*args, **kwargs)
            finally:
                self.sync()
                elapsed = time.perf_counter() - start
                self.seconds[name] += elapsed - self.stack.pop()
                self.calls[name] += 1
                if self.stack:
                    self.stack[-1] += elapsed

        return wrapped


def _profile(model, run):
    import torch
    import torch_npu
    from vllm_ascend.distributed.device_communicators.npu_communicator import (
        NPUCommunicator,
    )
    from . import ops

    stats = Timings(torch.npu.synchronize)
    with ExitStack() as stack:

        def wrap(owner, attr, label):
            fn = getattr(owner, attr)
            stack.enter_context(patch.object(owner, attr, stats.measure(label, fn)))

        wrap(torch_npu, "npu_dynamic_quant", "W8.quant")
        wrap(torch_npu, "npu_quant_matmul", "W8.matmul")
        wrap(NPUCommunicator, "all_reduce", "SHM")
        wrap(NPUCommunicator, "all_reduce_inplace", "SHM")
        wrap(ops, "attention", "attention.kernel")
        for layer in model.layers:
            att = layer.self_attn
            wrap(att, "forward", "attention.qk_gate_other")
            wrap(att.output_gate_proj, "forward", "FP16.gate_proj")
            wrap(
                att.attn,
                "forward",
                "attention.swa_other" if att.use_rope else "attention.global",
            )
            wrap(layer.mlp, "forward", "MLP.other")
            for norm in (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.pre_feedforward_layernorm,
                layer.post_feedforward_layernorm,
            ):
                wrap(norm, "forward", "RMS")
        result = stats.measure("model.other", run)()
    report = {
        "pid": os.getpid(),
        "device": torch.npu.current_device(),
        "total_ms": round(sum(stats.seconds.values()) * 1000, 3),
        "ms": {key: round(v * 1000, 3) for key, v in stats.seconds.items()},
        "calls": dict(stats.calls),
    }
    Path(f"/tmp/muse-4k-{os.getpid()}.json").write_text(json.dumps(report) + "\n")
    return result


def _patch(module):
    import torch

    cls = module.MuseGlimmerModel
    original = cls.forward
    done = False

    @functools.wraps(original)
    def forward(self, input_ids, positions, *args, **kwargs):
        nonlocal done
        if (
            not done
            and positions.numel() == 4096
            and positions.device.type == "npu"
            and not torch.npu.is_current_stream_capturing()
            and Path("/tmp/muse-profile-4k").is_file()
            and int(positions.reshape(-1)[0].item()) == 16384
        ):
            done = True
            return _profile(
                self, lambda: original(self, input_ids, positions, *args, **kwargs)
            )
        return original(self, input_ids, positions, *args, **kwargs)

    cls.forward = forward


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported("vllm.model_executor.models.muse_glimmer", _patch)
