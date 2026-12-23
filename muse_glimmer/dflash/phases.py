"""Optional isolated TP4 phase diagnostic. Never use its synchronized rows as TPS."""
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from unittest.mock import patch


MARKER = Path('/tmp/muse-decode-phases')
STEPS = 32


def _patch(module):
    from muse_glimmer.csrc.profile_plugin import Timings
    from vllm.distributed import get_tensor_model_parallel_rank
    import torch

    cls = module.NPUModelRunner310V2
    execute, finish = cls.execute_model, cls.sample_tokens
    remaining = 0
    pending = None

    @wraps(execute)
    def execute_model(self, scheduler_output, *args, **kwargs):
        nonlocal remaining, pending
        pending = None
        if scheduler_output is not None and scheduler_output.scheduled_new_reqs:
            remaining = STEPS if MARKER.is_file() else 0
        if remaining and scheduler_output is not None and self.speculator is not None:
            spec = scheduler_output.scheduled_spec_decode_tokens
            width = self.speculator.block_size
            if (len(scheduler_output.num_scheduled_tokens) == len(spec) == 1
                    and scheduler_output.total_num_scheduled_tokens == width
                    and len(next(iter(spec.values()))) == width - 1):
                stats = Timings(torch.npu.synchronize)
                result = stats.measure('execute', execute)(self, scheduler_output, *args, **kwargs)
                remaining -= 1
                pending = stats, width, STEPS - remaining
                return result
        return execute(self, scheduler_output, *args, **kwargs)

    @wraps(finish)
    def sample_tokens(self, *args, **kwargs):
        nonlocal pending
        if pending is None:
            return finish(self, *args, **kwargs)
        stats, width, index = pending
        pending = None
        draft = self.speculator
        with ExitStack() as stack:
            for owner, attr, group in (
                (self, 'sample', 'target_sample'),
                (self, 'postprocess_sampled', 'post'),
                (draft, 'propose', 'proposal_other'),
                (draft, '_replay_context_graph', 'context'),
                (draft, '_walk_selector_path_npu', 'selector'),
                (draft, '_store_sparse_draft_probs', 'store'),
            ):
                stack.enter_context(patch.object(owner, attr, stats.measure(group, getattr(owner, attr))))
            result = stats.measure('finish_other', finish)(self, *args, **kwargs)
        print('[Muse decode phase] ' + json.dumps(dict(
            rank=get_tensor_model_parallel_rank(), width=width, step=index, synchronized=True,
            calls=dict(stats.calls), ms={key: value * 1000 for key, value in stats.seconds.items()},
        )), flush=True)
        return result

    cls.execute_model, cls.sample_tokens = execute_model, sample_tokens


def install():
    from register_muse_glimmer_310p import on_module_imported
    on_module_imported('vllm_ascend._310p.worker.v2.model_runner', _patch)
