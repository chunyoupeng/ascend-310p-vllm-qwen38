import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from muse_glimmer.dflash import phases


@unittest.skipUnless(os.environ.get('MUSE_S6_ROOT'), 'requires isolated S6 sources')
class PhaseTests(unittest.TestCase):
    def test_diagnostic_is_bounded_and_only_profiles_full_steps(self):
        source = Path(os.environ['MUSE_S6_ROOT']) / 'muse_glimmer/csrc/profile_plugin.py'
        spec = importlib.util.spec_from_file_location('profile_plugin', source)
        profile = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(profile)
        sync = Mock()
        modules = {'muse_glimmer.csrc.profile_plugin': profile,
                   'vllm.distributed': SimpleNamespace(get_tensor_model_parallel_rank=lambda: 1),
                   'torch': SimpleNamespace(npu=SimpleNamespace(synchronize=sync))}

        class Runner:
            def execute_model(self, scheduler_output):
                return scheduler_output.total_num_scheduled_tokens

            def sample_tokens(self):
                self.sample()
                self.postprocess_sampled()
                return self.speculator.propose()

        runner = Runner()
        runner.sample, runner.postprocess_sampled = Mock(), Mock()
        draft = runner.speculator = SimpleNamespace(block_size=4, _replay_context_graph=Mock(),
                                                   _walk_selector_path_npu=Mock(), _store_sparse_draft_probs=Mock())
        def propose():
            draft._replay_context_graph()
            draft._walk_selector_path_npu()
            draft._store_sparse_draft_probs()
            return [1, 2, 3]
        draft.propose = propose

        def step(n, *, fresh=False):
            request = SimpleNamespace(scheduled_new_reqs=[1] if fresh else [], total_num_scheduled_tokens=n,
                                      num_scheduled_tokens={'a': n},
                                      scheduled_spec_decode_tokens={} if fresh else {'a': list(range(n - 1))})
            self.assertEqual(runner.execute_model(request), n)
            self.assertEqual(runner.sample_tokens(), [1, 2, 3])
            self.assertIs(draft.propose, propose)

        with patch.dict(sys.modules, modules), patch.object(phases, 'MARKER') as marker, \
                patch('builtins.print') as logged:
            phases._patch(SimpleNamespace(NPUModelRunner310V2=Runner))
            marker.is_file.return_value = False
            step(4096, fresh=True)
            step(4)
            marker.is_file.return_value = True
            step(4096, fresh=True)
            step(2)
            sync.assert_not_called()
            for _ in range(phases.STEPS):
                step(4)
            calls = sync.call_count
            self.assertGreater(calls, 0)
            step(4)
            self.assertEqual(sync.call_count, calls)
            self.assertEqual(logged.call_count, phases.STEPS)
            last = json.loads(logged.call_args.args[0].split('] ', 1)[1])
            self.assertEqual((last['rank'], last['width'], last['step']), (1, 4, phases.STEPS))
            self.assertEqual(last['calls'], dict(execute=1, target_sample=1, post=1, context=1,
                                                selector=1, store=1, proposal_other=1, finish_other=1))
