"""Apply the C2 trace delta in isolation; no NPU timing claims."""
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from muse_glimmer.test_s6_isolation import Waiting


@unittest.skipUnless(os.getenv('MUSE_S6_ROOT'), 'requires the unmodified S6 prototype')
class DirectChunk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(os.environ['MUSE_S6_ROOT']) / 'muse_glimmer/csrc'
        patches = Path(__file__).resolve().parent / 's6'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'muse_glimmer/csrc'
            root.mkdir(parents=True)
            for name in ('wave_runtime.py', 'wave_schedule.py'):
                shutil.copyfile(src / name, root / name)
            for name in ('dynamic', 'chunk_trace'):
                subprocess.run(['git', 'apply', '--include=muse_glimmer/csrc/wave_*.py',
                                str(patches / (name + '.patch'))], cwd=tmp, check=True, timeout=5)
            cls.schedule = runpy.run_path(str(root / 'wave_schedule.py'))
            cls.runtime = runpy.run_path(str(root / 'wave_runtime.py'), run_name='muse_glimmer.csrc.wave_runtime')

    def test_step_override_restored_even_after_cancellation(self):
        class Scheduler:
            def schedule(self):
                if self.abort:
                    raise TimeoutError
                return self.max_num_scheduled_tokens

        self.schedule['install'](lambda _, f: f(NS(Scheduler=Scheduler)), 'C', (6912,) * 3)
        s = Scheduler()
        turn = NS(num_computed_tokens=0, num_prompt_tokens=14000, mm_features=[],
                  sampling_params=NS(extra_args={'muse_chunk_cap': 3584}))
        s.running, s.waiting = [], Waiting([turn])
        s.max_num_scheduled_tokens, s.abort = 6912, True
        s.scheduler_config, s.cache_config = NS(max_num_seqs=1), NS(enable_prefix_caching=False)
        with self.assertRaises(TimeoutError):
            s.schedule()
        self.assertEqual(s.max_num_scheduled_tokens, 6912)
        s.abort = False
        self.assertEqual(s.schedule(), 3584)
        s.running.append(s.waiting.pop())
        turn.num_computed_tokens = 3584
        self.assertEqual(s.schedule(), 3584)
        turn.num_computed_tokens = 14000
        self.assertEqual(s.schedule(), 6912)

    def test_sync_only_for_traced_prefill(self):
        class Runner:
            def execute_model(self, output):
                return output

        sync = Mock()
        imports = {'muse_glimmer.csrc.wave_schedule': NS(partition=self.schedule['partition']),
                   'muse_glimmer.csrc.wave_wire': NS(WaveWire=None),
                   'torch': NS(npu=NS(synchronize=sync)),
                   'vllm.distributed': NS(get_tensor_model_parallel_rank=lambda: 0)}
        with patch.dict(sys.modules, imports):
            self.runtime['_patch_runner'](NS(NPUModelRunner310V2=Runner), 'C', (6912,) * 3, None, None, None)
            runner = Runner()
            for enabled in (True, False):
                sync.reset_mock()
                req = NS(req_id='x', num_computed_tokens=0, prompt_token_ids=range(14000),
                         sampling_params=NS(extra_args={'muse_chunk_trace': int(enabled)}))
                with redirect_stdout(io.StringIO()) as captured:
                    for start, count in ((0, 6912), (6912, 6912), (13824, 176), (14000, 8)):
                        output = NS(scheduled_new_reqs=[] if start else [req], num_scheduled_tokens={'x': count},
                                    scheduled_cached_reqs=NS(num_computed_tokens=[start]))
                        self.assertIs(runner.execute_model(output), output)
                rows = [json.loads(s.removeprefix('[Muse chunk] ')) for s in captured.getvalue().splitlines()]
                self.assertEqual([r['rows'] for r in rows], [6912, 6912, 176] if enabled else [])
                self.assertEqual(sync.call_count, 6 if enabled else 0)
