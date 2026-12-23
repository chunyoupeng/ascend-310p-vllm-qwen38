"""Exercise the patched S6 scheduler against vLLM-shaped requests without allocating an NPU."""
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest

from muse_glimmer.s6.layout import split


class Waiting(list):
    def peek_request(self):
        return self[0]


class IsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ.get('MUSE_S6_ROOT')
        if not root:
            raise unittest.SkipTest('set MUSE_S6_ROOT to the unpatched S6 prototype root')
        path = Path('muse_glimmer/csrc/wave_schedule.py')
        patch = Path(__file__).resolve().parent / 's6/dynamic.patch'
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / path
            target.parent.mkdir(parents=True)
            shutil.copyfile(Path(root) / path, target)
            subprocess.run(['git', 'apply', '--include=' + str(path), str(patch)], cwd=work, check=True, timeout=5)
            cls.install = staticmethod(runpy.run_path(str(target))['install'])

    def scheduler(self, hosts=2, total=13824):
        limits = (6912,) * hosts
        opts = dict(muse_wave='a' * 32, wave_total=total, wave_tail=split(total, limits)[-1])
        ids = list(range(total))
        req = NS(request_id='turn', sampling_params=NS(extra_args=opts), status=NS(name='WAITING'),
                 num_prompt_tokens=total, num_tokens=total, prompt_token_ids=ids, num_computed_tokens=0,
                 num_preemptions=0, resumable=False, replay_start=0, mm_features=[], prompt_embeds=None,
                 prompt_is_token_ids=None)
        new = NS(**vars(req), req_id='turn', prefill_token_ids=ids, block_ids=[[11], [12]])

        class Scheduler:
            def schedule(self):
                self.seen.append(self.budgets())
                if self.timeout:
                    raise TimeoutError('aborted')
                return self.output

            def budgets(self):
                cfg = self.scheduler_config
                return self.max_num_scheduled_tokens, cfg.max_num_batched_tokens, cfg.long_prefill_token_threshold

        self.install(lambda name, patch: patch(NS(Scheduler=Scheduler)), 'C', limits)
        s = Scheduler()
        s.running, s.waiting = [], Waiting([req])
        s.scheduler_config = NS(max_num_seqs=1, max_num_batched_tokens=6912, long_prefill_token_threshold=6144)
        s.max_num_scheduled_tokens = 6912
        s.cache_config = NS(enable_prefix_caching=False)
        s.num_waiting_for_streaming_input = 0
        s.kv_holding_waiting, s.async_kv_waiting, s.deferred_waiting = [], [], []
        s.output = NS(num_scheduled_tokens={'turn': total}, total_num_scheduled_tokens=total,
                      scheduled_new_reqs=[new], scheduled_cached_reqs=NS(req_ids=[]))
        s.seen, s.timeout = [], False
        return s

    def test_timeout_restores_budgets_before_next_request(self):
        for hosts, total in [(2, 13824), (3, 14016)]:
            with self.subTest(hosts=hosts):
                s = self.scheduler(hosts, total)
                budgets = s.budgets()
                s.timeout = True
                with self.assertRaises(TimeoutError):
                    s.schedule()
                self.assertEqual(s.budgets(), budgets)
                s.timeout = False
                self.assertIs(s.schedule(), s.output)
                self.assertEqual(s.seen, [(total + 8, total + 8, 0)] * 2)
                self.assertEqual(s.budgets(), budgets)

    def test_cached_partial_multimodal_and_contended_turns_rejected_before_allocation(self):
        for field, value in [('enable_prefix_caching', True), ('num_computed_tokens', 128),
                             ('num_preemptions', 1), ('mm_features', ['image']), ('resumable', True),
                             ('async_kv_waiting', ['other']), ('max_num_seqs', 2), ('waiting', 'second')]:
            with self.subTest(field=field):
                s = self.scheduler()
                if field == 'waiting':
                    s.waiting.append(NS(request_id='other'))
                else:
                    owner = next(x for x in (s.cache_config, s.scheduler_config, s.waiting[0], s) if hasattr(x, field))
                    setattr(owner, field, value)
                with self.assertRaises(RuntimeError):
                    s.schedule()
                self.assertEqual(s.seen, [])

    def test_unmarked_request_keeps_normal_scheduler_and_cache(self):
        s = self.scheduler()
        s.cache_config.enable_prefix_caching = True
        s.waiting[0].sampling_params.extra_args = {}
        self.assertIs(s.schedule(), s.output)
        self.assertEqual(s.seen, [s.budgets()])

    def test_reject_stale_or_incomplete_allocation_after_scheduling(self):
        for field, value in [('num_computed_tokens', 128), ('block_ids', [[]]), ('req_id', 'other'),
                             ('prefill_token_ids', [42]), ('req_ids', ['cached'])]:
            with self.subTest(field=field):
                s = self.scheduler()
                budgets = s.budgets()
                owner = s.output.scheduled_cached_reqs if field == 'req_ids' else s.output.scheduled_new_reqs[0]
                setattr(owner, field, value)
                with self.assertRaises(RuntimeError):
                    s.schedule()
                self.assertEqual(s.budgets(), budgets)
                self.assertEqual(len(s.seen), 1)


if __name__ == '__main__':
    unittest.main()
