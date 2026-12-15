"""Exercise the 310P admission cap without installing vLLM."""
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class FakeScheduler:
    def schedule(self, throttle_prefills=False):
        if throttle_prefills:
            raise RuntimeError("planner error")
        self.observed_budget = self.max_num_scheduled_tokens
        return self.max_num_active_reqs


with patch.dict(sys.modules, {
    "vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=FakeScheduler),
    "vllm.v1.core.sched.output": SimpleNamespace(SchedulerOutput=int),
}):
    patches = Path(__file__).parents[1] / "patches"
    Scheduler = runpy.run_path(str(patches / "long_prefill_scheduler.py"))["LongPrefillScheduler"]
    with patch.dict(sys.modules, {"long_prefill_scheduler": SimpleNamespace(LongPrefillScheduler=Scheduler)}):
        V7 = runpy.run_path(str(patches / "v7_long_prefill.py"))["LongPrefillScheduler"]


class TestLongPrefill(unittest.TestCase):
    def setUp(self):
        self.engine = Scheduler()
        self.engine.max_num_scheduled_tokens = 4096
        self.engine.max_num_active_reqs = 16
        self.engine.num_waiting_for_streaming_input = 0
        self.small = SimpleNamespace(num_prompt_tokens=4096)
        self.large = SimpleNamespace(num_prompt_tokens=4097)

    def test_fcfs_and_slots(self):
        for active, queued, cap in [
            ([], [self.small] * 17, 16),
            ([], [self.large, self.small], 1),
            ([self.large], [self.small], 1),
            ([self.small], [self.large, self.small], 1),
            ([self.small], [self.small, self.large, self.small], 2),
        ]:
            with self.subTest(active=active, queued=queued):
                self.engine.running = list(active)
                self.engine.waiting = list(queued)
                self.assertEqual(self.engine.schedule(), cap)
                self.assertEqual(self.engine.max_num_active_reqs, 16)
                self.assertEqual(self.engine.running, active)
                self.assertEqual(self.engine.waiting, queued)

    def test_v7_exclusive_large_budget(self):
        engine = V7()
        engine.max_num_active_reqs = 16
        engine.max_num_scheduled_tokens = 8192
        for active, waiting, paused, cap, budget in [
            ([], [4096, 4096], 0, 16, 4096),
            ([], [4097, 300], 0, 1, 4096),
            ([6656], [20000], 0, 1, 4096),
            ([], [8192, 100], 0, 1, 4096),
            ([], [8193, 100], 0, 1, 8192),
            ([20000], [30000], 0, 1, 8192),
            ([300], [30000], 0, 1, 4096),
            ([], [300, 30000], 0, 1, 4096),
            ([], [30000], 1, 1, 4096),
        ]:
            with self.subTest(active=active, waiting=waiting, paused=paused):
                engine.running = [SimpleNamespace(num_prompt_tokens=n) for n in active]
                engine.waiting = [SimpleNamespace(num_prompt_tokens=n) for n in waiting]
                engine.num_waiting_for_streaming_input = paused
                self.assertEqual(engine.schedule(), cap)
                self.assertEqual(engine.observed_budget, budget)
                with self.assertRaisesRegex(RuntimeError, "planner error"):
                    engine.schedule(throttle_prefills=True)
                self.assertEqual(engine.max_num_active_reqs, 16)
                self.assertEqual(engine.max_num_scheduled_tokens, 8192)

    def test_paused_slots_and_restore_after_error(self):
        self.engine.num_waiting_for_streaming_input = 1
        self.engine.running = [self.large]
        self.engine.waiting = [self.small]
        self.assertEqual(self.engine.schedule(), 2)
        with self.assertRaisesRegex(RuntimeError, "planner error"):
            self.engine.schedule(throttle_prefills=True)
        self.assertEqual(self.engine.max_num_active_reqs, 16)
