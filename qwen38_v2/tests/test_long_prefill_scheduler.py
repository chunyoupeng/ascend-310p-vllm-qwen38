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
        return self.max_num_active_reqs


with patch.dict(sys.modules, {
    "vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=FakeScheduler),
    "vllm.v1.core.sched.output": SimpleNamespace(SchedulerOutput=int),
}):
    Scheduler = runpy.run_path(str(Path(__file__).parents[1] / "patches/long_prefill_scheduler.py"))["LongPrefillScheduler"]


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

    def test_paused_slots_and_restore_after_error(self):
        self.engine.num_waiting_for_streaming_input = 1
        self.engine.running = [self.large]
        self.engine.waiting = [self.small]
        self.assertEqual(self.engine.schedule(), 2)
        with self.assertRaisesRegex(RuntimeError, "planner error"):
            self.engine.schedule(throttle_prefills=True)
        self.assertEqual(self.engine.max_num_active_reqs, 16)
