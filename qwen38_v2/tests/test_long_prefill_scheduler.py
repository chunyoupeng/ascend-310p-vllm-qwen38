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

    def test_remaining_prefill_isolates_tail_chunks_and_unlocks_pure_decode(self):
        short_wait = SimpleNamespace(num_prompt_tokens=1800, num_computed_tokens=0)
        cold_long_wait = SimpleNamespace(num_prompt_tokens=20000, num_computed_tokens=0)

        # Every unfinished prefill chunk (including <4096 tail chunks 3616 and 32) stays isolated.
        for computed in (0, 4096, 16384, 19968, 19999):
            running_prefill = SimpleNamespace(num_prompt_tokens=20000, num_computed_tokens=computed)
            self.engine.running = [running_prefill]
            self.engine.waiting = [short_wait] * 4
            self.assertEqual(self.engine.schedule(), 1, f"computed={computed}")

        # Even a short partially-prefilled running request isolates until remaining == 0.
        partial_short = SimpleNamespace(num_prompt_tokens=1800, num_computed_tokens=512)
        self.engine.running = [partial_short]
        self.engine.waiting = [short_wait]
        self.assertEqual(self.engine.schedule(), 1)

        # Once num_computed_tokens >= num_prompt_tokens (pure Decode), concurrent requests unlock!
        for computed in (20000, 20008, 30500):
            pure_decode = SimpleNamespace(num_prompt_tokens=20000, num_computed_tokens=computed)
            self.engine.running = [pure_decode]
            self.engine.waiting = [short_wait] * 4
            self.assertEqual(self.engine.schedule(), 16, f"computed={computed}")

        # Multi-chunk cold prefill in waiting still will not mix into in-flight pure Decode.
        pure_decode = SimpleNamespace(num_prompt_tokens=20000, num_computed_tokens=20050)
        self.engine.running = [pure_decode]
        self.engine.waiting = [cold_long_wait, short_wait]
        self.assertEqual(self.engine.schedule(), 1)

        # Ahead-of-line short requests before a cold multi-chunk request can join pure Decode.
        self.engine.running = [pure_decode]
        self.engine.waiting = [short_wait, short_wait, cold_long_wait]
        self.assertEqual(self.engine.schedule(), 3)

    def test_warm_prefix_cache_followup_unlocks_concurrent_decode(self):
        pure_decode_30k = SimpleNamespace(req_id="r1", num_prompt_tokens=30000, num_computed_tokens=30120)
        warm_followup_30k = SimpleNamespace(req_id="r2", num_prompt_tokens=30000, num_computed_tokens=0)
        cold_30k = SimpleNamespace(req_id="r3", num_prompt_tokens=30000, num_computed_tokens=0)

        cache_hits = {"r2": 27600, "r3": 0}
        self.engine.cache_config = SimpleNamespace(enable_prefix_caching=True)
        # vLLM v0.34.0rc1-310p KVCacheManager.get_computed_blocks returns a 3-tuple:
        # (blocks, num_new_computed_tokens, shared_prefix_boundary)
        for tuple_mode in ("vllm_3tuple", "legacy_2tuple"):
            if tuple_mode == "vllm_3tuple":
                self.engine.kv_cache_manager = SimpleNamespace(
                    get_computed_blocks=lambda req: ([], cache_hits.get(getattr(req, "req_id", ""), 0), 0)
                )
            else:
                self.engine.kv_cache_manager = SimpleNamespace(
                    get_computed_blocks=lambda req: (None, cache_hits.get(getattr(req, "req_id", ""), 0))
                )

            # Warm 30K follow-up only needs 2400 tokens (<= 4096) -> unlocked alongside pure Decode!
            self.engine.running = [pure_decode_30k]
            self.engine.waiting = [warm_followup_30k]
            self.assertEqual(self.engine.schedule(), 16, tuple_mode)

            # Cold 30K needs 30000 tokens (> 4096) -> blocked from mixing into active Decode step.
            self.engine.running = [pure_decode_30k]
            self.engine.waiting = [warm_followup_30k, cold_30k]
            self.assertEqual(self.engine.schedule(), 2, tuple_mode)

        # Optional strict mixed-prefill cap (e.g. QWEN38_MIXED_PREFILL_BUDGET=2048).
        with patch.dict("os.environ", {"QWEN38_MIXED_PREFILL_BUDGET": "2048"}):
            self.engine.running = [pure_decode_30k]
            self.engine.waiting = [warm_followup_30k]
            self.assertEqual(self.engine.schedule(), 1)
            short_2k = SimpleNamespace(req_id="r4", num_prompt_tokens=2048, num_computed_tokens=0)
            self.engine.waiting = [short_2k]
            self.assertEqual(self.engine.schedule(), 16)

    def test_async_scheduler_single_step_decode_pause_prevents_mixed_steps_and_oom_livelock(self):
        class SimAsyncBase:
            def __init__(self):
                self.max_num_scheduled_tokens = 4096
                self.max_num_active_reqs = 16
                self.num_waiting_for_streaming_input = 0
                self.current_step = 10
                self.running = []
                self.waiting = []
                self._inflight_prefills = set()
                self.oom_ids = set()
                self.cache_hits = {}
                self.cache_config = SimpleNamespace(enable_prefix_caching=True)
                self.kv_cache_manager = SimpleNamespace(
                    get_computed_blocks=lambda r: ([], self.cache_hits.get(r.request_id, 0), 0)
                )

            def schedule(self, throttle_prefills=False):
                budget = self.max_num_scheduled_tokens
                sched = {}
                modes = set()
                for req in self.running:
                    if req.num_computed_tokens >= req.num_prompt_tokens and self.current_step < req.next_decode_eligible_step:
                        continue
                    if req.num_computed_tokens < req.num_prompt_tokens:
                        take = min(budget, req.num_prompt_tokens - req.num_computed_tokens)
                        if take <= 0:
                            continue
                        req.num_computed_tokens += take
                        req.is_prefill_chunk = req.num_computed_tokens < req.num_prompt_tokens
                        sched[req.request_id] = take
                        budget -= take
                        modes.add("prefill")
                    else:
                        if budget < 8:
                            break
                        req.num_computed_tokens += 8
                        sched[req.request_id] = 8
                        budget -= 8
                        modes.add("decode")

                if not throttle_prefills:
                    while self.waiting and budget > 0 and len(self.running) + self.num_waiting_for_streaming_input < self.max_num_active_reqs:
                        w = self.waiting[0]
                        if w.request_id in self.oom_ids:
                            break
                        hit = self.cache_hits.get(w.request_id, 0)
                        if w.num_computed_tokens == 0 and hit > 0:
                            w.num_computed_tokens = hit
                        rem = w.num_prompt_tokens - w.num_computed_tokens
                        take = min(budget, rem)
                        if take <= 0:
                            break
                        self.waiting.pop(0)
                        w.num_computed_tokens += take
                        w.is_prefill_chunk = w.num_computed_tokens < w.num_prompt_tokens
                        self.running.append(w)
                        sched[w.request_id] = take
                        budget -= take
                        modes.add("prefill")

                self.current_step += 1
                # Redline assertion: NEVER mix prefill and decode in the same forward step!
                assert modes != {"prefill", "decode"}, f"Mixed prefill+decode scheduled: {sched}"
                return SimpleNamespace(
                    num_scheduled_tokens=sched,
                    total_num_scheduled_tokens=sum(sched.values()),
                    modes=modes,
                )

        with patch.dict(sys.modules, {
            "vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=SimAsyncBase),
            "vllm.v1.core.sched.output": SimpleNamespace(SchedulerOutput=object),
        }):
            AsyncLPS = runpy.run_path(str(patches / "long_prefill_scheduler.py"))["LongPrefillScheduler"]

        eng = AsyncLPS()
        mk = lambda rid, prompt: SimpleNamespace(
            request_id=rid, num_prompt_tokens=prompt, num_computed_tokens=0,
            is_prefill_chunk=False, next_decode_eligible_step=0,
        )
        long20k = mk("long20k", 20000)
        sup = [mk(f"s{i}", 1150) for i in range(4)]
        for i in range(4):
            eng.cache_hits[f"s{i}"] = 1080  # 70 uncached tokens each
        eng.waiting = [long20k]

        # Step 1: admit 20K cold prefill exclusively; 4 support requests arrive mid-prefill.
        out1 = eng.schedule()
        self.assertEqual(out1.num_scheduled_tokens, {"long20k": 4096})
        eng.waiting.extend(sup)

        # Steps 2..5: remaining chunks of 20K prefill (including 3616 tail) stay strictly isolated!
        for expected_chunk in (4096, 4096, 4096, 3616):
            out = eng.schedule()
            self.assertEqual(out.num_scheduled_tokens, {"long20k": expected_chunk})
            self.assertEqual(len(eng.waiting), 4)

        # Step 6: long20k is now in pure Decode (20000/20000); single-step pause runs 4 short prefills PURELY!
        out_p = eng.schedule()
        self.assertEqual(out_p.modes, {"prefill"})
        self.assertEqual(out_p.num_scheduled_tokens, {f"s{i}": 70 for i in range(4)})
        self.assertEqual(long20k.next_decode_eligible_step, 0)

        # Step 7: long20k + all 4 support requests run concurrently in 100% pure Decode (B=5)!
        out_d = eng.schedule()
        self.assertEqual(out_d.modes, {"decode"})
        self.assertEqual(out_d.num_scheduled_tokens, {"long20k": 8, "s0": 8, "s1": 8, "s2": 8, "s3": 8})

        # Step 8: warm 30K Agent turn (cached=27600, rem=2400) arrives -> runs as isolated B=1 pure Prefill!
        agent30k = mk("agent30k", 30000)
        eng.cache_hits["agent30k"] = 27600
        extra_short = mk("s_extra", 1000)
        eng.waiting = [agent30k, extra_short]
        out_ag = eng.schedule()
        self.assertEqual(out_ag.modes, {"prefill"})
        self.assertEqual(out_ag.num_scheduled_tokens, {"agent30k": 2400})

        # Step 9: OOM livelock guard — if head waiting request hits KV OOM, next step resumes pure Decode!
        oom_req = mk("oom_req", 3000)
        eng.oom_ids.add("oom_req")
        eng.waiting = [oom_req]
        out_oom = eng.schedule()
        self.assertEqual(out_oom.total_num_scheduled_tokens, 0)
        out_resume = eng.schedule()
        self.assertEqual(out_resume.modes, {"decode"})
        self.assertEqual(len(out_resume.num_scheduled_tokens), 6)
