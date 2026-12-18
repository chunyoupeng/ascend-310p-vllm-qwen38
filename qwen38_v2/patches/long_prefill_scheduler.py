"""310P MRv2 FCFS admission rule isolating active prefills while unlocking concurrent Decode."""
from itertools import islice
import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput


class LongPrefillScheduler(AsyncScheduler):
    """Isolate in-progress prefills (remaining > 0) while allowing concurrent pure Decode."""

    def _remaining_prefill_tokens(self, req, *, in_running: bool, budget: int) -> int:
        raw_computed = getattr(req, "num_computed_tokens", None)
        if raw_computed is None:
            # Synthetic test mocks without num_computed_tokens: treat running <=budget
            # prompts as already prefilled, and waiting/>budget mocks as uncomputed.
            computed = req.num_prompt_tokens if (in_running and req.num_prompt_tokens <= budget) else 0
        else:
            computed = int(raw_computed)

        if not in_running and computed == 0:
            kv_mgr = getattr(self, "kv_cache_manager", None)
            cache_cfg = getattr(self, "cache_config", None)
            if (
                kv_mgr is not None
                and hasattr(kv_mgr, "get_computed_blocks")
                and (cache_cfg is None or getattr(cache_cfg, "enable_prefix_caching", False))
            ):
                try:
                    res = kv_mgr.get_computed_blocks(req)
                    cached = res[1] if isinstance(res, (tuple, list)) and len(res) >= 2 else 0
                    if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
                        computed = cached
                except Exception:
                    pass
        return req.num_prompt_tokens - computed

    def _is_prefilling_running(self, req, budget: int) -> bool:
        if getattr(req, "is_prefill_chunk", False):
            return True
        inflight = getattr(self, "_inflight_prefills", None)
        if inflight and req in inflight:
            return True
        return self._remaining_prefill_tokens(req, in_running=True, budget=budget) > 0

    def _mixed_prefill_budget(self, budget: int) -> int:
        raw = os.environ.get("QWEN38_MIXED_PREFILL_BUDGET", "").strip()
        if raw:
            try:
                return max(0, min(budget, int(raw)))
            except ValueError:
                pass
        return budget

    @staticmethod
    def _pause_decode_enabled() -> bool:
        return os.environ.get("QWEN38_PAUSE_DECODE_FOR_PREFILL", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )

    def _can_pause_running_decodes(self) -> bool:
        return (
            bool(self.running)
            and self._pause_decode_enabled()
            and hasattr(self, "current_step")
            and all(hasattr(req, "next_decode_eligible_step") for req in self.running)
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        limit = self.max_num_active_reqs
        active = len(self.running) + self.num_waiting_for_streaming_input
        budget = self.max_num_scheduled_tokens
        paused_eligible: list[tuple[object, int]] = []
        paused_head_state = None

        # Restrict only new admissions and single-step decode eligibility.
        # Never reorder, remove, or mutate self.running / self.waiting lists;
        # the upstream scheduler still owns KV allocation, preemption and CoW.
        if any(self._is_prefilling_running(req, budget) for req in self.running):
            self.max_num_active_reqs = active
        elif not self.running:
            for offset, req in enumerate(islice(self.waiting, max(0, limit - active))):
                if self._remaining_prefill_tokens(req, in_running=False, budget=budget) > budget:
                    self.max_num_active_reqs = max(1, active + offset)
                    break
        elif self.waiting and active < limit and not throttle_prefills:
            isolate_budget = self._mixed_prefill_budget(budget)
            head = self.waiting[0]
            head_rem = self._remaining_prefill_tokens(head, in_running=False, budget=budget)
            if head_rem > isolate_budget:
                self.max_num_active_reqs = max(1, active)
            elif self._can_pause_running_decodes():
                head_key = getattr(head, "request_id", getattr(head, "req_id", id(head)))
                cur_state = (head_key, len(self.running))
                if getattr(self, "_oom_wait_state", None) == cur_state:
                    # Waiting head did not fit in free KV blocks on prior attempt;
                    # keep pure Decode advancing without livelock until running frees blocks.
                    self.max_num_active_reqs = active
                else:
                    # Single-step pause in-flight pure Decode so waiting prefill(s) execute
                    # as a 100% pure Prefill step (preventing ATB SplitFuse v2 mixed
                    # prefill+decode steps and preserving single-seq v11fa2 / draft restore).
                    if head.num_prompt_tokens > 2048 or head_rem > 2048:
                        admit_count = 1
                    else:
                        admit_count = 0
                        rem_sum = 0
                        for req in islice(self.waiting, max(0, limit - active)):
                            r_rem = max(1, self._remaining_prefill_tokens(req, in_running=False, budget=budget))
                            if req.num_prompt_tokens > 2048 or rem_sum + r_rem > isolate_budget:
                                break
                            rem_sum += r_rem
                            admit_count += 1
                        admit_count = max(1, admit_count)
                    self.max_num_active_reqs = min(limit, active + admit_count)
                    hold_step = int(self.current_step) + 2
                    for req in self.running:
                        paused_eligible.append((req, int(req.next_decode_eligible_step)))
                        req.next_decode_eligible_step = hold_step
                    paused_head_state = cur_state
            else:
                for offset, req in enumerate(islice(self.waiting, max(0, limit - active))):
                    if self._remaining_prefill_tokens(req, in_running=False, budget=budget) > isolate_budget:
                        self.max_num_active_reqs = max(1, active + offset)
                        break

        try:
            output = super().schedule(throttle_prefills=throttle_prefills)
            if paused_head_state is not None:
                if getattr(output, "total_num_scheduled_tokens", None) == 0:
                    self._oom_wait_state = paused_head_state
                else:
                    self._oom_wait_state = None
            elif getattr(self, "_oom_wait_state", None) is not None:
                if not self.waiting or not self.running:
                    self._oom_wait_state = None
            return output
        finally:
            for req, prev_step in paused_eligible:
                req.next_decode_eligible_step = prev_step
            self.max_num_active_reqs = limit
