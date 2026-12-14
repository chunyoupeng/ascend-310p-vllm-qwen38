"""310P MRv2 FCFS admission rule for multi-chunk prompts on a single TP group."""
from itertools import islice

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput


class LongPrefillScheduler(AsyncScheduler):
    """Keep a multi-chunk request separate from the next cohort of short prompts."""

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        limit = self.max_num_active_reqs
        active = len(self.running) + self.num_waiting_for_streaming_input
        budget = self.max_num_scheduled_tokens
        # Restrict only new admissions. Do not reorder, remove, or mutate requests;
        # the upstream scheduler still owns KV allocation, preemption and CoW.
        if any(req.num_prompt_tokens > budget for req in self.running):
            self.max_num_active_reqs = active
        else:
            for offset, req in enumerate(islice(self.waiting, max(0, limit - active))):
                if req.num_prompt_tokens > budget:
                    self.max_num_active_reqs = max(1, active + offset)
                    break
        try:
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_active_reqs = limit
