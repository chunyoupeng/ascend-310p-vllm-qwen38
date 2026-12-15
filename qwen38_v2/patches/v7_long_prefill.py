"""Opt-in larger prefill chunks for isolated long prompts on the v5 scheduler."""
from long_prefill_scheduler import LongPrefillScheduler as V5Scheduler
from vllm.v1.core.sched.output import SchedulerOutput


class LongPrefillScheduler(V5Scheduler):
    """Keep v5's 4096-token admission and draft checkpoints for shorter prompts."""

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        capacity = self.max_num_scheduled_tokens
        # Only lift the budget for a prompt that remains multi-chunk even at
        # full capacity. The parent then admits it exclusively, including on
        # its last chunk. A short cohort must never borrow the larger budget.
        if not self.num_waiting_for_streaming_input and len(self.running) <= 1:
            head = next(iter(self.running or self.waiting), None)
            if head is not None and head.num_prompt_tokens > capacity:
                return super().schedule(throttle_prefills=throttle_prefills)

        self.max_num_scheduled_tokens = min(4096, capacity)
        try:
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = capacity
