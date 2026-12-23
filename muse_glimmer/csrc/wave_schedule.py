# SPDX-License-Identifier: Apache-2.0
"""Lab-only single-request wave admission. No vLLM imports or worker changes.

Each host receives the entire prompt through its own right boundary. Keep
vLLM in charge of token accounting and KV allocation. The paired runner must
partition *before* staging a batch in its (unchanged) local workspace.
"""
from __future__ import annotations

import re
from functools import wraps


def _check_config(role, rows):
    if (role not in ('A', 'B', 'C') or len(rows) != 3
            or any(type(x) is not int for x in rows)
            or any(not 2048 <= x <= 8192 or x % 128 for x in rows[:2])
            or not 3072 <= rows[2] <= 8192):
        raise ValueError('invalid Muse wave role or partition bounds')


def partition(sampling_params, role: str, rows: tuple[int, int, int], n: int
              ) -> tuple[str, int, int] | None:
    """Return (session, absolute start, local count) or None for unmarked input."""
    extra = getattr(sampling_params, 'extra_args', None)
    if not isinstance(extra, dict) or 'muse_wave' not in extra:
        return None
    session = extra['muse_wave']
    if not isinstance(session, str) or not re.fullmatch(r'[0-9a-fA-F]{32}', session):
        raise ValueError('invalid Muse wave session')
    _check_config(role, rows)
    if type(n) is not int or getattr(sampling_params, 'prompt_logprobs', None) is not None:
        raise ValueError('Muse wave requires a token count and no prompt_logprobs')
    i = 'ABC'.index(role)
    start = sum(rows[:i])
    count = n - start
    valid = (3072 <= count <= rows[2] and count % 32 == 0) if i == 2 else count == rows[i]
    if not valid:
        raise ValueError('Muse wave prompt length does not match partition')
    return session, start, count


def _text_only(req, n):
    flags = req.prompt_is_token_ids
    return (not req.mm_features and req.prompt_embeds is None
            and (flags is None or (len(flags) == n and all(x is True for x in flags))))


def install(on_module_imported, role: str, rows: tuple[int, int, int]) -> None:
    """Widen only the scheduler's first-step budgets, never the worker's."""
    rows = tuple(rows)
    _check_config(role, rows)

    def patch(module):
        cls = module.Scheduler
        prior = getattr(cls, '_muse_wave_config', None)
        if prior is not None:
            if prior != (role, rows):
                raise RuntimeError('conflicting Muse wave configuration')
            return
        original = cls.schedule

        @wraps(original)
        def schedule(self, *args, **kwargs):
            if self.running or not self.waiting:
                return original(self, *args, **kwargs)
            req = self.waiting.peek_request()
            n = req.num_prompt_tokens
            part = partition(req.sampling_params, role, rows, n)
            if part is None:
                return original(self, *args, **kwargs)

            cfg = self.scheduler_config
            slots, batch = self.max_num_scheduled_tokens, cfg.max_num_batched_tokens
            threshold = cfg.long_prefill_token_threshold
            if (cfg.max_num_seqs != 1 or self.cache_config.enable_prefix_caching
                    or len(self.waiting) != 1 or self.num_waiting_for_streaming_input
                    or self.kv_holding_waiting or self.async_kv_waiting or self.deferred_waiting
                    or getattr(self, 'connector', None) is not None
                    or getattr(self, 'ec_connector', None) is not None
                    or part[2] > batch):
                raise RuntimeError('Muse wave requires isolation, prefix off and local workspace')
            if (req.status.name != 'WAITING' or req.num_computed_tokens != 0
                    or req.num_tokens != n or req.num_preemptions or not _text_only(req, n)
                    or req.prompt_token_ids is None or len(req.prompt_token_ids) != n
                    or req.resumable or req.replay_start):
                raise RuntimeError('Muse wave requires a fresh text token prompt')

            prompt = list(req.prompt_token_ids)
            rid = req.request_id
            try:
                self.max_num_scheduled_tokens = max(slots, n + 8)
                cfg.max_num_batched_tokens = max(batch, n + 8)
                if threshold:
                    cfg.long_prefill_token_threshold = 0
                out = original(self, *args, **kwargs)
            finally:
                if threshold:
                    cfg.long_prefill_token_threshold = threshold
                self.max_num_scheduled_tokens = slots
                cfg.max_num_batched_tokens = batch

            # NewRequestData carries the pre-step offset. The live Request's
            # counters may already have advanced inside _update_after_schedule.
            if (out.num_scheduled_tokens != {rid: n} or out.total_num_scheduled_tokens != n
                    or len(out.scheduled_new_reqs) != 1 or out.scheduled_cached_reqs.req_ids):
                raise RuntimeError('Muse wave did not schedule the complete prompt alone')
            new = out.scheduled_new_reqs[0]
            if (new.req_id != rid or new.num_computed_tokens != 0 or not _text_only(new, n)
                    or not new.block_ids or not all(new.block_ids)
                    or list(new.prompt_token_ids or ()) != prompt
                    or list(new.prefill_token_ids or ()) != prompt
                    or partition(new.sampling_params, role, rows, n) != part):
                raise RuntimeError('Muse wave received invalid fresh-request metadata')
            return out

        cls.schedule = schedule
        cls._muse_wave_config = (role, rows)

    on_module_imported('vllm.v1.core.sched.scheduler', patch)
