"""Thermal gate for one isolated, synchronous, non-wave capacity experiment.

Only the engine core probes; TP workers never sleep inside a collective.
Not a benchmark: all waits remain inside the original HTTP request.
"""
from __future__ import annotations

from functools import wraps
import json
import os
from time import monotonic, sleep

from muse_glimmer.cooldown import _probe


LIMIT_C = 68
TRIP_C = 80
STEP_WAIT_S = 180
REQUEST_WAIT_S = 2700


class Guard:
    def __init__(self):
        self.request_id = None
        self.tripped = False

    def emit(self, req, status: str, cards: dict[int, float] | None = None) -> None:
        print('[Muse capacity step] ' + json.dumps(dict(
            status=status, total=req.num_prompt_tokens, done=req.num_computed_tokens,
            phase='prefill' if req.num_computed_tokens < req.num_prompt_tokens else 'decode',
            temperatures_c=cards, waited_s=round(self.waited, 3))), flush=True)

    def check(self, req) -> str:
        now = monotonic()
        if req.request_id != self.request_id:
            self.request_id = req.request_id
            self.waited = 0.
            self.started = None
            self.next_probe = 0.
            self.decode_at = 0
            self.decode_deadline = 0.
        extra = getattr(req.sampling_params, 'extra_args', None) or {}
        if type(extra.get('muse_capacity_guard')) is not int or extra['muse_capacity_guard'] != 1:
            self.emit(req, 'missing-flag')
            return 'abort'
        if self.tripped:
            self.emit(req, 'locked')
            return 'abort'
        done = req.num_computed_tokens
        decoding = done >= req.num_prompt_tokens
        if decoding and done < self.decode_at and now < self.decode_deadline:
            return 'run'
        if self.started is None:
            self.started = now
        deadline = self.started + min(STEP_WAIT_S, REQUEST_WAIT_S - self.waited)
        if now < self.next_probe and now < deadline:
            # Yield to the core loop for shutdown, aborts and watchdog servicing.
            sleep(min(.1, self.next_probe - now, deadline - now))
            return 'wait'
        cards = None
        if now >= deadline:
            reason = 'timeout'
        else:
            try:
                until = min(deadline, now + 5.)
                cards = _probe('local', 9221, until)
                now = monotonic()
                if now >= until:
                    reason = 'expired'
                elif max(cards.values()) >= TRIP_C:
                    reason = 'overheat'
                elif max(cards.values()) >= LIMIT_C:
                    self.emit(req, 'cooling', cards)
                    self.next_probe = now + 4.
                    return 'wait'
                else:
                    self.waited += now - self.started
                    self.started = None
                    self.next_probe = 0.
                    if decoding:
                        self.decode_at = done + 32
                        self.decode_deadline = now + 2.
                    self.emit(req, 'ready', cards)
                    return 'run'
            except RuntimeError:
                reason = 'sensor-error'
        self.waited += monotonic() - self.started
        self.tripped = True
        self.emit(req, reason, cards)
        return 'abort'


def _patch(module):
    cls = module.EngineCoreProc
    original_loop = cls.run_busy_loop
    original_step = cls._process_engine_step

    @wraps(original_loop)
    def loop(self):
        scheduler = self.scheduler
        if (self.async_scheduling or self.batch_queue is not None
                or scheduler.scheduler_config.max_num_seqs != 1
                or not 1 <= scheduler.max_num_scheduled_tokens <= 4096
                or scheduler.scheduler_config.max_num_batched_tokens != 4096
                or scheduler.cache_config.enable_prefix_caching
                or os.getenv('MUSE_WAVE_ROLE') or os.getenv('MUSE_LAB_MAX_C') != '68'):
            raise RuntimeError('capacity guard requires the isolated synchronous 4096-token profile')
        self._muse_guard = Guard()
        print('[Muse capacity guard] installed', flush=True)
        return original_loop(self)

    @wraps(original_step)
    def step(self):
        live = [r for r in self.scheduler.requests.values() if not r.is_finished()]
        if not live:
            self._muse_guard.request_id = None
            return original_step(self)
        module.get_watch_dog().feed()
        action = self._muse_guard.check(live[0]) if len(live) == 1 else 'abort'
        if action == 'abort':
            aborted = self.scheduler.finish_requests(
                [r.request_id for r in live], module.RequestStatus.FINISHED_ABORTED)
            self._send_abort_outputs(aborted)
            self._muse_guard.request_id = None
            return False
        if action == 'wait' or not self.input_queue.empty():
            return False
        req = live[0]
        start, total = req.num_computed_tokens, req.num_prompt_tokens
        executed = original_step(self)
        if executed and start < total:
            print('[Muse capacity block] ' + json.dumps(dict(
                total=total, start=start, end=min(total, req.num_computed_tokens))), flush=True)
        if req.is_finished():
            self._muse_guard.request_id = None
        return executed

    cls.run_busy_loop = loop
    cls._process_engine_step = step


def install() -> None:
    from register_muse_glimmer_310p import on_module_imported
    on_module_imported('vllm.v1.engine.core', _patch)
