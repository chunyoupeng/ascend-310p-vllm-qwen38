"""Opt-in larger prefill chunks and v12 mid-chunk tail merging on the v5 scheduler."""
from __future__ import annotations

import logging

try:
    from .long_prefill_scheduler import LongPrefillScheduler as V5Scheduler
    from . import v12_mid_chunk_ckpt as _mid_ckpt
except ImportError:
    from long_prefill_scheduler import LongPrefillScheduler as V5Scheduler
    try:
        import v12_mid_chunk_ckpt as _mid_ckpt
    except ImportError:
        from qwen38_v2.patches import v12_mid_chunk_ckpt as _mid_ckpt

from vllm.v1.core.sched.output import SchedulerOutput

logger = logging.getLogger(__name__)
_MERGED_LOGGED: set[tuple[int, int]] = set()


def _resolve_mamba_block_size(scheduler) -> int:
    cfg = getattr(scheduler, "cache_config", None)
    if cfg is not None:
        mbs = getattr(cfg, "mamba_block_size", None)
        if mbs is not None and int(mbs) > 0:
            return int(mbs)
    return 512


def _append_allocated_blocks(output: SchedulerOutput, req_id: str, new_blocks) -> bool:
    """Append newly allocated block IDs to the matching entry in SchedulerOutput."""
    if new_blocks is None:
        return False
    block_ids = (
        new_blocks.get_block_ids()
        if hasattr(new_blocks, "get_block_ids")
        else new_blocks
    )
    if not block_ids:
        return True
    for req_data in getattr(output, "scheduled_new_reqs", ()):
        if getattr(req_data, "req_id", None) == req_id:
            dst = req_data.block_ids
            if isinstance(dst, tuple) and len(dst) == len(block_ids):
                req_data.block_ids = tuple(list(a) + list(b) for a, b in zip(dst, block_ids))
                return True
            if isinstance(dst, list) and len(dst) == len(block_ids):
                for a, b in zip(dst, block_ids):
                    a.extend(b)
                return True
            return False
    cached = getattr(output, "scheduled_cached_reqs", None)
    if cached is not None:
        req_ids = getattr(cached, "req_ids", ())
        for idx, cid in enumerate(req_ids):
            if cid == req_id:
                dst = cached.new_block_ids[idx]
                if dst is None:
                    cached.new_block_ids[idx] = tuple(list(b) for b in block_ids)
                    return True
                if isinstance(dst, tuple) and len(dst) == len(block_ids):
                    cached.new_block_ids[idx] = tuple(list(a) + list(b) for a, b in zip(dst, block_ids))
                    return True
                if isinstance(dst, list) and len(dst) == len(block_ids):
                    for a, b in zip(dst, block_ids):
                        a.extend(b)
                    return True
                return False
    return False


def _resolve_scheduled_request(scheduler, req_id: str):
    """Find the Request object for `req_id` across scheduler maps/queues."""
    requests = getattr(scheduler, "requests", None)
    if isinstance(requests, dict) and req_id in requests:
        return requests[req_id]
    for pool in (getattr(scheduler, "running", ()), getattr(scheduler, "waiting", ())):
        for req in pool:
            if getattr(req, "request_id", None) == req_id:
                return req
    return None


def _resolve_pre_computed(
    req,
    output: SchedulerOutput,
    req_id: str,
    scheduled: int,
    before_computed: int | None,
) -> int | None:
    """Recover exact pre-step `num_computed_tokens` (including prefix-cache hits)."""
    for req_data in getattr(output, "scheduled_new_reqs", ()):
        if getattr(req_data, "req_id", None) == req_id:
            val = getattr(req_data, "num_computed_tokens", None)
            if val is not None:
                return int(val)
            break
    cached = getattr(output, "scheduled_cached_reqs", None)
    if cached is not None:
        req_ids = getattr(cached, "req_ids", ())
        cached_comp = getattr(cached, "num_computed_tokens", None)
        if cached_comp is not None:
            for idx, cid in enumerate(req_ids):
                if cid == req_id and idx < len(cached_comp) and cached_comp[idx] is not None:
                    return int(cached_comp[idx])
    after_computed = int(getattr(req, "num_computed_tokens", 0))
    if before_computed is not None and after_computed == before_computed:
        return after_computed
    if after_computed >= scheduled:
        return after_computed - scheduled
    return None


def _tail_overlaps_encoder_inputs(
    scheduler,
    req,
    tail_start: int,
    tail_end: int,
) -> bool:
    """Return True if extending the scheduled step to ``tail_end`` can touch any MM encoder input.

    ``super().schedule()`` only ran ``_try_schedule_encoder_inputs`` for
    ``[pre_computed, tail_start)``. Merging a trailing ``<=511`` tail into the
    same step without scheduling/pinning encoder inputs whose placeholder tokens
    overlap ``[tail_start, tail_end + num_prefill_lookahead)`` causes
    ``EncoderRunner.gather_mm_embeddings`` to raise ``Encoder cache miss``.
    """
    if not getattr(req, "has_encoder_inputs", False):
        return False
    if getattr(scheduler, "is_encoder_decoder", False):
        return True
    mm_features = getattr(req, "mm_features", None)
    if mm_features is None:
        return True
    lookahead = max(0, int(getattr(scheduler, "num_prefill_lookahead", 0) or 0))
    window_end = tail_end + lookahead
    for feat in mm_features:
        pos = getattr(feat, "mm_position", None)
        if pos is None:
            return True
        offset = getattr(pos, "offset", None)
        length = getattr(pos, "length", None)
        if offset is None or length is None:
            return True
        start_pos = int(offset)
        end_pos = start_pos + int(length)
        if start_pos < window_end and end_pos > tail_start:
            return True
    return False


def _try_merge_tail_into_output(
    scheduler,
    req,
    output: SchedulerOutput,
    *,
    pre_computed: int,
    scheduled: int,
    tail: int,
    ckpt_offset: int,
) -> bool:
    """Merge a <=511 trailing prefill tail into the single-request SchedulerOutput."""
    req_id = req.request_id
    kv_mgr = getattr(scheduler, "kv_cache_manager", None)
    if kv_mgr is not None:
        # Allocate the extra block(s) for `tail` tokens right after the aligned checkpoint.
        try:
            new_blocks = kv_mgr.allocate_slots(req, tail)
        except TypeError:
            new_blocks = kv_mgr.allocate_slots(req, tail, num_lookahead_tokens=0)
        if new_blocks is None:
            return False
        if not _append_allocated_blocks(output, req_id, new_blocks):
            return False

    output.num_scheduled_tokens[req_id] = scheduled + tail
    output.total_num_scheduled_tokens = int(output.total_num_scheduled_tokens) + tail

    # Mirror Scheduler / AsyncScheduler._update_after_schedule invariants after extending scheduled by `tail`.
    if int(req.num_computed_tokens) == pre_computed + scheduled:
        req.num_computed_tokens = pre_computed + scheduled + tail
        if hasattr(req, "num_in_flight_tokens"):
            req.num_in_flight_tokens = int(req.num_in_flight_tokens) + tail
        finished_prefill = int(req.num_computed_tokens) >= int(req.num_prompt_tokens)
        was_prefill_chunk = bool(getattr(req, "is_prefill_chunk", False))
        if finished_prefill:
            if hasattr(req, "is_prefill_chunk"):
                req.is_prefill_chunk = False
            inflight = getattr(scheduler, "_inflight_prefills", None)
            if inflight is not None:
                inflight.discard(req)
            if (
                getattr(req, "use_structured_output", False)
                and hasattr(output, "has_structured_output_requests")
            ):
                output.has_structured_output_requests = True
            if was_prefill_chunk or (
                hasattr(req, "num_output_placeholders")
                and int(req.num_output_placeholders) == 0
            ):
                if hasattr(req, "num_output_placeholders"):
                    cur_spec = len(getattr(req, "spec_token_ids", None) or ())
                    sampled_per_step = 1
                    req.num_output_placeholders = (
                        int(req.num_output_placeholders) + sampled_per_step + cur_spec
                    )
                if hasattr(output, "num_spec_tokens_to_schedule"):
                    num_spec = int(getattr(output, "num_spec_tokens_to_schedule") or 0)
                else:
                    num_spec = int(getattr(scheduler, "num_spec_tokens", 0) or 0)
                if num_spec > 0 and hasattr(req, "spec_token_ids"):
                    req.spec_token_ids = [-1] * num_spec
                if hasattr(scheduler, "current_step") and hasattr(scheduler, "decode_stagger"):
                    req.next_decode_eligible_step = (
                        int(scheduler.current_step) + int(scheduler.decode_stagger)
                    )

    key = (scheduled + tail, ckpt_offset)
    if key not in _MERGED_LOGGED:
        _MERGED_LOGGED.add(key)
        logger.warning(
            "[V12-MID-CKPT] merged tail=%d into chunk=%d (ckpt_offset=%d prompt=%d)",
            tail,
            scheduled + tail,
            ckpt_offset,
            req.num_prompt_tokens,
        )
    return True


class LongPrefillScheduler(V5Scheduler):
    """Keep v5's 4096-token admission and support opt-in v12 mid-chunk tail merge."""

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        capacity = self.max_num_scheduled_tokens
        isolated = not self.num_waiting_for_streaming_input and len(self.running) <= 1
        head = next(iter(self.running or self.waiting), None) if isolated else None

        use_full_capacity = (
            isolated
            and head is not None
            and int(getattr(head, "num_computed_tokens", 0)) < int(head.num_prompt_tokens)
            and head.num_prompt_tokens > capacity
        )
        step_budget = capacity if use_full_capacity else min(4096, capacity)

        mid_enabled = _mid_ckpt.is_enabled()
        before_computed: dict[str, int] = {}
        if mid_enabled:
            if self.running:
                r0 = self.running[0]
                before_computed[r0.request_id] = int(getattr(r0, "num_computed_tokens", 0))
            if self.waiting:
                w0 = next(iter(self.waiting))
                before_computed[w0.request_id] = int(getattr(w0, "num_computed_tokens", 0))

        if use_full_capacity:
            output = super().schedule(throttle_prefills=throttle_prefills)
        else:
            self.max_num_scheduled_tokens = min(4096, capacity)
            try:
                output = super().schedule(throttle_prefills=throttle_prefills)
            finally:
                self.max_num_scheduled_tokens = capacity

        if mid_enabled:
            # Evaluate mid-chunk tail merge AFTER super().schedule() so waiting
            # requests reflect their prefix-cache hits (e.g. 0 -> 29696) and
            # Track A paused-decode single-prefill steps are seamlessly handled.
            sched_map = getattr(output, "num_scheduled_tokens", None)
            spec_map = getattr(output, "scheduled_spec_decode_tokens", None)
            if isinstance(sched_map, dict) and len(sched_map) == 1 and not spec_map:
                req_id, scheduled_raw = next(iter(sched_map.items()))
                scheduled = int(scheduled_raw)
                req = _resolve_scheduled_request(self, req_id)
                if req is not None and scheduled > 0:
                    pre_computed = _resolve_pre_computed(
                        req,
                        output,
                        req_id,
                        scheduled,
                        before_computed.get(req_id),
                    )
                    if pre_computed is not None:
                        mamba_bs = _resolve_mamba_block_size(self)
                        merge_plan = _mid_ckpt.compute_mid_chunk_merge(
                            pre_computed,
                            int(req.num_prompt_tokens),
                            step_budget,
                            mamba_block_size=mamba_bs,
                        )
                        if merge_plan is not None:
                            merged_tokens, ckpt_offset = merge_plan
                            tail = merged_tokens - scheduled
                            if (
                                scheduled == ckpt_offset
                                and tail > 0
                                and not _tail_overlaps_encoder_inputs(
                                    self,
                                    req,
                                    pre_computed + scheduled,
                                    pre_computed + scheduled + tail,
                                )
                            ):
                                _try_merge_tail_into_output(
                                    self,
                                    req,
                                    output,
                                    pre_computed=pre_computed,
                                    scheduled=scheduled,
                                    tail=tail,
                                    ckpt_offset=ckpt_offset,
                                )
        return output
