# SPDX-License-Identifier: Apache-2.0
"""64-slot pinned host DRAM LRU DFlash2 prefix snapshot pool per rank (310P MRv2).

Captures ``[max(0, H_512 - 2048) : H_512]`` draft ring KV at the latest crossed
512-multiple native Mamba/FullAttention checkpoint ``H_512`` upon:
  1. Multi-chunk prefill non-final boundaries,
  2. Prefill completion (including single-chunk incremental prefill and merged
     tail chunks), and
  3. Decode 512-boundary crossings and Decode completion.

Security & correctness invariants strictly preserved:
  - Native cache insertion witness ``(block, key)`` checked by object identity
    against ``FullAttentionManager.block_pool.cached_block_hash_to_block``.
  - Cryptographic 32-byte scheduler nonce + full-prefix token ID SHA256 digest
    verified on every worker rank before any H2D restore.
  - No slot, page number, request ID, session ID, or client parameter is ever
    used as a cache key; KV ownership and block refcounts are never mutated.
  - Pre-allocated/reused pinned host DRAM slots (64 slots = 640 MiB/rank on TP4)
    enable <1 ms non-blocking async D2H save and H2D restore with 32B alignment.
"""
from __future__ import annotations

from collections import OrderedDict
import functools
import hashlib
import logging
import os
import secrets
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_WINDOW = 2048
_CHAIN = os.getenv('QWEN38_DFLASH2_PREFIX_CHAIN', '1') != '0'
_DECODE_SAVE = os.getenv('QWEN38_DFLASH2_PREFIX_DECODE', '1') != '0'


def _pool_capacity() -> int:
    try:
        cap = int(os.getenv('QWEN38_DFLASH2_PREFIX_SLOTS', '64'))
    except ValueError:
        cap = 64
    return max(1, cap)


def _generation(scheduler: Any, req: Any, boundary: int) -> tuple[Any, bytes] | None:
    """Return an object-identity witness for this native cache insertion."""
    unit = scheduler.hash_block_size
    if boundary <= 0 or unit <= 0 or boundary % unit or boundary // unit > len(req.block_hashes):
        return None
    digest = req.block_hashes[boundary // unit - 1]
    if not isinstance(digest, bytes) or len(digest) != 32:
        return None
    for manager in scheduler.kv_cache_manager.coordinator.single_type_managers:
        if type(manager).__name__ != 'FullAttentionManager':
            continue
        if manager.block_size <= 0 or boundary % manager.block_size:
            return None
        column = boundary // manager.block_size - 1
        blocks = manager.req_to_blocks.get(req.request_id, ())
        if column < 0 or column >= len(blocks):
            return None
        block = blocks[column]
        if block is None:
            return None
        key = block.block_hash
        if (block.is_null or block.ref_cnt <= 0 or block.block_hash_num_tokens != boundary
                or key != digest + manager.kv_cache_group_id.to_bytes(4, 'big')
                or not manager.block_pool.cached_block_hash_to_block.contain(key, block.block_id)):
            return None
        # v0.34 BlockPool.cache_full_blocks creates NEW bytes (hash + group)
        # per insertion. reset_hash clears the reference. Holding both objects
        # (not id(...)) also excludes allocator ABA after eviction/reinsertion.
        return block, key
    return None


def _get_scheduler_pool(scheduler: Any) -> OrderedDict[tuple[int, bytes], tuple[Any, bytes, bytes]]:
    pool = getattr(scheduler, '_draft_checkpoints', None)
    if pool is None:
        pool = OrderedDict()
        scheduler._draft_checkpoints = pool
    return pool


def _store_scheduler_witness(scheduler: Any, witness: tuple[Any, bytes], nonce: bytes) -> None:
    cap = _pool_capacity()
    pool = _get_scheduler_pool(scheduler)
    block, key = witness
    pool_key = (id(block), key)
    if pool_key in pool:
        pool.pop(pool_key, None)
    elif len(pool) >= cap:
        # Prefer evicting entries whose native KV block has already been reset/evicted.
        dead_key = next(
            (k for k, (b, bk, _) in pool.items() if getattr(b, 'is_null', False) or getattr(b, 'block_hash', None) is not bk),
            None,
        )
        if dead_key is not None:
            pool.pop(dead_key, None)
        else:
            pool.popitem(last=False)
    pool[pool_key] = (block, key, nonce)
    scheduler._draft_checkpoint = (block, key, nonce)


def _lookup_scheduler_witness(scheduler: Any, witness: tuple[Any, bytes]) -> bytes | None:
    pool = getattr(scheduler, '_draft_checkpoints', None)
    w_block, w_key = witness
    if pool:
        pool_key = (id(w_block), w_key)
        entry = pool.get(pool_key)
        if entry is not None and entry[0] is w_block and entry[1] is w_key:
            pool.move_to_end(pool_key)
            return entry[2]
    # Fallback compatibility if single-slot attribute was populated directly
    old = getattr(scheduler, '_draft_checkpoint', None)
    if old is not None and old[0] is w_block and old[1] is w_key:
        return old[2]
    return None


def _scheduler_eligible(scheduler: Any) -> bool:
    return not (
        type(scheduler).__name__ != 'LongPrefillScheduler'
        or scheduler.connector is not None
        or scheduler.ec_connector is not None
        or not scheduler.cache_config.enable_prefix_caching
        or getattr(scheduler.cache_config, 'prefix_caching_hash_algo', None) not in ('sha256', 'sha256_cbor')
        or getattr(scheduler, 'hash_block_size', 0) <= 0
    )


def _req_eligible(req: Any) -> bool:
    return not (
        req.num_preemptions
        or req.resumable
        or req.replay_start
        or req.session_id is not None
        or req.mm_features
        or req.lora_request is not None
        or req.prompt_embeds is not None
        or req.prompt_is_token_ids is not None
        or req.prefix_cache_hit_limit is not None
    )


def _restore_nonce(scheduler: Any, req: Any, new_reqs_map: dict[str, Any], start: int) -> bytes | None:
    new_req = new_reqs_map.get(req.request_id)
    if new_req is None or new_req.num_computed_tokens != start:
        return None  # existing request's next chunk is NOT a cache hit
    witness = _generation(scheduler, req, start)
    if witness is None:
        logger.warning('[DraftPrefix] miss H=%d: no native block witness', start)
        return None
    nonce = _lookup_scheduler_witness(scheduler, witness)
    if nonce is None:
        logger.warning('[DraftPrefix] miss H=%d: different generation', start)
        return None
    return nonce


def _candidate_h512(scheduler: Any, req: Any, low_excl: int, high_incl: int, *, exact_end: bool) -> int | None:
    unit = scheduler.hash_block_size
    if unit <= 0 or high_incl < unit:
        return None
    if exact_end:
        if high_incl % unit != 0 or high_incl <= low_excl:
            return None
        return high_incl
    hashed_cap = len(req.block_hashes) * unit
    h = min((high_incl // unit) * unit, hashed_cap)
    if h < unit or h <= low_excl or high_incl - h >= _WINDOW:
        return None
    return h


def _issue(scheduler: Any, output: Any) -> None:
    if not _scheduler_eligible(scheduler):
        return

    # Attach any pending finish-time decode checkpoints before scheduled tickets.
    pending_finish = getattr(scheduler, '_draft_pending_finish', None)
    if pending_finish:
        finished_out = getattr(output, 'finished_req_ids', None)
        if finished_out:
            ready = [item for item in pending_finish if item[0] in finished_out]
            if ready:
                output._draft_finish_tickets = ready
                scheduler._draft_pending_finish = [item for item in pending_finish if item[0] not in finished_out]
        elif len(pending_finish) > _pool_capacity() * 2:
            del pending_finish[:-_pool_capacity()]

    scheduled = output.num_scheduled_tokens
    if not scheduled:
        return

    req_saved: dict[str, int] = getattr(scheduler, '_draft_req_saved', None)
    if req_saved is None:
        req_saved = {}
        scheduler._draft_req_saved = req_saved

    finished_ids = getattr(output, 'finished_req_ids', None)
    if finished_ids:
        for fid in finished_ids:
            req_saved.pop(fid, None)

    new_reqs = getattr(output, 'scheduled_new_reqs', None) or ()
    new_reqs_map = {nr.req_id: nr for nr in new_reqs if getattr(nr, 'req_id', None) is not None}
    for nr_id in new_reqs_map:
        req_saved.pop(nr_id, None)

    spec_map = getattr(output, 'scheduled_spec_decode_tokens', None) or {}
    unit = scheduler.hash_block_size
    tickets: list[tuple[Any, ...]] = []

    for rid, count in scheduled.items():
        if count <= 0:
            continue
        req = scheduler.requests.get(rid)
        if req is None or req.request_id != rid or not _req_eligible(req):
            continue
        start = int(req.num_computed_tokens)
        end = start + int(count)
        prompt = int(req.num_prompt_tokens)
        has_spec = bool(spec_map.get(rid))
        is_decode = has_spec or start >= prompt or int(req.num_tokens) > prompt

        if not is_decode and (end > prompt or int(req.num_tokens) != prompt):
            continue
        if is_decode and not _DECODE_SAVE:
            continue

        last_saved = req_saved.get(rid, 0)
        restore_nonce = None
        save_nonce = None
        save_boundary = None

        if not is_decode:
            if start >= unit:
                last_saved = max(last_saved, (start // unit) * unit)
                req_saved[rid] = last_saved

            # Determine potential save boundary first so chain restore also triggers
            # whenever save_boundary - start < _WINDOW (guaranteeing full 2048 rows).
            cand_h: int | None = None
            if end < prompt:
                # Non-final multi-chunk prefill boundary (must be within final window).
                if 0 < prompt - end < _WINDOW and end >= unit:
                    cand_h = _candidate_h512(scheduler, req, max(start, last_saved), end, exact_end=True)
            else:
                # Prefill completion (single-chunk incremental prefill or final chunk).
                cand_h = _candidate_h512(scheduler, req, max(start, last_saved), end, exact_end=False)

            need_restore = (
                (end == prompt or _CHAIN)
                and start >= unit
                and start % unit == 0
                and (prompt - start < _WINDOW or (cand_h is not None and cand_h - start < _WINDOW))
            )
            if need_restore and rid in new_reqs_map:
                restore_nonce = _restore_nonce(scheduler, req, new_reqs_map, start)

            if cand_h is not None:
                witness = _generation(scheduler, req, cand_h)
                if witness is None:
                    logger.warning('[DraftPrefix] miss H=%d: no native block witness', cand_h)
                elif end == prompt and _lookup_scheduler_witness(scheduler, witness) is not None:
                    # Preserve existing full-window snapshot for this native block generation.
                    req_saved[rid] = cand_h
                else:
                    save_nonce = secrets.token_bytes(32)
                    save_boundary = cand_h
                    _store_scheduler_witness(scheduler, witness, save_nonce)
                    req_saved[rid] = cand_h
        else:
            # Decode step: start == req.num_computed_tokens (100% target-verified tokens).
            cand_h = _candidate_h512(scheduler, req, max(last_saved, 0), start, exact_end=False)
            if cand_h is not None:
                witness = _generation(scheduler, req, cand_h)
                if witness is not None:
                    if _lookup_scheduler_witness(scheduler, witness) is not None:
                        # Never overwrite an existing native (block, block_hash) snapshot during decode.
                        req_saved[rid] = cand_h
                    else:
                        save_nonce = secrets.token_bytes(32)
                        save_boundary = cand_h
                        _store_scheduler_witness(scheduler, witness, save_nonce)
                        req_saved[rid] = cand_h

        if save_nonce is not None or restore_nonce is not None:
            if save_boundary is None or save_boundary == end:
                tickets.append((rid, start, end, save_nonce, restore_nonce))
            else:
                tickets.append((rid, start, end, save_nonce, save_boundary, restore_nonce))

    if len(tickets) == 1:
        output._draft_ticket = tickets[0]
    elif len(tickets) > 1:
        output._draft_ticket = tickets


def _snapshot_req_blocks(scheduler: Any, rid: str) -> tuple[Any, ...] | None:
    if not _scheduler_eligible(scheduler):
        return None
    for manager in scheduler.kv_cache_manager.coordinator.single_type_managers:
        if type(manager).__name__ == 'FullAttentionManager':
            blocks = manager.req_to_blocks.get(rid)
            return tuple(blocks) if blocks else None
    return None


def _post_free_witness(
    scheduler: Any,
    req: Any,
    boundary: int,
    pre_blocks: tuple[Any, ...] | None,
) -> tuple[Any, bytes] | None:
    """Verify native cache insertion right after _free_request caches & releases blocks."""
    if not pre_blocks:
        return None
    unit = scheduler.hash_block_size
    if boundary <= 0 or unit <= 0 or boundary % unit or boundary // unit > len(req.block_hashes):
        return None
    digest = req.block_hashes[boundary // unit - 1]
    if not isinstance(digest, bytes) or len(digest) != 32:
        return None
    for manager in scheduler.kv_cache_manager.coordinator.single_type_managers:
        if type(manager).__name__ != 'FullAttentionManager':
            continue
        if manager.block_size <= 0 or boundary % manager.block_size:
            return None
        column = boundary // manager.block_size - 1
        if column < 0 or column >= len(pre_blocks):
            return None
        block = pre_blocks[column]
        if block is None:
            return None
        key = block.block_hash
        if (block.is_null or block.ref_cnt < 0 or block.block_hash_num_tokens != boundary
                or key != digest + manager.kv_cache_group_id.to_bytes(4, 'big')
                or not manager.block_pool.cached_block_hash_to_block.contain(key, block.block_id)):
            return None
        return block, key
    return None


def _capture_on_free(
    scheduler: Any,
    req: Any,
    *,
    last_saved: int = 0,
    pre_blocks: tuple[Any, ...] | None = None,
    post_free: bool = False,
) -> bool:
    """Capture any newly-cached H_512 when a finished request frees KV blocks."""
    if not _DECODE_SAVE or not _scheduler_eligible(scheduler) or req is None or not _req_eligible(req):
        return False
    rid = getattr(req, 'request_id', None)
    if not isinstance(rid, str):
        return False
    prompt = int(getattr(req, 'num_prompt_tokens', 0))
    num_tok = int(getattr(req, 'num_tokens', 0))
    num_comp = int(getattr(req, 'num_computed_tokens', 0))
    # Strictly exclude un-forwarded bonus/recovered token at index (num_tok - 1).
    verified = min(num_comp, max(0, num_tok - 1)) if num_tok > prompt else num_comp
    cand_h = _candidate_h512(scheduler, req, max(last_saved, 0), verified, exact_end=False)
    if cand_h is None:
        return False
    witness = (
        _post_free_witness(scheduler, req, cand_h, pre_blocks)
        if post_free
        else _generation(scheduler, req, cand_h)
    )
    if witness is None or _lookup_scheduler_witness(scheduler, witness) is not None:
        return False
    save_nonce = secrets.token_bytes(32)
    _store_scheduler_witness(scheduler, witness, save_nonce)
    pending = getattr(scheduler, '_draft_pending_finish', None)
    if pending is None:
        pending = []
        scheduler._draft_pending_finish = pending
    pending.append((rid, cand_h, save_nonce))
    return True


def _patch_scheduler(module: Any) -> None:
    cls = module.Scheduler
    orig = cls._update_after_schedule
    if getattr(orig, '_draft_prefix', False):
        return

    @functools.wraps(orig)
    def update(self, scheduler_output):
        # Before upstream advances request.num_computed_tokens.
        _issue(self, scheduler_output)
        return orig(self, scheduler_output)

    update._draft_prefix = True
    cls._update_after_schedule = update

    orig_free = getattr(cls, '_free_request', None)
    if callable(orig_free) and not getattr(orig_free, '_draft_prefix_free', False):
        @functools.wraps(orig_free)
        def free_wrap(self, request, *args, **kwargs):
            rid = getattr(request, 'request_id', None)
            req_saved: dict[str, int] = getattr(self, '_draft_req_saved', None) or {}
            last_saved = req_saved.pop(rid, 0) if isinstance(rid, str) else 0
            pre_blocks = _snapshot_req_blocks(self, rid) if isinstance(rid, str) else None
            captured = _capture_on_free(self, request, last_saved=last_saved)
            res = orig_free(self, request, *args, **kwargs)
            if not captured and pre_blocks is not None:
                _capture_on_free(self, request, last_saved=last_saved, pre_blocks=pre_blocks, post_free=True)
            return res

        free_wrap._draft_prefix_free = True
        cls._free_request = free_wrap

    logger.warning('[DraftPrefix] scheduler installed (pool_slots=%d, chain=%s, decode=%s)',
                   _pool_capacity(), _CHAIN, _DECODE_SAVE)


def _consume_finish_tickets(runner: Any, scheduler_output: Any) -> None:
    finish_tickets = getattr(scheduler_output, '_draft_finish_tickets', None)
    if not finish_tickets:
        return
    scheduler_output._draft_finish_tickets = None
    spec = getattr(runner, 'speculator', None)
    if spec is not None:
        for ft in finish_tickets:
            transfer_finish(spec, ft)


def reconcile_ticket_with_output(scheduler_output: Any, raw_ticket: Any) -> Any:
    """Reconcile ticket `end` when v7_long_prefill merges a <=511 tail after _update_after_schedule."""
    sched_map = getattr(scheduler_output, 'num_scheduled_tokens', None)
    if not isinstance(sched_map, dict) or raw_ticket is None:
        return raw_ticket

    def _fix_one(item: Any) -> Any:
        u = unpack_ticket(item)
        if u is None:
            return item
        rid, start, end, save_nonce, save_boundary, restore_nonce = u
        cnt = sched_map.get(rid)
        if cnt is None:
            return item
        actual_end = start + int(cnt)
        if actual_end > end and 0 < (actual_end - end) < 512:
            return (rid, start, actual_end, save_nonce, save_boundary, restore_nonce)
        return item

    if isinstance(raw_ticket, list):
        return [_fix_one(t) for t in raw_ticket]
    return _fix_one(raw_ticket)


def _patch_runner(module: Any) -> None:
    cls = module.NPUModelRunner310V2
    orig = cls._prepare_inputs_310p
    if getattr(orig, '_draft_prefix', False):
        return

    @functools.wraps(orig)
    def prepare(self, scheduler_output, batch_desc):
        batch = orig(self, scheduler_output, batch_desc)
        ticket = getattr(scheduler_output, '_draft_ticket', None)
        if ticket is not None:
            batch._draft_ticket = reconcile_ticket_with_output(scheduler_output, ticket)
        return batch

    prepare._draft_prefix = True
    cls._prepare_inputs_310p = prepare

    orig_exec = getattr(cls, 'execute_model', None)
    if callable(orig_exec) and not getattr(orig_exec, '_draft_prefix_exec', False):
        @functools.wraps(orig_exec)
        def exec_wrap(self, scheduler_output, *args, **kwargs):
            _consume_finish_tickets(self, scheduler_output)
            return orig_exec(self, scheduler_output, *args, **kwargs)

        exec_wrap._draft_prefix_exec = True
        cls.execute_model = exec_wrap

    orig_update_states = getattr(cls, '_update_states', None)
    if callable(orig_update_states) and not getattr(orig_update_states, '_draft_prefix_states', False):
        @functools.wraps(orig_update_states)
        def update_states_wrap(self, scheduler_output, *args, **kwargs):
            _consume_finish_tickets(self, scheduler_output)
            return orig_update_states(self, scheduler_output, *args, **kwargs)

        update_states_wrap._draft_prefix_states = True
        cls._update_states = update_states_wrap

    logger.warning('[DraftPrefix] worker installed (pool_slots=%d)', _pool_capacity())


def install(on_module_imported: Any) -> None:
    on_module_imported('vllm.v1.core.sched.scheduler', _patch_scheduler)
    on_module_imported('vllm_ascend._310p.worker.v2.model_runner', _patch_runner)


def unpack_ticket(ticket: Any) -> tuple[str, int, int, bytes | None, int, bytes | None] | None:
    """Normalize 5-tuple or 6-tuple ticket into (rid, start, end, save_nonce, save_boundary, restore_nonce)."""
    if not isinstance(ticket, tuple):
        return None
    if len(ticket) == 5:
        rid, start, end, save_nonce, restore_nonce = ticket
        return rid, int(start), int(end), save_nonce, int(end), restore_nonce
    if len(ticket) == 6:
        rid, start, end, save_nonce, save_boundary, restore_nonce = ticket
        return rid, int(start), int(end), save_nonce, int(save_boundary), restore_nonce
    return None


def tickets_by_req(raw_ticket: Any) -> dict[str, tuple[str, int, int, bytes | None, int, bytes | None]]:
    if raw_ticket is None:
        return {}
    if isinstance(raw_ticket, list):
        out = {}
        for item in raw_ticket:
            u = unpack_ticket(item)
            if u is not None:
                out[u[0]] = u
        return out
    u = unpack_ticket(raw_ticket)
    return {u[0]: u} if u is not None else {}


def _get_worker_pool(spec: Any) -> OrderedDict[bytes, tuple[Any, int, Any, Any, Any]]:
    pool = getattr(spec, '_draft_pool', None)
    if pool is None:
        pool = OrderedDict()
        spec._draft_pool = pool
    return pool


def _alloc_or_reuse_host_buffers(
    spec: Any,
    pool: OrderedDict[bytes, tuple[Any, int, Any, Any, Any]],
    k_like: Any,
    v_like: Any,
    pos_like: Any,
) -> tuple[Any, Any, Any]:
    """Acquire pre-allocated pinned host DRAM buffers (64 slots = 640 MiB/rank)."""
    import torch

    cap = _pool_capacity()
    if len(pool) >= cap:
        _, evicted = pool.popitem(last=False)
        _, _, ek, ev, epos = evicted
        if (ek.shape == k_like.shape and ek.dtype == k_like.dtype
                and ev.shape == v_like.shape and epos.shape == pos_like.shape):
            return ek, ev, epos

    free_list: list[tuple[Any, Any, Any]] = getattr(spec, '_draft_host_free', None)
    if free_list:
        ek, ev, epos = free_list.pop()
        if (ek.shape == k_like.shape and ek.dtype == k_like.dtype
                and ev.shape == v_like.shape and epos.shape == pos_like.shape):
            return ek, ev, epos

    use_pin = getattr(k_like.device, 'type', 'cpu') != 'cpu'
    with torch.inference_mode(False):
        if use_pin:
            try:
                kh = torch.empty(k_like.shape, dtype=k_like.dtype, device='cpu', pin_memory=True)
                vh = torch.empty(v_like.shape, dtype=v_like.dtype, device='cpu', pin_memory=True)
                ph = torch.empty(pos_like.shape, dtype=pos_like.dtype, device='cpu', pin_memory=True)
                return kh, vh, ph
            except RuntimeError:
                pass
        kh = torch.empty(k_like.shape, dtype=k_like.dtype, device='cpu')
        vh = torch.empty(v_like.shape, dtype=v_like.dtype, device='cpu')
        ph = torch.empty(pos_like.shape, dtype=pos_like.dtype, device='cpu')
        return kh, vh, ph


def reset_worker_pool(spec: Any) -> None:
    pool = getattr(spec, '_draft_pool', None)
    if pool:
        free_list = getattr(spec, '_draft_host_free', None)
        if free_list is None:
            free_list = []
            spec._draft_host_free = free_list
        cap = _pool_capacity()
        for _, (_, _, kh, vh, ph) in pool.items():
            if len(free_list) < cap:
                free_list.append((kh, vh, ph))
        pool.clear()
    spec._draft_snapshot = None


def _save_slot_to_pool(
    spec: Any,
    slot: int,
    boundary: int,
    nonce: bytes,
    *,
    max_written_pos: int | None = None,
) -> None:
    import torch

    states = spec.req_states
    tokens = states.all_token_ids.np[slot, :boundary]
    if tokens.dtype != np.int32 or tokens.shape != (boundary,) or not tokens.flags.c_contiguous:
        return
    identity = (nonce, boundary, hashlib.sha256(tokens).digest())
    k, v, pos = spec.k_ring[slot], spec.v_ring[slot], spec.ring_pos[slot]

    low = max(0, boundary - spec.W, int(spec._ctx_start_cpu[slot]))
    if max_written_pos is not None and max_written_pos > boundary:
        # Ring positions >= boundary overwrite (pos - W); adjust low to exact un-overwritten start.
        low = max(low, max_written_pos - spec.W)
    if low >= boundary:
        return

    # The inactive part of a partial ring may contain unrelated old data;
    # never retain it, even if it would be masked by ring_pos in attention.
    with torch.inference_mode():
        valid = (pos >= low) & (pos < boundary)
        mask = valid.view(1, 1, spec.W, 1)
        k_clean = torch.where(mask, k, 0.)
        v_clean = torch.where(mask, v, 0.)
        pos_clean = torch.where(valid, pos, -1)

        pool = _get_worker_pool(spec)
        if nonce in pool:
            _, _, kh, vh, ph = pool.pop(nonce)
        else:
            kh, vh, ph = _alloc_or_reuse_host_buffers(spec, pool, k_clean, v_clean, pos_clean)

        kh.copy_(k_clean, non_blocking=True)
        vh.copy_(v_clean, non_blocking=True)
        ph.copy_(pos_clean, non_blocking=True)

    entry = (identity, low, kh, vh, ph)
    pool[nonce] = entry
    spec._draft_snapshot = entry
    logger.warning('[DraftPrefix] snapshot H=%d rows=%d rank=%d', boundary, boundary - low, spec.model.tp_rank)


def transfer_finish(spec: Any, finish_ticket: Any) -> None:
    """Save H_512 for a just-finished decode request before _update_states frees its slot."""
    if not isinstance(finish_ticket, tuple) or len(finish_ticket) != 3:
        return
    rid, boundary, save_nonce = finish_ticket
    boundary = int(boundary)
    if (not isinstance(rid, str) or not isinstance(save_nonce, bytes) or len(save_nonce) != 32
            or spec.W != _WINDOW or boundary < 512 or spec.ring_pos is None):
        return
    states = getattr(spec, 'req_states', None)
    if states is None:
        return
    slot = states.req_id_to_index.get(rid)
    if (slot is None or not 0 <= int(slot) < spec.max_slots
            or states.index_to_req_id.get(int(slot)) != rid
            or spec._slot_req_id[int(slot)] != rid):
        return
    slot_i = int(slot)
    max_written = None
    ring_max = getattr(spec, '_ring_max_end_cpu', None)
    if ring_max is not None and slot_i < len(ring_max):
        max_written = int(ring_max[slot_i])
    _save_slot_to_pool(spec, slot_i, boundary, save_nonce, max_written_pos=max_written)


def transfer(
    spec: Any,
    batch: Any,
    ticket: Any,
    *,
    save: bool,
    req_batch_idx: int | None = None,
    max_written_pos: int | None = None,
) -> None:
    """Called after projection (or mid-chunk before tail) on save, after mandatory slot clear on restore."""
    if isinstance(ticket, list):
        for sub in ticket:
            transfer(spec, batch, sub, save=save, max_written_pos=max_written_pos)
        return

    unpacked = unpack_ticket(ticket)
    if unpacked is None:
        return
    rid, start, end, save_nonce, save_boundary, restore_nonce = unpacked
    nonce = save_nonce if save else restore_nonce
    if (nonce is None or spec.W != _WINDOW or not isinstance(nonce, bytes) or len(nonce) != 32
            or batch.num_reqs <= 0):
        return

    req_ids = getattr(batch, 'req_ids', None) or ()
    if req_batch_idx is None:
        try:
            b_idx = list(req_ids[:batch.num_reqs]).index(rid)
        except ValueError:
            return
    else:
        b_idx = int(req_batch_idx)
        if not (0 <= b_idx < batch.num_reqs) or b_idx >= len(req_ids) or req_ids[b_idx] != rid:
            return

    if int(batch.num_computed_tokens_np[b_idx]) != start or int(batch.seq_lens_np[b_idx]) != end:
        return
    if hasattr(batch, 'query_start_loc_np') and batch.query_start_loc_np is not None:
        q_cnt = int(batch.query_start_loc_np[b_idx + 1] - batch.query_start_loc_np[b_idx])
        if q_cnt != end - start:
            return
    elif batch.num_reqs == 1 and int(batch.num_tokens) != end - start:
        return

    slot = int(batch.idx_mapping_np[b_idx])
    states = spec.req_states
    prompt = int(batch.prefill_len_np[b_idx])
    if (not 0 <= slot < spec.max_slots
            or states.req_id_to_index.get(rid) != slot
            or states.index_to_req_id.get(slot) != rid
            or spec._slot_req_id[slot] != rid
            or int(states.prompt_len.np[slot]) != prompt
            or not 0 <= start < end):
        return

    is_decode_step = end > prompt or bool(getattr(batch, 'num_draft_tokens', 0))
    boundary = save_boundary if save else start
    if boundary < 512:
        return

    if not save:
        # Restore strictly on prefill admissions.
        if (is_decode_step or end > prompt or start >= prompt
                or (end != prompt and not _CHAIN)):
            return
        tokens = states.all_token_ids.np[slot, :boundary]
        if tokens.dtype != np.int32 or tokens.shape != (boundary,) or not tokens.flags.c_contiguous:
            return
        identity = (nonce, boundary, hashlib.sha256(tokens).digest())
        pool = _get_worker_pool(spec)
        saved = pool.get(nonce)
        if saved is not None and saved[0] == identity:
            pool.move_to_end(nonce)
            spec._draft_snapshot = saved
        else:
            fallback = getattr(spec, '_draft_snapshot', None)
            if fallback is not None and fallback[0] == identity:
                saved = fallback
            else:
                logger.warning('[DraftPrefix] miss H=%d: no matching snapshot', boundary)
                return
        _, low, old_k, old_v, old_pos = saved
        spec.k_ring[slot].copy_(old_k, non_blocking=True)
        spec.v_ring[slot].copy_(old_v, non_blocking=True)
        spec.ring_pos[slot].copy_(old_pos, non_blocking=True)
        spec._ctx_start_cpu[slot] = low
        ring_max = getattr(spec, '_ring_max_end_cpu', None)
        if ring_max is not None and slot < len(ring_max):
            ring_max[slot] = boundary
        logger.warning('[DraftPrefix] restored H=%d rows=%d rank=%d', boundary, boundary - low, spec.model.tp_rank)
        return

    # Save path: supports prefill non-final boundary, prefill completion (H_512 <= end),
    # and decode 512-boundary crossing (H_512 <= start).
    if not is_decode_step:
        if not (start < boundary <= end <= prompt) or not (0 <= prompt - boundary < spec.W):
            return
        eff_max = end if max_written_pos is None else max_written_pos
    else:
        if not _DECODE_SAVE or not (boundary <= start < end) or (start - boundary >= spec.W):
            return
        if max_written_pos is None:
            ring_max = getattr(spec, '_ring_max_end_cpu', None)
            eff_max = int(ring_max[slot]) if (ring_max is not None and slot < len(ring_max)) else start
        else:
            eff_max = max_written_pos

    _save_slot_to_pool(spec, slot, boundary, save_nonce, max_written_pos=eff_max)
