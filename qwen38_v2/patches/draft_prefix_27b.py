# SPDX-License-Identifier: Apache-2.0
"""One process-local DFlash2 prefix snapshot per rank (opt in, 310P MRv2).

The scheduler issues a random generation only at the end of a *non-final*
chunk. The suffix has never entered the model. A later admission must hit
that exact boundary in the native cache. No slot, page number, request ID
or API-supplied parameter is a cache key. Never touch KV ownership/refcounts.
With PREFIX_CHAIN, a new admission can restore at the start of a non-final
chunk and publish at its end. It cannot bridge gaps using a previous tail.
"""
from __future__ import annotations

import functools
import hashlib
import logging
import os
import secrets

import numpy as np

logger = logging.getLogger(__name__)
_WINDOW = 2048
_CHAIN = os.getenv('QWEN38_DFLASH2_PREFIX_CHAIN') == '1'


def _generation(scheduler, req, boundary):
    """Return an object-identity witness for this native cache insertion."""
    unit = scheduler.hash_block_size
    if unit <= 0 or boundary % unit or boundary // unit > len(req.block_hashes):
        return None
    digest = req.block_hashes[boundary // unit - 1]
    if not isinstance(digest, bytes) or len(digest) != 32:
        return None
    for manager in scheduler.kv_cache_manager.coordinator.single_type_managers:
        if type(manager).__name__ != 'FullAttentionManager':
            continue
        if boundary % manager.block_size:
            return None
        column = boundary // manager.block_size - 1
        blocks = manager.req_to_blocks.get(req.request_id, ())
        if column >= len(blocks):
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


def _restore_nonce(scheduler, req, output, start):
    new = output.scheduled_new_reqs
    if len(new) != 1 or new[0].req_id != req.request_id or new[0].num_computed_tokens != start:
        return None  # existing request's next chunk is NOT a cache hit
    witness = _generation(scheduler, req, start)
    if witness is None:
        logger.warning('[DraftPrefix] miss H=%d: no native block witness', start)
        return None
    old = getattr(scheduler, '_draft_checkpoint', None)
    if old is None or old[0] is not witness[0] or old[1] is not witness[1]:
        logger.warning('[DraftPrefix] miss H=%d: different generation', start)
        return None
    return old[2]


def _issue(scheduler, output):
    scheduled = output.num_scheduled_tokens
    if (len(scheduled) != 1 or output.scheduled_spec_decode_tokens
            or type(scheduler).__name__ != "LongPrefillScheduler"):
        return
    rid, count = next(iter(scheduled.items()))
    req = scheduler.requests[rid]
    start = req.num_computed_tokens
    end = start + count
    prompt = req.num_prompt_tokens
    if (req.request_id != rid or end > prompt or count <= 0 or prompt <= scheduler.max_num_scheduled_tokens
            or scheduler.connector is not None or scheduler.ec_connector is not None
            or not scheduler.cache_config.enable_prefix_caching
            or getattr(scheduler.cache_config, "prefix_caching_hash_algo", None) not in ('sha256', 'sha256_cbor')
            or req.num_preemptions or req.resumable or req.replay_start or req.session_id is not None
            or req.mm_features or req.lora_request is not None or req.prompt_embeds is not None
            or req.prompt_is_token_ids is not None or req.prefix_cache_hit_limit is not None
            or req.num_tokens != prompt):
        return
    # Validate the old insertion BEFORE replacing the single checkpoint.
    # Failure at either boundary does not authorize or veto the other one.
    restore_nonce = save_nonce = None
    if (end == prompt or _CHAIN) and start >= _WINDOW and prompt - start < _WINDOW:
        restore_nonce = _restore_nonce(scheduler, req, output, start)
    if end >= _WINDOW and 0 < prompt - end < _WINDOW:
        witness = _generation(scheduler, req, end)
        if witness is None:
            logger.warning('[DraftPrefix] miss H=%d: no native block witness', end)
        else:
            save_nonce = secrets.token_bytes(32)
            scheduler._draft_checkpoint = (*witness, save_nonce)
    # SchedulerOutput is internal pickled metadata; never use sampling_params,
    # user-provided extra_args, a session identifier, or a client-provided hash.
    if save_nonce is not None or restore_nonce is not None:
        output._draft_ticket = (rid, start, end, save_nonce, restore_nonce)


def _patch_scheduler(module):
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
    logger.warning('[DraftPrefix] scheduler installed')


def _patch_runner(module):
    cls = module.NPUModelRunner310V2
    orig = cls._prepare_inputs_310p
    if getattr(orig, '_draft_prefix', False):
        return

    @functools.wraps(orig)
    def prepare(self, scheduler_output, batch_desc):
        batch = orig(self, scheduler_output, batch_desc)
        ticket = getattr(scheduler_output, '_draft_ticket', None)
        if ticket is not None:
            batch._draft_ticket = ticket
        return batch

    prepare._draft_prefix = True
    cls._prepare_inputs_310p = prepare
    logger.warning('[DraftPrefix] worker installed')


def install(on_module_imported):
    on_module_imported('vllm.v1.core.sched.scheduler', _patch_scheduler)
    on_module_imported('vllm_ascend._310p.worker.v2.model_runner', _patch_runner)


def transfer(spec, batch, ticket, *, save):
    """Called after projection on save, after mandatory slot clear on restore."""
    import torch

    rid, start, end, save_nonce, restore_nonce = ticket
    nonce = save_nonce if save else restore_nonce
    if (nonce is None or batch.num_reqs != 1 or batch.req_ids[0] != rid
            or batch.num_draft_tokens or batch.num_tokens != end - start
            or int(batch.num_computed_tokens_np[0]) != start or int(batch.seq_lens_np[0]) != end
            or spec.W != _WINDOW or not isinstance(nonce, bytes) or len(nonce) != 32):
        return
    slot = int(batch.idx_mapping_np[0])
    states = spec.req_states
    boundary = end if save else start
    prompt = int(batch.prefill_len_np[0])
    if (not 0 <= slot < spec.max_slots or states.req_id_to_index.get(rid) != slot
            or states.index_to_req_id.get(slot) != rid or spec._slot_req_id[slot] != rid
            or int(states.prompt_len.np[slot]) != prompt or not 0 <= start < end <= prompt
            or boundary < _WINDOW or not 0 < prompt - boundary < spec.W
            or (not save and end != prompt and not _CHAIN)):
        return
    # The 310P staged tensor is CPU-owned. Hash ALL prefix IDs, not just the
    # scheduled suffix in input_ids_cpu; don't retain or log prompt content.
    tokens = states.all_token_ids.np[slot, :boundary]
    if tokens.dtype != np.int32 or tokens.shape != (boundary,) or not tokens.flags.c_contiguous:
        return
    identity = (nonce, boundary, hashlib.sha256(tokens).digest())
    k, v, pos = spec.k_ring[slot], spec.v_ring[slot], spec.ring_pos[slot]
    if save:
        low = max(boundary - spec.W, int(spec._ctx_start_cpu[slot]))
        if low >= boundary:
            return
        # The inactive part of a partial ring may contain unrelated old data;
        # never retain it, even if it would be masked by ring_pos in attention.
        valid = (pos >= low) & (pos < boundary)
        mask = valid.view(1, 1, spec.W, 1)
        spec._draft_snapshot = (identity, low, torch.where(mask, k, 0.),
                                torch.where(mask, v, 0.), torch.where(valid, pos, -1))
        logger.warning('[DraftPrefix] snapshot H=%d rows=%d rank=%d', boundary, boundary - low, spec.model.tp_rank)
    else:
        saved = spec._draft_snapshot
        if saved is None or saved[0] != identity:
            logger.warning('[DraftPrefix] miss H=%d: no matching snapshot', boundary)
            return
        _, low, old_k, old_v, old_pos = saved
        k.copy_(old_k)
        v.copy_(old_v)
        pos.copy_(old_pos)
        spec._ctx_start_cpu[slot] = low
        logger.warning('[DraftPrefix] restored H=%d rows=%d rank=%d', boundary, boundary - low, spec.model.tp_rank)
