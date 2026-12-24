# SPDX-License-Identifier: Apache-2.0
"""Track C1 offline CPU unit tests:
1. 64-slot pinned DRAM LRU draft prefix pool at H_512 (single/multi-chunk prefill & decode).
2. Env-gated draft lm_head Static Top-48K + dynamic request-context vocab pruning + lossless SparseDraftProbs.
3. Env-gated CPU SuffixDecoding hybrid drafter (DFlash2 bypass, cooldown, async guard, DDTree injection).
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen38_v2.patches import (
    dflash2_opt_27b as draft,
    draft_prefix_27b as history,
    sampling_27b_310p as sampling,
    suffix_decoding_27b as suffix_mod,
)


class _SchedulerBase:
    def _update_after_schedule(self, scheduler_output):
        for rid, n in scheduler_output.num_scheduled_tokens.items():
            self.requests[rid].num_computed_tokens += n

    def _free_request(self, request):
        hook = getattr(self, "_on_free_hook", None)
        if callable(hook):
            hook(request)


class LongPrefillScheduler(_SchedulerBase):
    pass


class FullAttentionManager:
    pass


class _RunnerBase:
    def _prepare_inputs_310p(self, scheduler_output, batch_desc):
        return batch_desc

    def execute_model(self, scheduler_output):
        return scheduler_output


class TestDraftPrefix64SlotLRU(unittest.TestCase):
    """Multi-salt, multi-turn, single-chunk incremental prefill, merged tail & decode H_512 tests."""

    def setUp(self):
        self.W = 2048
        self.B = 512
        self.max_len = 40960
        history._patch_scheduler(NS(Scheduler=_SchedulerBase))
        history._patch_runner(NS(NPUModelRunner310V2=_RunnerBase))
        self.enterContext(patch.object(draft, "_DRAFT_PREFIX", history))

        self.manager = mgr = FullAttentionManager()
        mgr.block_size = self.B
        mgr.kv_cache_group_id = 3
        mgr.req_to_blocks = {}
        self._live_blocks: dict[tuple[bytes, int], Any] = {}
        mgr.block_pool = NS(
            cached_block_hash_to_block=NS(
                contain=lambda key, bid: (key, bid) in self._live_blocks
            )
        )

        self.scheduler = sch = LongPrefillScheduler()
        sch.kv_cache_manager = NS(coordinator=NS(single_type_managers=(mgr,)))
        sch.hash_block_size = self.B
        sch.max_num_scheduled_tokens = 4096
        sch.connector = sch.ec_connector = None
        sch.cache_config = NS(enable_prefix_caching=True, prefix_caching_hash_algo="sha256")
        sch.requests = {}

        self.spec = s = draft.DFlash2Speculator310P.__new__(draft.DFlash2Speculator310P)
        s.device, s.enable_ctx_views, s.enable_prob_draft = "cpu", True, False
        s.W, s.max_slots, s.num_spec_tokens, s.block_size, s.K = self.W, 4, 7, 8, 16
        s._graphs_contig, s._graphs_indexed, s._graph_sizes = {}, {}, []
        s._ctx_graphs, s._slot_bases = {}, None
        s._sampler_ref = None
        s.suffix_drafter = None
        s._slot_dyn_weight = None
        s._slot_is_prob = torch.zeros((4, 8), dtype=torch.int32)
        s._ctx_start_cpu = np.zeros(4, dtype=np.int32)
        s._ring_max_end_cpu = np.zeros(4, dtype=np.int32)
        s.k_ring = torch.zeros((4, 1, 1, self.W, 16), dtype=torch.float16)
        s.v_ring = torch.zeros_like(s.k_ring)
        s.ring_pos = torch.full((4, self.W), -1, dtype=torch.int32)
        s._meta_cpu = torch.zeros((2, 4), dtype=torch.int64)
        s._meta_gpu = torch.zeros_like(s._meta_cpu)
        s._q_offs = torch.arange(8, dtype=torch.int32).unsqueeze(0)
        s._q_ids_buf = torch.zeros((4, 8), dtype=torch.int64)
        s.req_states = NS(
            req_id_to_index={},
            index_to_req_id={},
            prompt_len=NS(np=np.zeros(4, dtype=np.int32)),
            all_token_ids=NS(np=np.zeros((4, self.max_len), dtype=np.int32)),
        )
        self.last_visible = 0
        self._next_bid = 100

        def project(aux, pos, token_indices=None):
            src = aux[0][token_indices if token_indices is not None else slice(None)]
            k = src.reshape(1, 1, len(pos), 16)
            return k, k + 1.0

        def forward(q_ids, q_pos, k, v, mask):
            self.last_visible = int((mask == 0).sum())
            return torch.zeros((q_ids.shape[0], 7, 16), dtype=torch.float16)

        s.model = NS(
            tp_rank=0,
            vocab_size=248320,
            _vocab_prune_enabled=False,
            project_context_kv=project,
            forward_blocks=forward,
            compute_candidates_and_scores=lambda *a, **kw: (
                torch.zeros((1, 7, 16), dtype=torch.int32),
                torch.zeros((1, 7, 16, 16), dtype=torch.float32),
            ),
        )
        s._walk_selector_path_npu = lambda *a: (torch.zeros((1, 7), dtype=torch.int64), None, None)
        s.reset_state()
        self.runner = _RunnerBase()
        self.runner.speculator = s

    def _make_tokens(self, salt_idx: int, length: int) -> np.ndarray:
        base = np.arange(length, dtype=np.int32)
        return ((base * 131 + salt_idx * 9973) % 240000).astype(np.int32)

    def _ensure_blocks(self, salt: str, tokens: np.ndarray, up_to: int, block_map: dict[tuple[str, int], Any]) -> tuple[list[bytes], list[Any]]:
        n_full = up_to // self.B
        hashes: list[bytes] = []
        blocks: list[Any] = []
        grp_bytes = self.manager.kv_cache_group_id.to_bytes(4, "big")
        for col in range(n_full):
            boundary = (col + 1) * self.B
            dig = hashlib.sha256(salt.encode() + tokens[:boundary].tobytes()).digest()
            hashes.append(dig)
            b_key = (salt, boundary)
            blk = block_map.get(b_key)
            if blk is None:
                self._next_bid += 1
                full_key = bytes(bytearray(dig + grp_bytes))
                blk = NS(
                    is_null=False,
                    block_id=self._next_bid,
                    ref_cnt=1,
                    block_hash=full_key,
                    block_hash_num_tokens=boundary,
                )
                block_map[b_key] = blk
                self._live_blocks[(full_key, blk.block_id)] = blk
            blocks.append(blk)
        return hashes, blocks

    def _run_prefill_or_decode(
        self,
        rid: str,
        slot: int,
        tokens: np.ndarray,
        start: int,
        end: int,
        prompt: int,
        hashes: list[bytes],
        blocks: list[Any],
        *,
        new: bool,
        is_decode: bool = False,
        finished_ids: set[str] | None = None,
    ):
        num_tokens_req = max(prompt, end) if is_decode else prompt
        req = NS(
            request_id=rid,
            num_computed_tokens=start,
            num_prompt_tokens=prompt,
            num_tokens=num_tokens_req,
            num_preemptions=0,
            replay_start=0,
            resumable=False,
            session_id=None,
            mm_features=[],
            lora_request=None,
            prompt_embeds=None,
            prompt_is_token_ids=None,
            prefix_cache_hit_limit=None,
            block_hashes=hashes,
        )
        self.scheduler.requests[rid] = req
        self.manager.req_to_blocks[rid] = blocks
        out = NS(
            num_scheduled_tokens={rid: end - start},
            scheduled_spec_decode_tokens={rid: [-1] * 7} if is_decode else {},
            scheduled_new_reqs=[NS(req_id=rid, num_computed_tokens=start)] if new else [],
            finished_req_ids=finished_ids or set(),
        )
        self.scheduler._update_after_schedule(out)
        wire_out = pickle.loads(pickle.dumps(out))
        self.runner.execute_model(wire_out)

        s = self.spec
        s.req_states.req_id_to_index[rid] = slot
        s.req_states.index_to_req_id[slot] = rid
        s.req_states.prompt_len.np[slot] = prompt
        s.req_states.all_token_ids.np[slot, : len(tokens)] = tokens
        if wire_out.scheduled_new_reqs:
            s.add_request(slot)

        n = end - start
        pos = torch.arange(start, end, dtype=torch.int32)
        batch = NS(
            num_reqs=1,
            num_tokens=n,
            num_draft_tokens=7 if is_decode else 0,
            req_ids=[rid],
            query_start_loc_np=np.array([0, n]),
            query_start_loc=torch.tensor([0, n]),
            idx_mapping=torch.tensor([slot]),
            idx_mapping_np=np.array([slot]),
            positions=pos,
            seq_lens_np=np.array([end]),
            prefill_len_np=np.array([prompt]),
            num_computed_tokens_np=np.array([start]),
        )
        batch = self.runner._prepare_inputs_310p(wire_out, batch)
        vals = ((pos % 991) + 1).to(torch.float16)[:, None].repeat(1, 16)
        z = torch.zeros(4, dtype=torch.int32)
        s.propose(batch, None, None, None, [vals], z[:1], z[:1], z, z, None, None)
        return req, wire_out

    def test_single_chunk_incremental_prefill_and_20k_merged_tail_full_2048_rows(self):
        bmap: dict[tuple[str, int], Any] = {}
        # 1) 20K merged tail chunk [16384, 20000) = 3616 rows -> H_512 = 19968 must capture FULL 2048 rows!
        toks_20k = self._make_tokens(1, 20500)
        hashes, blocks = self._ensure_blocks("salt-20k", toks_20k, 20000, bmap)
        self._run_prefill_or_decode("c20k", 0, toks_20k[:20000], 16384, 20000, 20000, hashes, blocks, new=False)
        self.spec.on_requests_finished(["c20k"])

        snap = self.spec._draft_snapshot
        self.assertIsNotNone(snap)
        ident, low, kh, vh, ph = snap
        self.assertEqual((ident[1], low), (19968, 19968 - self.W))
        self.assertTrue(torch.equal(ph.sort().values, torch.arange(19968 - self.W, 19968, dtype=torch.int32)))
        self.assertTrue(torch.equal(kh, (((ph % 991) + 1).to(torch.float16)[:, None].expand_as(kh))))

        # Warm follow-up hitting 19968 with 100 new tokens -> visible = 2048!
        hashes_w, blocks_w = self._ensure_blocks("salt-20k", toks_20k, 20068, bmap)
        self._run_prefill_or_decode("w20k", 2, toks_20k[:20068], 19968, 20068, 20068, hashes_w, blocks_w, new=True)
        self.assertEqual(self.last_visible, self.W)
        self.spec.on_requests_finished(["w20k"])

        # 2) Single-chunk incremental prefill: seed 30720, then single chunk [30720, 33107) (2387 rows, H_512=32768)
        toks_33k = self._make_tokens(2, 34000)
        h0, b0 = self._ensure_blocks("salt-33k", toks_33k, 30800, bmap)
        self._run_prefill_or_decode("turn1", 1, toks_33k[:30800], 30800 - 3000, 30800, 30800, h0, b0, new=False)
        self.spec.on_requests_finished(["turn1"])

        h1, b1 = self._ensure_blocks("salt-33k", toks_33k, 33107, bmap)
        self._run_prefill_or_decode("turn2", 3, toks_33k[:33107], 30720, 33107, 33107, h1, b1, new=True)
        self.spec.on_requests_finished(["turn2"])

        # Verify H_512 = 32768 captured full 2048 rows [30720, 32768) without tail [32768, 33107) overwriting!
        h2, b2 = self._ensure_blocks("salt-33k", toks_33k, 32900, bmap)
        self._run_prefill_or_decode("turn3", 0, toks_33k[:32900], 32768, 32900, 32900, h2, b2, new=True)
        self.assertEqual(self.last_visible, self.W)

    def test_multi_salt_interleaved_4_tenants_rolling_turns_and_lru_reuse(self):
        bmap: dict[tuple[str, int], Any] = {}
        salts = [f"tenant-salt-{i}" for i in range(4)]
        docs = [self._make_tokens(10 + i, 39000) for i in range(4)]
        # Non-256-aligned rolling multi-turn increments (<2048 restores H_512; >=2048 fills full W fresh & saves new H_512)
        turn_prompts = [30850, 32311, 33893, 35387]
        prev_h512 = [0] * 4
        restored_hits = 0

        for t_idx, p_len in enumerate(turn_prompts):
            for s_idx, salt in enumerate(salts):
                rid = f"req-s{s_idx}-t{t_idx}"
                slot = (s_idx + t_idx) % 4
                toks = docs[s_idx][:p_len]
                hashes, blocks = self._ensure_blocks(salt, toks, p_len, bmap)
                start = 26624 if t_idx == 0 else prev_h512[s_idx]
                _, wire_out = self._run_prefill_or_decode(
                    rid, slot, toks, start, p_len, p_len, hashes, blocks, new=(t_idx > 0)
                )
                if t_idx > 0:
                    unpacked = history.unpack_ticket(getattr(wire_out, "_draft_ticket", None))
                    self.assertIsNotNone(unpacked)
                    self.assertIsNotNone(unpacked[5])  # restore_nonce present
                    self.assertEqual(self.last_visible, self.W)
                    restored_hits += 1
                self.spec.on_requests_finished([rid])
                prev_h512[s_idx] = (p_len // self.B) * self.B

        self.assertEqual(restored_hits, 12)  # 12/12 = 100% multi-tenant multi-turn restore rate!
        self.assertEqual(len(self.spec._draft_pool), 16)

        # Cross-salt attempt on tenant-0's boundary must miss
        wrong_hashes, wrong_blocks = self._ensure_blocks("attacker-salt", docs[0][:38100], 38100, bmap)
        _, bad_out = self._run_prefill_or_decode(
            "cross-salt", 1, docs[0][:38100], prev_h512[0], 38100, 38100, wrong_hashes[: prev_h512[0] // self.B], wrong_blocks, new=True
        )
        u_bad = history.unpack_ticket(getattr(bad_out, "_draft_ticket", None))
        self.assertTrue(u_bad is None or u_bad[5] is None)

        # LRU capacity cap & host DRAM buffer recycling check
        with patch.dict(os.environ, {"QWEN38_DFLASH2_PREFIX_SLOTS": "6"}):
            self.spec.reset_state()
            self.scheduler._draft_checkpoints.clear()
            for step in range(9):
                plen = 4096 + step * 512 + 80
                toks_s = self._make_tokens(99, plen)
                hs, bs = self._ensure_blocks(f"lru-{step}", toks_s, plen, bmap)
                self._run_prefill_or_decode(f"lru-r{step}", step % 4, toks_s, plen - 2100, plen, plen, hs, bs, new=False)
                self.spec.on_requests_finished([f"lru-r{step}"])
            self.assertEqual(len(self.spec._draft_pool), 6)
            self.assertEqual(len(self.scheduler._draft_checkpoints), 6)

    def test_decode_crossing_and_finish_post_free_witness_and_unforwarded_bonus_guard(self):
        bmap: dict[tuple[str, int], Any] = {}
        toks = self._make_tokens(77, 4200)
        # Turn 1 prefill 2900 tokens -> saves H_512 = 2560
        h_pre, b_pre = self._ensure_blocks("salt-dec", toks, 2900, bmap)
        self._run_prefill_or_decode("dec1", 1, toks[:2900], 512, 2900, 2900, h_pre, b_pre, new=False)

        # Decode steps advance through [2900..3148), crossing H_512 = 3072 -> saves H_512 = 3072 mid-decode!
        for d_start in range(2900, 3140, 8):
            self._run_prefill_or_decode(
                "dec1", 1, toks[: d_start + 8], d_start, d_start + 8, 2900, h_pre, b_pre, new=False, is_decode=True
            )
        h_mid, b_mid = self._ensure_blocks("salt-dec", toks, 3148, bmap)
        self._run_prefill_or_decode("dec1", 1, toks[:3148], 3140, 3148, 2900, h_mid, b_mid, new=False, is_decode=True)
        self.assertEqual(self.spec._draft_snapshot[0][1], 3072)

        # Advance ring KV continuously through 3148..3588 on remaining decode steps
        h_pre_end, b_pre_end = self._ensure_blocks("salt-dec", toks, 3400, bmap)
        for d_start in range(3148, 3580, 8):
            self._run_prefill_or_decode(
                "dec1", 1, toks[: d_start + 8], d_start, d_start + 8, 2900, h_pre_end, b_pre_end, new=False, is_decode=True
            )
        req_fin, _ = self._run_prefill_or_decode(
            "dec1", 1, toks[:3588], 3580, 3588, 2900, h_pre_end, b_pre_end, new=False, is_decode=True
        )

        # Case A: If num_tokens == 3584, index 3583 is un-forwarded bonus token -> MUST NOT capture 3584!
        req_guard = NS(**vars(req_fin))
        req_guard.num_computed_tokens = 3584
        req_guard.num_tokens = 3584
        h_3584, b_3584 = self._ensure_blocks("salt-dec", toks, 3584, bmap)
        req_guard.block_hashes = h_3584
        self.manager.req_to_blocks["dec1"] = b_3584
        self.scheduler._draft_req_saved["dec1"] = 3072
        self.scheduler._free_request(req_guard)
        self.assertFalse(bool(getattr(self.scheduler, "_draft_pending_finish", None)))

        # Case B: num_tokens == 3585 (all 0..3583 target-forwarded!) & orig_free caches block 3584 then drops ref_cnt->0
        self._live_blocks.pop((b_3584[-1].block_hash, b_3584[-1].block_id), None)
        b_3584[-1].block_hash = None

        def real_free(r):
            # Simulate vLLM caching final full block during _free_request and releasing req_to_blocks
            dig = r.block_hashes[3584 // self.B - 1]
            key = bytes(bytearray(dig + self.manager.kv_cache_group_id.to_bytes(4, "big")))
            b_3584[-1].block_hash = key
            b_3584[-1].ref_cnt = 0
            self._live_blocks[(key, b_3584[-1].block_id)] = b_3584[-1]
            self.manager.req_to_blocks.pop(r.request_id, None)

        req_fin.num_computed_tokens = 3584
        req_fin.num_tokens = 3585
        req_fin.block_hashes = h_3584
        self.manager.req_to_blocks["dec1"] = list(b_3584)
        self.scheduler._draft_req_saved["dec1"] = 3072
        self.scheduler._on_free_hook = real_free
        try:
            self.scheduler._free_request(req_fin)
        finally:
            self.scheduler._on_free_hook = None

        self.assertEqual(len(self.scheduler._draft_pending_finish), 1)
        # Next turn hits cached 3584 (touching ref_cnt back to 1) while delivering finished_req_ids={'dec1'}!
        b_3584[-1].ref_cnt = 1
        h_t2, b_t2 = self._ensure_blocks("salt-dec", toks, 3720, bmap)
        self._run_prefill_or_decode(
            "dec2", 2, toks[:3720], 3584, 3720, 3720, h_t2, b_t2, new=True, finished_ids={"dec1"}
        )
        self.spec.on_requests_finished(["dec1"])
        self.assertEqual(self.last_visible, self.W)

    def test_track_b_post_schedule_tail_merge_ticket_reconciliation(self):
        """Simulate v7_long_prefill merging tail after super().schedule() (#59 & #62 Finding B)."""
        bmap: dict[tuple[str, int], Any] = {}
        # Case 1: check_v5_prefix_isolation prompt=6879 (chunk 2 scheduled 4096->6656, then tail=223 merged -> 6879)
        toks = self._make_tokens(55, 10000)
        hashes, blocks = self._ensure_blocks("salt-iso", toks, 6879, bmap)
        req = NS(
            request_id="iso0",
            num_computed_tokens=4096,
            num_prompt_tokens=6879,
            num_tokens=6879,
            num_preemptions=0,
            replay_start=0,
            resumable=False,
            session_id=None,
            mm_features=[],
            lora_request=None,
            prompt_embeds=None,
            prompt_is_token_ids=None,
            prefix_cache_hit_limit=None,
            block_hashes=hashes,
        )
        self.scheduler.requests["iso0"] = req
        self.manager.req_to_blocks["iso0"] = blocks
        out = NS(
            num_scheduled_tokens={"iso0": 2560},  # [4096, 6656) inside super().schedule()
            scheduled_spec_decode_tokens={},
            scheduled_new_reqs=[],
            finished_req_ids=set(),
        )
        self.scheduler._update_after_schedule(out)
        # Ticket before tail merge is 5-tuple ending at 6656
        self.assertEqual(len(out._draft_ticket), 5)
        self.assertEqual(out._draft_ticket[2], 6656)

        # Now v7_long_prefill._try_merge_tail_into_output merges tail=223 -> 2783!
        out.num_scheduled_tokens["iso0"] = 2783
        req.num_computed_tokens = 6879
        wire_out = pickle.loads(pickle.dumps(out))

        s = self.spec
        s.req_states.req_id_to_index["iso0"] = 0
        s.req_states.index_to_req_id[0] = "iso0"
        s.req_states.prompt_len.np[0] = 6879
        s.req_states.all_token_ids.np[0, :6879] = toks[:6879]
        pos = torch.arange(4096, 6879, dtype=torch.int32)
        batch = NS(
            num_reqs=1,
            num_tokens=2783,
            num_draft_tokens=0,
            req_ids=["iso0"],
            query_start_loc_np=np.array([0, 2783]),
            query_start_loc=torch.tensor([0, 2783]),
            idx_mapping=torch.tensor([0]),
            idx_mapping_np=np.array([0]),
            positions=pos,
            seq_lens_np=np.array([6879]),
            prefill_len_np=np.array([6879]),
            num_computed_tokens_np=np.array([4096]),
        )
        batch = self.runner._prepare_inputs_310p(wire_out, batch)
        # Reconciled to 6-tuple (rid, 4096, 6879, save_nonce, 6656, None)!
        self.assertEqual(len(batch._draft_ticket), 6)
        self.assertEqual((batch._draft_ticket[2], batch._draft_ticket[4]), (6879, 6656))
        vals = ((pos % 991) + 1).to(torch.float16)[:, None].repeat(1, 16)
        z = torch.zeros(4, dtype=torch.int32)
        s.propose(batch, None, None, None, [vals], z[:1], z[:1], z, z, None, None)
        s.on_requests_finished(["iso0"])

        # Case 1 warm follow-up at 6656 restores FULL 2048 rows!
        self._run_prefill_or_decode("iso1", 2, toks[:6879], 6656, 6879, 6879, hashes, blocks, new=True)
        self.assertEqual(self.last_visible, self.W)

        # Audit #89 Catch B regression: Case 1 decodes 6879 -> 6887 and frees; MUST NOT overwrite
        # (block_6656, key_6656) and shrink H=6656 from 2048 rows down to 1817 rows!
        req_iso1, out_dec1 = self._run_prefill_or_decode(
            "iso1", 2, toks[:6887], 6879, 6887, 6879, hashes, blocks, new=False, is_decode=True
        )
        self.assertFalse(hasattr(out_dec1, "_draft_ticket"))
        req_iso1.num_computed_tokens = 6887
        req_iso1.num_tokens = 6888
        self.scheduler._free_request(req_iso1)
        self.assertFalse(bool(getattr(self.scheduler, "_draft_pending_finish", None)))
        s.on_requests_finished(["iso1"])

        # Case 2 (salt-b, Catch A): misses salt-iso, saves salt-b without evicting salt-iso from 64-slot LRU pool
        toks_b = self._make_tokens(56, 10000)
        hashes_b, blocks_b = self._ensure_blocks("salt-iso-b", toks_b, 6879, bmap)
        self._run_prefill_or_decode("iso2", 1, toks_b[:6879], 4096, 6879, 6879, hashes_b, blocks_b, new=False)
        s.on_requests_finished(["iso2"])

        # Even if another request with no prior req_saved decodes across 6656 (6500 -> 6887), existing witness is preserved
        req_late, out_late = self._run_prefill_or_decode(
            "iso_late", 3, toks[:6887], 6879, 6887, 6500, hashes, blocks, new=False, is_decode=True
        )
        self.assertFalse(hasattr(out_late, "_draft_ticket"))
        req_late.num_computed_tokens = 6887
        req_late.num_tokens = 6888
        self.scheduler._free_request(req_late)
        self.assertFalse(bool(getattr(self.scheduler, "_draft_pending_finish", None)))
        s.on_requests_finished(["iso_late"])

        # Case 3 (return to salt-iso): still restores FULL 2048 rows (not 1817 and not evicted by salt-b)!
        self._run_prefill_or_decode(
            "iso3", 0, toks[:6879], 6656, 6879, 6879, hashes, blocks, new=True, finished_ids={"iso1", "iso2", "iso_late"}
        )
        self.assertEqual(self.last_visible, self.W)

    def test_finish_ticket_reuses_inference_mode_pool_buffer_without_crash(self):
        with patch.dict(os.environ, {"QWEN38_DFLASH2_PREFIX_SLOTS": "1"}):
            s = self.spec
            boundary = 4096
            toks = self._make_tokens(99, boundary + 4)
            s.req_states.all_token_ids.np[0, : len(toks)] = toks
            s.req_states.req_id_to_index = {"r_inf": 0}
            s.req_states.index_to_req_id = {0: "r_inf"}
            s._slot_req_id = ["r_inf", None, None, None]
            s._ctx_start_cpu[0] = 0
            s._ring_max_end_cpu[0] = boundary
            with torch.inference_mode():
                s.k_ring = torch.ones_like(s.k_ring)
                s.v_ring = torch.full_like(s.v_ring, 2.0)
                s.ring_pos = torch.arange(boundary - self.W, boundary, dtype=torch.int32).repeat(4, 1)
                history._save_slot_to_pool(s, 0, boundary, b"a" * 32)
            self.assertFalse(torch.is_inference_mode_enabled())
            out = NS(_draft_finish_tickets=[("r_inf", boundary, b"b" * 32)])
            self.runner.execute_model(out)
            _, _, kh, vh, ph = s._draft_pool[b"b" * 32]
            self.assertFalse(kh.is_inference())
            self.assertFalse(vh.is_inference())
            self.assertFalse(ph.is_inference())


class TestDraftVocabPruningAndLosslessSparse(unittest.TestCase):
    """Tests Static Top-48K + dynamic request-context lm_head pruning & exact SparseDraftProbs losslessness."""

    def _build_synthetic_model(self, *, is_w8a8: bool, transposed: bool = False, vocab_size: int = 512, prune_budget: int = 128):
        torch.manual_seed(1234)
        h_dim = 32
        k = 16
        m = draft.DFlash2ModelOpt310P.__new__(draft.DFlash2ModelOpt310P)
        m.device = torch.device("cpu")
        m.hidden_size = h_dim
        m.vocab_size = vocab_size
        m.selector_top_k = k
        m.selector_rank = 8
        m.mask_token_id = vocab_size - 3
        m.tp_rank = 0
        m.tp_size = 1
        m._cast_ids_via_i32 = True
        m.output_multiplier = 1.0
        m.logit_softcap = None
        m.pred_codebook = torch.randn(vocab_size, 8, dtype=torch.float16) * 0.2
        m.succ_codebook = torch.randn(vocab_size, 8, dtype=torch.float16) * 0.2
        # Give tokens [60..80) high codebook priority, leave [200..260) low priority (pruned out of static!)
        m.pred_codebook[200:260].zero_()
        m.succ_codebook[200:260].zero_()
        m.pred_codebook[60:80] *= 8.0
        m.sel_hidden_proj_w = torch.randn(8, h_dim, dtype=torch.float32) * 0.1

        num_pad = 16
        shard_w = vocab_size + num_pad
        shard_indices = NS(
            num_org_vocab_padding=num_pad,
            org_vocab_start_index=0,
            org_vocab_end_index=vocab_size,
        )
        if is_w8a8:
            w_i8 = torch.randint(-90, 90, (shard_w, h_dim), dtype=torch.int8)
            ws = (torch.rand(shard_w, dtype=torch.float32) * 0.03 + 0.005).contiguous()
            w_param = w_i8.transpose(0, 1) if transposed else w_i8

            def apply_w8(layer, flat_h):
                hf = flat_h.to(torch.float32)
                ps = (hf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).to(torch.float32)
                qx = torch.clamp(torch.round(hf / ps.unsqueeze(1)), -127, 127).to(torch.int8)
                dots = torch.matmul(qx.to(torch.int32), w_i8.to(torch.int32).transpose(0, 1)).to(torch.float32)
                return (dots * ws.unsqueeze(0) * ps.unsqueeze(1)).to(torch.float16)

            m.lm_head = NS(weight=w_param, weight_scale=ws, bias=None, shard_indices=shard_indices, quant_method=NS(apply=apply_w8))
        else:
            w_fp16 = (torch.randn(shard_w, h_dim, dtype=torch.float16) * 0.2).contiguous()
            bias = (torch.randn(shard_w, dtype=torch.float16) * 0.05).contiguous()
            m.lm_head = NS(weight=w_fp16, weight_scale=None, bias=bias, shard_indices=shard_indices, quant_method=None)

        m._init_pruned_lm_head(prune_budget=prune_budget)
        return m

    def test_pruned_static_and_dynamic_context_recovery_w8a8_and_fp16(self):
        fake_tp = NS(world_size=1, rank_in_group=0)
        vllm_dist = NS(parallel_state=NS(get_tp_group=lambda: fake_tp))
        with patch.dict(
            sys.modules,
            {"vllm": NS(distributed=vllm_dist), "vllm.distributed": vllm_dist, "vllm.distributed.parallel_state": vllm_dist.parallel_state},
        ):
            for is_w8a8, transposed in ((False, False), (True, False), (True, True)):
                with self.subTest(is_w8a8=is_w8a8, transposed=transposed):
                    m = self._build_synthetic_model(is_w8a8=is_w8a8, transposed=transposed, vocab_size=576, prune_budget=128)
                    self.assertTrue(m._vocab_prune_enabled)
                    self.assertEqual(m._pruned_local_size, 128)
                    # Special tail & mask_token_id must always be retained in static set
                    self.assertTrue(bool(m._pruned_in_static_np[m.mask_token_id]))
                    self.assertTrue(bool(m._pruned_in_static_np[575]))

                    # Pick two rare pruned-out tokens (outside static Top-128)
                    pruned_out = [tid for tid in range(200, 255) if not m._pruned_in_static_np[tid]]
                    self.assertGreaterEqual(len(pruned_out), 4)
                    rare_a, rare_b = pruned_out[0], pruned_out[1]

                    # Craft hidden states strongly aligned with rare_a (batch 0) and rare_b (batch 1)
                    rows_ab, _ = m.extract_dynamic_lm_rows_cpu([rare_a, rare_b])
                    spec_h = torch.randn(2, 7, m.hidden_size, dtype=torch.float16) * 0.05
                    spec_h[0, 2] = rows_ab[0] * 6.0
                    spec_h[1, 5] = rows_ab[1] * 6.0
                    anchors = torch.tensor([10, 20], dtype=torch.int64)

                    # Without dynamic context cache, rare_a and rare_b are absent
                    c_static, _ = m.compute_candidates_and_scores(spec_h, anchors)
                    self.assertNotIn(rare_a, c_static[0, 2].tolist())
                    self.assertNotIn(rare_b, c_static[1, 5].tolist())

                    # Attach speculator dynamic context buffer and ingest context containing rare_a & rare_b
                    s = draft.DFlash2Speculator310P.__new__(draft.DFlash2Speculator310P)
                    s.device, s.max_slots, s.model = torch.device("cpu"), 4, m
                    s._init_dynamic_vocab_buffers(dyn_cap=16)
                    ctx_np = np.zeros((4, 64), dtype=np.int32)
                    ctx_np[0, :40] = np.concatenate((np.arange(1, 21), np.full(20, rare_a)))
                    ctx_np[2, :10] = np.array([5, 6, rare_b, 7, 8, 9, 10, 11, 12, 13], dtype=np.int32)
                    s.req_states = NS(all_token_ids=NS(np=ctx_np))
                    s._sync_slot_dynamic_vocab(0, 40)
                    s._sync_slot_dynamic_vocab(2, 10)

                    slots_t = torch.tensor([0, 2], dtype=torch.int64)
                    c_dyn, sc_dyn = m.compute_candidates_and_scores(
                        spec_h,
                        anchors,
                        s._slot_dyn_weight.index_select(0, slots_t),
                        s._slot_dyn_bias.index_select(0, slots_t),
                        s._slot_dyn_ids.index_select(0, slots_t),
                    )
                    self.assertIn(rare_a, c_dyn[0, 2].tolist())
                    self.assertIn(rare_b, c_dyn[1, 5].tolist())
                    # Verify all K=16 candidates per position are strictly unique valid token IDs
                    for b_i in range(2):
                        for s_i in range(7):
                            row_list = c_dyn[b_i, s_i].tolist()
                            self.assertEqual(len(set(row_list)), 16)
                            self.assertTrue(all(0 <= x < m.vocab_size for x in row_list))

                    # Test ring wrap-around eviction when >16 distinct rare tokens arrive incrementally
                    extra_rares = [tid for tid in range(200, 258) if not m._pruned_in_static_np[tid]][:20]
                    ctx_wrap = np.zeros((4, 128), dtype=np.int32)
                    ctx_wrap[1, : len(extra_rares)] = np.array(extra_rares, dtype=np.int32)
                    s.req_states = NS(all_token_ids=NS(np=ctx_wrap))
                    for step_end in range(1, len(extra_rares) + 1):
                        s._sync_slot_dynamic_vocab(1, step_end)
                    self.assertEqual(int(s._dyn_slot_counts[1]), 16)
                    self.assertEqual(len(s._dyn_slot_sets[1]), 16)
                    self.assertTrue(set(extra_rares[-16:]) == s._dyn_slot_sets[1])

    def test_pruned_sparse_draft_probs_preserves_exact_target_distribution(self):
        """Prove analytically & empirically that pruned SparseDraftProbs rejection is 100% lossless."""
        vllm_dist = NS(parallel_state=NS(get_tp_group=lambda: NS(world_size=1, rank_in_group=0)))
        with patch.dict(sys.modules, {"vllm": NS(distributed=vllm_dist), "vllm.distributed": vllm_dist, "vllm.distributed.parallel_state": vllm_dist.parallel_state}):
            m = self._build_synthetic_model(is_w8a8=False, vocab_size=128, prune_budget=32)
            s = draft.DFlash2Speculator310P.__new__(draft.DFlash2Speculator310P)
            s.device, s.max_slots, s.block_size, s.num_spec_tokens, s.K = torch.device("cpu"), 2, 8, 7, 16
            s.enable_prob_draft = True
            s.model = m
            s._slot_cand_ids = torch.zeros((2, 8, 16), dtype=torch.int32)
            s._slot_draft_probs = torch.zeros((2, 8, 16), dtype=torch.float32)
            s._slot_draft_tokens = torch.full((2, 8), -1, dtype=torch.int32)
            s._slot_is_prob = torch.zeros((2, 8), dtype=torch.int32)
            s._init_dynamic_vocab_buffers(dyn_cap=16)

            spec_h = torch.randn(1, 7, m.hidden_size, dtype=torch.float16)
            cand_ids, scores = m.compute_candidates_and_scores(
                spec_h, torch.tensor([3]), s._slot_dyn_weight[:1], s._slot_dyn_bias[:1], s._slot_dyn_ids[:1]
            )
            fake_sampler = NS(
                _temperature_np=np.array([0.8, 0.8], dtype=np.float32),
                _top_k_np=np.array([10, 10], dtype=np.int32),
                _top_p_np=np.array([0.92, 0.92], dtype=np.float32),
                _qwen38_cpu_rngs={0: np.random.default_rng(777)},
            )
            dt, dp, ip = s._walk_selector_path_npu(
                cand_ids, scores, np.array([0], dtype=np.int32), fake_sampler, np.array([False])
            )
            self.assertEqual(int(ip[0].item()), 1)
            self.assertAlmostEqual(float(dp[0, 0].sum().item()), 1.0, places=6)
            s._store_sparse_draft_probs(torch.tensor([0]), cand_ids, dp, dt, ip)
            sp = s.get_sparse_draft_probs(
                NS(num_reqs=1, cu_num_logits_np=np.array([0, 8]), idx_mapping_np=np.array([0]), idx_mapping=torch.tensor([0])),
                8,
            )
            self.assertIsNotNone(sp)

            # Analytical single-step distribution identity across ALL 128 target tokens
            # (including the 96 pruned tokens where q(v) == 0!)
            rng = np.random.default_rng(2026)
            raw_p = rng.exponential(scale=1.0, size=128)
            # Boost pruned tokens [70..95) so target heavily favors tokens invisible to pruned draft lm_head!
            raw_p[70:95] *= 5.0
            p_target = (raw_p / raw_p.sum()).astype(np.float64)

            c_row = sp.cand_ids[0].numpy()
            q_row = sp.cand_probs[0].numpy().astype(np.float64)
            q_row /= q_row.sum()
            q_full = np.zeros(128, dtype=np.float64)
            for cid, qv in zip(c_row, q_row):
                q_full[int(cid)] += qv
            q_full /= q_full.sum()

            # Exact law of SparseDraftProbs rejection sampling:
            accept_mass = np.minimum(p_target, q_full)
            reject_prob = 1.0 - float(accept_mass.sum())
            residual = np.maximum(0.0, p_target - q_full)
            emitted_law = accept_mass + (reject_prob * (residual / residual.sum()) if reject_prob > 1e-12 else 0.0)
            np.testing.assert_allclose(emitted_law, p_target, rtol=1e-12, atol=1e-12)

            # End-to-end empirical verification through sampling._rejection_sample_with_sparse_cpu
            n_trials = 12000
            counts = np.zeros(128, dtype=np.int64)
            ids_all = np.arange(128, dtype=np.int32)
            p_f32 = p_target.astype(np.float32)
            c_ids_2d = np.tile(c_row, (2, 1))
            c_probs_2d = np.tile(q_row.astype(np.float32), (2, 1))
            for _ in range(n_trials):
                d_tok = int(rng.choice(c_row, p=q_row))
                draft_arr = np.array([0, d_tok, -1], dtype=np.int32)
                u_acc = rng.random((1, 2), dtype=np.float64).astype(np.float32)
                u_smp = rng.random((1, 2), dtype=np.float64).astype(np.float32)
                sampled, _ = sampling._reject_sparse_from_distributions_cpu(
                    [(ids_all, p_f32), (ids_all, p_f32)],
                    draft_arr,
                    np.array([0, 2], dtype=np.int32),
                    1,
                    np.array([0.8], dtype=np.float32),
                    u_acc,
                    u_smp,
                    sparse_cand_ids_np=c_ids_2d,
                    sparse_cand_probs_np=c_probs_2d,
                    sparse_draft_toks_np=np.array([d_tok, -1], dtype=np.int32),
                    sparse_valid_np=np.array([1, 0], dtype=np.int32),
                )
                counts[int(sampled[0, 0])] += 1
            emp = counts / float(n_trials)
            self.assertLess(float(np.max(np.abs(emp - p_target))), 0.018)

    def test_tp4_sharded_pruned_gather_candidate_topk_parity(self):
        """Verify TP=4 sharded pruned Top-K + via_i32 packing matches full unpruned Top-K."""
        torch.manual_seed(99)
        rows, shard_w, k = 7, 128, 16
        full_logits = torch.randn(rows, 4 * shard_w, dtype=torch.float32)
        expected_vals, expected_ids = torch.topk(full_logits, k=k, dim=-1)

        rank_packets = []
        for r in range(4):
            sub = full_logits[:, r * shard_w : (r + 1) * shard_w]
            lv, li = torch.topk(sub, k=k, dim=-1)
            lids = (li + r * shard_w).to(torch.int32)
            rank_packets.append(torch.cat((lv, lids.to(torch.float32)), dim=-1))
        all_gathered = torch.cat(rank_packets, dim=0)

        fake_tp4 = NS(world_size=4, rank_in_group=0, all_gather=lambda t, dim=0: all_gathered)
        sub0 = full_logits[:, :shard_w]
        lv0, li0 = torch.topk(sub0, k=k, dim=-1)
        got_vals, got_ids = draft._gather_candidate_topk(
            lv0, li0.to(torch.int64), k, 0, shard_w, fake_tp4, True
        )
        self.assertTrue(torch.allclose(got_vals, expected_vals, atol=1e-6))
        self.assertTrue(torch.equal(got_ids, expected_ids))


class TestSuffixDecodingHybridDrafter(unittest.TestCase):
    """Tests CPU SuffixDecoding L1 hash filter, DFlash2 bypass, cooldown, async guard & DDTree injection."""

    def _make_spec_with_suffix(self):
        s = draft.DFlash2Speculator310P.__new__(draft.DFlash2Speculator310P)
        s.device, s.enable_ctx_views, s.enable_prob_draft = torch.device("cpu"), True, True
        s.W, s.max_slots, s.num_spec_tokens, s.block_size, s.K = 256, 4, 7, 8, 16
        s._graphs_contig, s._graphs_indexed, s._graph_sizes = {}, {}, []
        s._ctx_graphs, s._slot_bases = {}, None
        s._sampler_ref = None
        s._slot_dyn_weight = None
        s._slot_cand_ids = torch.zeros((4, 8, 16), dtype=torch.int32)
        s._slot_draft_probs = torch.ones((4, 8, 16), dtype=torch.float32) / 16.0
        s._slot_draft_tokens = torch.full((4, 8), -1, dtype=torch.int32)
        s._slot_is_prob = torch.ones((4, 8), dtype=torch.int32)
        s._ctx_start_cpu = np.zeros(4, dtype=np.int32)
        s._ring_max_end_cpu = np.zeros(4, dtype=np.int32)
        s.k_ring = torch.zeros((4, 1, 1, s.W, 16), dtype=torch.float16)
        s.v_ring = torch.zeros_like(s.k_ring)
        s.ring_pos = torch.full((4, s.W), -1, dtype=torch.int32)
        s._meta_cpu = torch.zeros((2, 4), dtype=torch.int64)
        s._meta_gpu = torch.zeros_like(s._meta_cpu)
        s._q_offs = torch.arange(8, dtype=torch.int32).unsqueeze(0)
        s._q_ids_buf = torch.zeros((4, 8), dtype=torch.int64)
        s._suffix_dt_cpu = torch.full((4, 8), -1, dtype=torch.int32)
        s._slot_req_id = [None] * 4
        s.suffix_drafter = suffix_mod.SuffixDrafter310P(max_slots=4, num_spec_tokens=7)

        all_toks = np.zeros((4, 2048), dtype=np.int32)
        total_len = np.zeros(4, dtype=np.int32)
        s.req_states = NS(
            req_id_to_index={"r0": 0},
            index_to_req_id={0: "r0"},
            prompt_len=NS(np=np.full(4, 64, dtype=np.int32)),
            all_token_ids=NS(np=all_toks),
            total_len=NS(np=total_len),
            draft_tokens=torch.zeros((4, 7), dtype=torch.int64),
        )
        self.proj_calls = 0
        self.fwd_calls = 0

        def project(aux, pos, token_indices=None):
            self.proj_calls += 1
            src = aux[0][token_indices if token_indices is not None else slice(None)]
            k = src.reshape(1, 1, len(pos), 16)
            return k, k + 1.0

        def forward(q_ids, q_pos, k, v, mask):
            self.fwd_calls += 1
            return torch.zeros((q_ids.shape[0], 7, 16), dtype=torch.float16)

        def cands_and_scores(sh, anchor):
            b = sh.shape[0]
            c = torch.arange(100, 116, dtype=torch.int32).view(1, 1, 16).expand(b, 7, 16).contiguous()
            sc = torch.linspace(0.0, 1.5, 16, dtype=torch.float32).view(1, 1, 1, 16).expand(b, 7, 16, 16).contiguous()
            return c, sc

        s.model = NS(
            tp_rank=0,
            vocab_size=248320,
            _vocab_prune_enabled=False,
            project_context_kv=project,
            forward_blocks=forward,
            compute_candidates_and_scores=cands_and_scores,
        )
        return s

    def _decode_batch(self, slot: int, rid: str, start_pos: int, n_sched: int = 8, prompt_len: int = 64):
        end_pos = start_pos + n_sched
        pos = torch.arange(start_pos, end_pos, dtype=torch.int32)
        return NS(
            num_reqs=1,
            num_tokens=n_sched,
            num_draft_tokens=n_sched - 1,
            req_ids=[rid],
            query_start_loc_np=np.array([0, n_sched]),
            query_start_loc=torch.tensor([0, n_sched]),
            cu_num_logits_np=np.array([0, 8]),
            idx_mapping=torch.tensor([slot]),
            idx_mapping_np=np.array([slot]),
            positions=pos,
            seq_lens_np=np.array([end_pos]),
            prefill_len_np=np.array([prompt_len]),
            num_computed_tokens_np=np.array([start_pos]),
        )

    def test_constant_run_guard_and_json_tool_schema_bypass_plus_cooldown(self):
        drafter = suffix_mod.SuffixDrafter310P(max_slots=2, num_spec_tokens=7)
        # Constant 1-token tail run without earlier disjoint occurrence MUST NOT false-trigger
        self_run = np.array([11, 22, 33, 99, 99, 99, 99, 99], dtype=np.int32)
        self.assertIsNone(drafter.propose_slot(0, self_run, len(self_run)))

        # Now test full speculator bypass on JSON tool schema / order ID span + misfire cooldown
        s = self._make_spec_with_suffix()
        toks = s.req_states.all_token_ids.np[0]
        # System prompt contains tool JSON schema / order ID tokens [5000..5019]
        schema_span = np.arange(5000, 5020, dtype=np.int32)
        toks[:64] = np.arange(1000, 1064, dtype=np.int32)
        toks[10:30] = schema_span

        # Decode reaches position 80 where tokens [75..81) match schema_span[:6] (depth=6 >= skip_depth=5!)
        toks[64:75] = np.arange(2000, 2011, dtype=np.int32)
        toks[75:81] = schema_span[:6]
        s.req_states.total_len.np[0] = 81
        s._slot_req_id[0] = "r0"

        s._slot_is_prob.fill_(1)
        batch1 = self._decode_batch(0, "r0", start_pos=73, n_sched=8, prompt_len=64)
        aux1 = [torch.ones((8, 16), dtype=torch.float16)]
        z = torch.zeros(4, dtype=torch.int32)
        # 310P3 CANN guard (#110): aclnnInplaceIndexFill does not support DT_INT32; must use index_copy_!
        with patch.object(
            torch.Tensor,
            "index_fill_",
            side_effect=RuntimeError("aclnnInplaceIndexFill DT_INT32 unsupported on 310P3"),
        ):
            out1 = s.propose(batch1, None, None, None, aux1, z[:1], z[:1], z, z, None, None)

        # DFlash2 5-layer forward_blocks skipped, context KV ring updated, exact 7 schema tokens proposed!
        self.assertEqual(self.proj_calls, 1)
        self.assertEqual(self.fwd_calls, 0)
        self.assertEqual(out1[0].tolist(), schema_span[6:13].tolist())
        # SparseDraftProbs valid_mask == 0 -> exact lossless one-hot Leviathan target rejection!
        sp = s.get_sparse_draft_probs(batch1, 8)
        self.assertTrue(bool((sp.valid_mask == 0).all().item()))
        self.assertEqual(sp.draft_tokens[:7].tolist(), schema_span[6:13].tolist())

        # Simulate target rejecting draft 0 (only 1 token accepted -> total_len advances 81 -> 82)
        toks[81] = 7777  # diverged from schema_span[6]
        toks[82:88] = schema_span[:6]
        # First query at 82 detects misfire (accepted_drafts = 82 - 81 - 1 = 0 < 2) -> enters cooldown!
        s.req_states.total_len.np[0] = 82
        batch2 = self._decode_batch(0, "r0", start_pos=74, n_sched=8, prompt_len=64)
        s.propose(batch2, None, None, None, aux1, z[:1], z[:1], z, z, None, None)
        self.assertEqual(self.fwd_calls, 1)
        self.assertEqual(s.suffix_drafter.total_cooldowns, 1)

        # Even with a 6-token match at 88, cooldown suppresses bypass and runs DFlash2!
        s.req_states.total_len.np[0] = 88
        batch3 = self._decode_batch(0, "r0", start_pos=80, n_sched=8, prompt_len=64)
        s.propose(batch3, None, None, None, aux1, z[:1], z[:1], z, z, None, None)
        self.assertEqual(self.fwd_calls, 2)

    def test_two_stage_async_overlap_guard_and_ddtree_injection(self):
        s = self._make_spec_with_suffix()
        toks = s.req_states.all_token_ids.np[0]
        toks[:80] = np.arange(3000, 3080, dtype=np.int32)  # unique non-repeating prose
        s.req_states.total_len.np[0] = 80
        s._slot_req_id[0] = "r0"

        events: list[str] = []
        orig_fwd = s.model.forward_blocks

        def tracked_fwd(*a, **kw):
            events.append("dflash_fwd")
            return orig_fwd(*a, **kw)

        s.model.forward_blocks = tracked_fwd

        def commit_prose():
            events.append("async_commit")
            s.req_states.total_len.np[0] = 81

        draft._ASYNC_DFLASH2_COMMIT.set(commit_prose)
        batch = self._decode_batch(0, "r0", start_pos=79, n_sched=8, prompt_len=64)
        aux = [torch.ones((8, 16), dtype=torch.float16)]
        z = torch.zeros(4, dtype=torch.int32)
        s.propose(batch, None, None, None, aux, z[:1], z[:1], z, z, None, None)
        # Normal prose MUST NOT flush async commit before DFlash2 forward!
        self.assertEqual(events, ["dflash_fwd", "async_commit"])

        # Moderate match (depth=3, 1 occurrence -> skip_dflash2=False) with QWEN38_DDTREE=1 injects col 0!
        order_id = np.array([9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108, 9109, 9110], dtype=np.int32)
        toks[10:20] = order_id
        toks[80:83] = order_id[:3]
        s.req_states.total_len.np[0] = 83
        with patch.dict(os.environ, {"QWEN38_DDTREE": "1"}):
            out_inj = s.propose(
                self._decode_batch(0, "r0", start_pos=82, n_sched=8, prompt_len=64),
                None, None, None, aux, z[:1], z[:1], z, z, None, None,
            )
        branch = s.get_ddtree_suffix_branch(np.array([0], dtype=np.int32))
        self.assertIsNotNone(branch)
        b_toks, b_valid = branch
        self.assertTrue(bool(b_valid[0].all()))
        self.assertEqual(b_toks[0].tolist(), order_id[3:10].tolist())
        # Boosted column 0 causes greedy selector walk to pick the exact injected suffix continuation!
        self.assertEqual(out_inj[0].tolist(), order_id[3:10].tolist())

    def test_stage1_4gram_gate_prevents_30k_prose_2gram_3gram_async_flush(self):
        """#144 regression: 2-gram / 3-gram hits in 30K prose must NOT flush _ASYNC_DFLASH2_COMMIT; >=4-gram must."""
        sd = suffix_mod.SuffixDrafter310P(max_slots=2, num_spec_tokens=7)
        ctx_30k = (np.arange(30500, dtype=np.int32) * 17 + 100) % 199999
        span = np.array([210001, 210002, 210003, 210004, 210005, 210006], dtype=np.int32)
        ctx_30k[12345:12351] = span

        # 1) 2-gram and 3-gram matches at tail of 30K context -> False!
        ctx_30k[29998:30000] = span[:2]
        self.assertFalse(sd.has_potential_match(0, ctx_30k, 30000))
        ctx_30k[29997:30000] = span[:3]
        self.assertFalse(sd.has_potential_match(0, ctx_30k, 30000))

        # 2) 2-gram / 3-gram formed with prev_draft -> still False!
        ctx_30k[29998:30000] = np.array([220001, span[0]], dtype=np.int32)
        sd._last_drafts[0] = np.array([span[1], span[2], 220099], dtype=np.int32)
        self.assertFalse(sd.has_potential_match(0, ctx_30k, 30000))

        # 3) 4-gram formed via 3 committed + prev_draft[0] -> True!
        ctx_30k[29997:30000] = span[:3]
        sd._last_drafts[0] = np.array([span[3], 220099], dtype=np.int32)
        self.assertTrue(sd.has_potential_match(0, ctx_30k, 30000))

        # 4) 4-gram formed via 2 committed + prev_draft[:2] -> True!
        ctx_30k[29997:30000] = np.array([220001, span[0], span[1]], dtype=np.int32)
        sd._last_drafts[0] = np.array([span[2], span[3], 220099], dtype=np.int32)
        self.assertTrue(sd.has_potential_match(0, ctx_30k, 30000))

        # 5) Committed 4-gram at tail of 30K context -> True!
        sd._last_drafts[0] = None
        ctx_30k[29996:30000] = span[:4]
        self.assertTrue(sd.has_potential_match(0, ctx_30k, 30000))

        # 6) End-to-end propose() with 3-gram match in context MUST NOT flush _ASYNC_DFLASH2_COMMIT early!
        s = self._make_spec_with_suffix()
        toks = s.req_states.all_token_ids.np[0]
        toks[:84] = np.arange(4000, 4084, dtype=np.int32)
        toks[15:21] = span
        toks[77:80] = span[:3]  # 3-gram match only at pre_len = 80
        s.req_states.total_len.np[0] = 80
        s._slot_req_id[0] = "r3g"
        order: list[str] = []
        orig_fwd = s.model.forward_blocks
        s.model.forward_blocks = lambda *a, **kw: (order.append("dflash_fwd"), orig_fwd(*a, **kw))[1]
        draft._ASYNC_DFLASH2_COMMIT.set(lambda: order.append("async_commit"))
        z = torch.zeros(4, dtype=torch.int32)
        s.propose(
            self._decode_batch(0, "r3g", start_pos=79, n_sched=8, prompt_len=64),
            None, None, None, [torch.ones((8, 16), dtype=torch.float16)], z[:1], z[:1], z, z, None, None,
        )
        self.assertEqual(order, ["dflash_fwd", "async_commit"])





if __name__ == "__main__":
    unittest.main()
