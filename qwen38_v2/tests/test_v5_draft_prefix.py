# SPDX-License-Identifier: Apache-2.0
"""CPU synthetic scheduler -> pickle -> MRv2 -> actual propose history checks."""
from __future__ import annotations

import hashlib
import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen38_v2.patches import dflash2_opt_27b as draft, draft_prefix_27b as history

H, P, W, B = 99840, 99988, 2048, 512


class Scheduler:
    def _update_after_schedule(self, scheduler_output):
        for rid, n in scheduler_output.num_scheduled_tokens.items():
            self.requests[rid].num_computed_tokens += n


class LongPrefillScheduler(Scheduler):
    pass


class FullAttentionManager:
    pass


class Runner:
    def _prepare_inputs_310p(self, scheduler_output, batch_desc):
        return batch_desc


class DraftPrefix(unittest.TestCase):
    def setUp(self):
        history._patch_scheduler(NS(Scheduler=Scheduler))
        history._patch_runner(NS(NPUModelRunner310V2=Runner))
        self.enterContext(patch.object(draft, '_DRAFT_PREFIX', history))
        self.digest = hashlib.sha256(b'server-generated chained digest, salt A').digest()
        self.key = self.digest + (2).to_bytes(4, 'big')
        self.block = NS(is_null=False, block_id=91, ref_cnt=1, block_hash=self.key,
                        block_hash_num_tokens=H)
        self.earlier = NS(is_null=False, block_id=90, ref_cnt=1, block_hash=self.key,
                          block_hash_num_tokens=98304)
        self.middle = NS(is_null=False, block_id=92, ref_cnt=1, block_hash=self.key,
                         block_hash_num_tokens=H-2*B)
        self.manager = manager = FullAttentionManager()
        manager.block_size, manager.kv_cache_group_id = B, 2
        manager.req_to_blocks = {}
        cached_ids = {self.block.block_id, self.earlier.block_id, self.middle.block_id}
        manager.block_pool = NS(cached_block_hash_to_block=NS(
            contain=lambda key, i: key == self.key and i in cached_ids))
        self.scheduler = sch = LongPrefillScheduler()
        sch.kv_cache_manager = NS(coordinator=NS(single_type_managers=(manager,)))
        sch.hash_block_size, sch.max_num_scheduled_tokens = B, 4096
        sch.ec_connector = sch.connector = None
        sch.cache_config = NS(enable_prefix_caching=True, prefix_caching_hash_algo='sha256')
        self.s = s = draft.DFlash2Speculator310P.__new__(draft.DFlash2Speculator310P)
        s.device, s.enable_ctx_views, s.enable_prob_draft = 'cpu', True, False
        s.W, s.max_slots, s.num_spec_tokens, s.block_size = W, 4, 7, 8
        s._graphs_contig, s._graph_sizes = {}, []
        s._sampler_ref = None
        s._slot_is_prob = torch.ones(4, 8, dtype=torch.int32)
        s._ctx_start_cpu = np.zeros(4, dtype=np.int32)
        s.k_ring = torch.full((4, 1, 1, W, 16), float('nan'), dtype=torch.float16)
        s.v_ring = s.k_ring.clone()
        s.ring_pos = torch.zeros((4, W), dtype=torch.int32)
        s._meta_cpu = torch.zeros((2, 4), dtype=torch.int64)
        s._meta_gpu = torch.zeros_like(s._meta_cpu)
        s._q_offs = torch.arange(8, dtype=torch.int32).unsqueeze(0)
        s._q_ids_buf = torch.zeros((4, 8), dtype=torch.int64)
        s.req_states = NS(req_id_to_index={}, index_to_req_id={},
                          prompt_len=NS(np=np.full(4, P)),
                          all_token_ids=NS(np=np.tile(np.arange(P, dtype=np.int32), (4, 1))))
        s.reset_state()

        def project(aux, pos, token_indices):
            k = aux[0][token_indices if token_indices is not None else slice(None)]
            k = k.reshape(1, 1, len(pos), 16)
            return k, k + 1

        def forward(q_ids, q_pos, k, v, mask):
            self.visible = int((mask == 0).sum())
            return None

        s.model = NS(tp_rank=0, project_context_kv=project, forward_blocks=forward, vocab_size=248320,
                     compute_candidates_and_scores=lambda *args: (None, None))
        s._walk_selector_path_npu = lambda *args: (torch.zeros(1, 7, dtype=torch.int64), None, None)

    def schedule(self, rid='source', start=H-W, end=H, new=True, prompt=P, **overrides):
        req = NS(request_id=rid, num_computed_tokens=start, num_prompt_tokens=prompt, num_tokens=prompt,
                 num_preemptions=0, replay_start=0, resumable=False, session_id=None, mm_features=[],
                 lora_request=None, prompt_embeds=None, prompt_is_token_ids=None,
                 prefix_cache_hit_limit=None, block_hashes=[self.digest] * (H // B))
        vars(req).update(overrides)
        self.scheduler.requests = {rid: req}
        blocks = [None] * (H // B - 1) + [self.block]
        blocks[98304 // B - 1] = self.earlier
        blocks[(H-2*B) // B - 1] = self.middle
        self.manager.req_to_blocks[rid] = blocks
        out = NS(num_scheduled_tokens={rid: end - start}, scheduled_spec_decode_tokens={},
                 scheduled_new_reqs=[NS(req_id=rid, num_computed_tokens=start)] if new else [])
        self.scheduler._update_after_schedule(out)
        self.assertEqual(req.num_computed_tokens, end)
        return pickle.loads(pickle.dumps(out))

    def run_step(self, out, slot, end, prompt=P, *, owner=None):
        rid, n = next(iter(out.num_scheduled_tokens.items()))
        pos = torch.arange(end-n, end)
        s = self.s
        s.req_states.req_id_to_index[rid] = slot
        s.req_states.index_to_req_id[slot] = rid if owner is None else owner
        s.req_states.prompt_len.np[slot] = prompt
        if out.scheduled_new_reqs:
            s.add_request(slot)
        batch = NS(num_reqs=1, num_tokens=n, num_draft_tokens=0, req_ids=[rid],
                   query_start_loc_np=np.array([0, n]), query_start_loc=torch.tensor([0, n]),
                   idx_mapping=torch.tensor([slot]), idx_mapping_np=np.array([slot]), positions=pos,
                   seq_lens_np=np.array([end]), prefill_len_np=np.array([prompt]),
                   num_computed_tokens_np=np.array([end-n]))
        batch = Runner()._prepare_inputs_310p(out, batch)
        values = (pos % 997).to(torch.float16)[:, None].repeat(1, 16)
        ids = torch.zeros(4, dtype=torch.int32)
        s.propose(batch, None, None, None, [values], ids[:1], ids[:1], ids, ids, None, None)

    def test_runner_replaces_parent_state(self):
        spec, live = self.s, self.s.req_states
        live.max_num_reqs = spec.max_slots
        live.draft_tokens = torch.full((4, 7), 41, dtype=torch.int64)
        old = NS(req_id_to_index={}, draft_tokens=torch.zeros_like(live.draft_tokens))

        class ModelRunner:
            def __init__(self):
                self.vllm_config = self.speculative_config = NS()
                self.req_states = old
                self.speculator = spec
                self.speculator.req_states = self.req_states  # Ascend parent factory
                self.req_states = live  # 310P subclass replaces its table

            def load_model(self):
                pass

            def postprocess_sampled(self):
                pass

        draft._patch_model_runner_dflash2_310p(NS(NPUModelRunner310V2=ModelRunner))
        with patch.object(draft, '_resolve_dflash2_model_dir', return_value='synthetic'):
            with patch.object(draft, '_DRAFT_PREFIX', None):
                self.assertIs(ModelRunner().speculator.req_states, old)
            with patch.object(live, 'max_num_reqs', spec.max_slots + 1):
                with self.assertRaisesRegex(RuntimeError, 'table size'):
                    ModelRunner()
            self.assertIs(ModelRunner().speculator.req_states, live)
        self.run_step(self.schedule(), 2, H)
        saved = spec._draft_snapshot
        self.assertIsNotNone(saved)
        for kwargs in (dict(dummy_run=True), dict(is_profile=True), {}):  # {} skips missing aux
            tokens = spec.propose(NS(num_reqs=1), *([None] * 10), **kwargs)
            self.assertEqual(tokens.dtype, live.draft_tokens.dtype)
            self.assertFalse(tokens.count_nonzero())
            self.assertIs(spec._draft_snapshot, saved)
            self.assertTrue((live.draft_tokens == 41).all())
        self.run_step(self.schedule('hot', H, P), 1, P)
        self.assertEqual(self.visible, W)
        self.assertTrue((live.draft_tokens == 41).all())

    def test_cold_hot_different_suffix(self):
        self.run_step(self.schedule(start=H-4096), 3, H)
        cold = self.schedule('source', H, P, new=False)
        self.assertFalse(hasattr(cold, '_draft_ticket'))
        self.run_step(cold, 3, P)
        expected = [t[3].clone() for t in (self.s.k_ring, self.s.v_ring, self.s.ring_pos)]
        self.s.k_ring[3].zero_()
        self.s.on_requests_finished(['source'])
        # Preserve the native MTP hash lookahead immediately after H.
        self.s.req_states.all_token_ids.np[1, H+64:] += 10
        self.run_step(self.schedule('hot', H, P), 1, P)
        self.assertEqual(self.visible, W)
        for old, t in zip(expected, (self.s.k_ring, self.s.v_ring, self.s.ring_pos)):
            self.assertTrue(torch.equal(old, t[1]))
        self.assertEqual(int(self.s._slot_is_prob[1].count_nonzero()), 0)

    def test_partial_history_sanitized_and_repeated_id_cleared(self):
        self.run_step(self.schedule(start=H-512), 3, H)
        _, low, k, v, pos = self.s._draft_snapshot
        self.assertEqual(low, H-512)
        self.assertEqual(int((pos == -1).sum()), W-512)
        for t in (k, v):
            self.assertTrue(torch.isfinite(t).all())
            self.assertFalse(t[:, :, pos == -1].count_nonzero())
        self.run_step(self.schedule('source', H, P), 3, P)
        self.assertEqual(self.visible, P-H+512)
        self.s.reset_state()
        self.run_step(self.schedule('source', H, P), 3, P)
        self.assertEqual(self.visible, P-H)

    def test_generation_and_salt(self):
        self.schedule()
        self.assertTrue(hasattr(self.schedule('a', H, P), '_draft_ticket'))
        self.assertFalse(hasattr(self.schedule('a', H, P, block_hashes=[b'B'*32]*(H//B)),
                                 '_draft_ticket'))
        self.block.block_hash = bytes(bytearray(self.key))  # reset + identical reinsert
        self.assertFalse(hasattr(self.schedule('a', H, P), '_draft_ticket'))
        self.block = NS(**vars(self.block))
        self.block.block_hash = self.key  # same numerical page and key, wrong owner
        self.assertFalse(hasattr(self.schedule('a', H, P), '_draft_ticket'))

    def test_native_block_must_still_be_live(self):
        self.schedule()
        for attrs in (dict(is_null=True), dict(ref_cnt=0), dict(block_hash=None),
                      dict(block_hash_num_tokens=H-B), dict(block_id=93)):
            with self.subTest(**attrs), patch.multiple(self.block, **attrs):
                self.assertFalse(hasattr(self.schedule('new', H, P), '_draft_ticket'))

    def test_window_spans_two_prefill_chunks(self):
        # Real 100K v4 split: [94208,98304), [98304,99840), [99840,99988).
        early = self.schedule(start=94208, end=98304)
        self.run_step(early, 3, 98304)
        self.assertEqual(self.s._draft_snapshot[1], 98304-W)
        self.run_step(self.schedule(start=98304, new=False), 3, H)
        _, low, _, _, positions = self.s._draft_snapshot
        self.assertEqual(low, H-W)
        self.assertTrue(torch.equal(positions.sort().values, torch.arange(H-W, H)))
        self.run_step(self.schedule('repeat', H, P), 1, P)
        self.assertEqual(self.visible, W)

    @patch.object(history, '_CHAIN', True)
    def test_chain_republish_full_window_across_turns(self):
        # A cold checkpoint, then 512 and 1024 newly projected rows. The
        # previous question is private: reuse neither its token IDs nor KV.
        start = 98304 - W
        for slot, end in enumerate((98304, H-2*B, H)):
            prompt = end + (P-H)
            self.s.req_states.all_token_ids.np[slot, end+64:prompt] += 101
            out = self.schedule('turn', start, end, prompt=prompt)
            self.run_step(out, slot, end, prompt)
            snap = self.s._draft_snapshot
            identity, low, k, v, pos = snap
            self.assertEqual((identity[1], low), (end, end-W))
            self.assertTrue(torch.equal(pos.sort().values, torch.arange(end-W, end)))
            self.assertTrue(torch.equal(k, (pos % 997)[:, None].expand_as(k)))
            self.assertTrue(torch.equal(v, k + 1))
            tail = self.schedule('turn', end, prompt, new=False, prompt=prompt)
            self.assertFalse(hasattr(tail, '_draft_ticket'))
            self.run_step(tail, slot, prompt, prompt)
            self.assertEqual(self.visible, W)
            self.s.k_ring[slot].fill_(float('nan'))
            self.s.v_ring[slot].fill_(float('nan'))
            self.s.on_requests_finished(['turn'])
            self.run_step(self.schedule('repeat', end, prompt, prompt=prompt), 3, prompt, prompt)
            self.assertEqual(self.visible, W)
            self.assertIs(self.s._draft_snapshot, snap)
            start = end

    @patch.object(history, '_CHAIN', False)
    def test_chain_disabled_retains_v5_partial_snapshot(self):
        self.run_step(self.schedule(start=98304-W, end=98304), 0, 98304)
        self.run_step(self.schedule('next', 98304, H), 1, H)
        self.assertEqual(self.s._draft_snapshot[1], 98304)
        self.run_step(self.schedule('repeat', H, P), 2, P)
        self.assertEqual(self.visible, P-98304)

    @patch.object(history, '_CHAIN', True)
    def test_chain_invalid_start_only_saves_new_rows(self):
        for reason in ('reinsert', 'salt', 'tokens', 'gap', 'not_new'):
            with self.subTest(reason=reason):
                self.run_step(self.schedule(start=98304-W, end=98304), 0, 98304)
                start = H-2*B if reason == 'gap' else 98304
                hashes = [self.digest] * (H // B)
                if reason == 'reinsert':
                    self.earlier.block_hash = bytes(bytearray(self.key))
                if reason == 'salt':
                    hashes[start // B - 1] = b'B'*32
                self.s.req_states.all_token_ids.np[1, 0] = int(reason == 'tokens')
                out = self.schedule(reason, start, H, new=reason != 'not_new', block_hashes=hashes)
                self.run_step(out, 1, H)
                _, low, k, v, pos = self.s._draft_snapshot
                self.assertEqual(low, start)
                self.assertEqual(int((pos >= start).sum()), H-start)
                for t in (k, v):
                    self.assertFalse(t[:, :, pos < start].count_nonzero())

    @patch.object(history, '_CHAIN', True)
    def test_chain_no_witness_at_end_cannot_publish(self):
        self.run_step(self.schedule(start=98304-W, end=98304), 0, 98304)
        old = self.s._draft_snapshot
        with patch.object(self.block, 'ref_cnt', 0):
            self.run_step(self.schedule('next', 98304, H), 1, H)
        self.assertEqual(int(self.s._ctx_start_cpu[1]), 98304-W)
        self.assertIs(self.s._draft_snapshot, old)
        self.assertFalse(hasattr(self.schedule('repeat', H, P), '_draft_ticket'))

    @patch.object(history, '_CHAIN', True)
    def test_chain_stale_slot_cannot_restore_or_publish(self):
        self.run_step(self.schedule(start=98304-W, end=98304), 0, 98304)
        old = self.s._draft_snapshot
        self.run_step(self.schedule('next', 98304, H), 1, H, owner='stale')
        self.assertEqual(int(self.s._ctx_start_cpu[1]), 98304)
        self.assertIs(self.s._draft_snapshot, old)
        self.run_step(self.schedule('repeat', H, P), 2, P)
        self.assertEqual(self.visible, P-H)

    def test_corrupt_worker_token_or_stale_ticket(self):
        self.run_step(self.schedule(), 2, H)
        self.s.req_states.all_token_ids.np[1, 0] += 1  # far before sliding window
        self.run_step(self.schedule('a', H, P), 1, P)
        self.assertEqual(self.visible, P-H)
        out = self.schedule('b', H, P)
        out._draft_ticket = (*out._draft_ticket[:-1], b'\xff'*32)
        self.run_step(out, 0, P)
        self.assertEqual(self.visible, P-H)

    def test_ineligible(self):
        self.schedule()
        for fields in [dict(mm_features=[1]), dict(lora_request=1), dict(num_preemptions=1),
                       dict(prefix_cache_hit_limit=0), dict(session_id='guest'), dict(resumable=True),
                       dict(prompt_embeds=1), dict(prompt_is_token_ids=[True]), dict(replay_start=1),
                       dict(block_hashes=[b'weak']*(H//B))]:
            self.assertFalse(hasattr(self.schedule('a', H, P, **fields), '_draft_ticket'))
        self.scheduler.cache_config.prefix_caching_hash_algo = 'xxhash'
        self.assertFalse(hasattr(self.schedule('a', H, P), '_draft_ticket'))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
