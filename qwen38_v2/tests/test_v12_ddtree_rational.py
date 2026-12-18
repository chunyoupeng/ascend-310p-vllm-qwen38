# SPDX-License-Identifier: Apache-2.0
"""Exhaustive rational distribution-lossless tests for Track C2 DDTree."""
import unittest
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from random import Random

import numpy as np

from qwen38_v2.patches.ddtree_27b import (
    _compute_dfs_stack_peak,
    build_ddtree_best_first,
    build_tree_causal_mask,
    tree_residual_law_rational,
    tree_residual_verify,
)


def _target_paths(tree, prefix, length):
    if not length:
        yield (), F(1)
        return
    for tok, mass in tree[prefix].items():
        for tail, prob in _target_paths(tree, prefix + (tok,), length - 1):
            yield (tok,) + tail, mass * prob


def _rand_dist(rng, vocab):
    counts = [rng.randrange(5) for _ in range(vocab)]
    if not sum(counts):
        counts[0] = 1
    tot = sum(counts)
    return {t: F(n, tot) for t, n in enumerate(counts) if n}


def _enumerate_stochastic_trees(q_map, prefix, parent_idx, without_replacement):
    """Enumerate every realization of a fixed-shape draft tree under `q_map`.

    Yields `(tokens, branch_proposals, tree_prob)` where `tokens[0] = -1` (anchor)
    and `tokens[1..N-1]` are drawn from `q_map` along each node's prefix.
    """
    n = len(parent_idx)
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent_idx[i]].append(i)

    def _rec(idx, toks, props, node_prefixes, prob):
        if idx == n:
            yield tuple(toks), tuple(props), prob
            return
        p = parent_idx[idx]
        ctx = node_prefixes[p]
        q_base = q_map[ctx]
        # Siblings of idx that appeared earlier under parent p
        prev_sib_toks = {toks[s] for s in children[p] if s < idx}
        if without_replacement:
            rem = {t: m for t, m in q_base.items() if t not in prev_sib_toks and m > 0}
            if rem:
                z = sum(rem.values(), F(0))
                q_cur = {t: m / z for t, m in rem.items()}
            else:
                q_cur = dict(q_base)
        else:
            q_cur = dict(q_base)
        for tok, m in q_cur.items():
            if m <= 0:
                continue
            toks.append(tok)
            props.append(q_cur)
            node_prefixes.append(ctx + (tok,))
            yield from _rec(idx + 1, toks, props, node_prefixes, prob * m)
            toks.pop()
            props.pop()
            node_prefixes.pop()

    yield from _rec(1, [-1], [None], [prefix], F(1))


class TestDDTreeRationalLossless(unittest.TestCase):
    def test_deterministic_multibranch_joint_law(self):
        """Deterministic Best-First multi-branch trees (q = delta_t) are 100% lossless."""
        rng = Random(2026)
        # Tree with fanout 3 at root, fanout 2 at depth 1 & depth 2 (stack peak = 3)
        parent_idx = [-1, 0, 1, 2, 1, 0, 5, 5, 0]
        self.assertEqual(_compute_dfs_stack_peak(parent_idx), 2)

        for vocab, horizon in [(3, 5), (4, 4)]:
            for trial in range(4):
                nodes = [c for l in range(horizon) for c in product(range(vocab), repeat=l)]
                p = {c: _rand_dist(rng, vocab) for c in nodes}
                # Deterministic proposal table choosing distinct tokens per parent
                det_choice = {
                    c: tuple(rng.sample(range(vocab), vocab)) for c in nodes
                }

                @cache
                def decode(prefix):
                    rem = horizon - len(prefix)
                    if rem == 0:
                        return {prefix: F(1)}
                    # Trim tree to max depth <= rem - 1 so emitted length <= rem
                    keep = [0]
                    old_to_new = {0: 0}
                    depths = [0]
                    toks = [-1]
                    node_ctx = [prefix]
                    sib_used = defaultdict(int)
                    p_new = [-1]
                    for old_i in range(1, len(parent_idx)):
                        old_p = parent_idx[old_i]
                        if old_p not in old_to_new:
                            continue
                        new_p = old_to_new[old_p]
                        d = depths[new_p] + 1
                        if d >= rem:
                            continue
                        k_sib = sib_used[new_p]
                        if k_sib >= vocab:
                            continue
                        sib_used[new_p] += 1
                        tok = det_choice[node_ctx[new_p]][k_sib]
                        new_i = len(keep)
                        old_to_new[old_i] = new_i
                        keep.append(old_i)
                        depths.append(d)
                        toks.append(tok)
                        p_new.append(new_p)
                        node_ctx.append(node_ctx[new_p] + (tok,))

                    targets = [p[c] for c in node_ctx]
                    law = tree_residual_law_rational(
                        toks, p_new, targets, [None] * len(toks)
                    )
                    self.assertEqual(sum(law.values()), F(1))
                    full = defaultdict(F)
                    for out_seq, mass in law.items():
                        self.assertGreater(mass, 0)
                        for seq, tail_m in decode(prefix + out_seq).items():
                            full[seq] += mass * tail_m
                    return full

                self.assertEqual(decode(()), dict(_target_paths(p, (), horizon)))

    def test_stochastic_independent_and_without_replacement_joint_law(self):
        """Stochastic multi-branch trees (both independent & without-replacement) are 100% lossless."""
        rng = Random(7741)
        # Non-trivial branching tree: root -> {1 -> {2, 3}, 4} (stack peak = 2)
        parent_idx = [-1, 0, 1, 1, 0]
        self.assertEqual(_compute_dfs_stack_peak(parent_idx), 2)

        for without_replacement in (False, True):
            for trial in range(3):
                vocab, horizon = 3, 4
                nodes = [c for l in range(horizon) for c in product(range(vocab), repeat=l)]
                p = {c: _rand_dist(rng, vocab) for c in nodes}
                q = {c: _rand_dist(rng, vocab) for c in nodes}

                @cache
                def decode(prefix):
                    rem = horizon - len(prefix)
                    if rem == 0:
                        return {prefix: F(1)}
                    if rem == 1:
                        return {prefix + (t,): m for t, m in p[prefix].items()}
                    # Keep subtree with depth <= rem - 1
                    sub_p = [-1]
                    depths = [0]
                    old_to_new = {0: 0}
                    for old_i in range(1, len(parent_idx)):
                        op = parent_idx[old_i]
                        if op in old_to_new and depths[old_to_new[op]] + 1 < rem:
                            old_to_new[old_i] = len(sub_p)
                            sub_p.append(old_to_new[op])
                            depths.append(depths[old_to_new[op]] + 1)

                    full = defaultdict(F)
                    total_tree_prob = F(0)
                    for toks, props, tprob in _enumerate_stochastic_trees(
                        q, prefix, sub_p, without_replacement
                    ):
                        total_tree_prob += tprob
                        ctxs = [prefix]
                        for i in range(1, len(toks)):
                            ctxs.append(ctxs[sub_p[i]] + (toks[i],))
                        targets = [p[c] for c in ctxs]
                        law = tree_residual_law_rational(toks, sub_p, targets, props)
                        self.assertEqual(sum(law.values()), F(1))
                        for out_seq, mass in law.items():
                            for seq, tail_m in decode(prefix + out_seq).items():
                                full[seq] += tprob * mass * tail_m
                    self.assertEqual(total_tree_prob, F(1))
                    return full

                self.assertEqual(decode(()), dict(_target_paths(p, (), horizon)))

    def test_hybrid_stochastic_primary_plus_deterministic_backups(self):
        """Primary branch sampled from SparseDraftProbs Q_u + deterministic backups delta_t is 100% lossless."""
        rng = Random(9911)
        vocab, horizon = 3, 4
        nodes = [c for l in range(horizon) for c in product(range(vocab), repeat=l)]
        p = {c: _rand_dist(rng, vocab) for c in nodes}
        q = {c: _rand_dist(rng, vocab) for c in nodes}

        @cache
        def decode(prefix):
            rem = horizon - len(prefix)
            if rem == 0:
                return {prefix: F(1)}
            if rem == 1:
                return {prefix + (t,): m for t, m in p[prefix].items()}
            # Node 1 sampled from q[prefix]; Node 2 is deterministic backup != tok1; Node 3 is child of 1
            full = defaultdict(F)
            for t1, m1 in q[prefix].items():
                backup_t = (t1 + 1) % vocab
                if rem >= 3:
                    for t3, m3 in q[prefix + (t1,)].items():
                        toks = (-1, t1, t3, backup_t)
                        pidx = (-1, 0, 1, 0)
                        props = (None, q[prefix], q[prefix + (t1,)], None)
                        targets = [
                            p[prefix],
                            p[prefix + (t1,)],
                            p[prefix + (t1, t3)],
                            p[prefix + (backup_t,)],
                        ]
                        law = tree_residual_law_rational(toks, pidx, targets, props)
                        self.assertEqual(sum(law.values()), F(1))
                        for out_seq, mass in law.items():
                            for seq, tail_m in decode(prefix + out_seq).items():
                                full[seq] += m1 * m3 * mass * tail_m
                else:
                    toks = (-1, t1, backup_t)
                    pidx = (-1, 0, 0)
                    props = (None, q[prefix], None)
                    targets = [p[prefix], p[prefix + (t1,)], p[prefix + (backup_t,)]]
                    law = tree_residual_law_rational(toks, pidx, targets, props)
                    self.assertEqual(sum(law.values()), F(1))
                    for out_seq, mass in law.items():
                        for seq, tail_m in decode(prefix + out_seq).items():
                            full[seq] += m1 * mass * tail_m
            return full

        self.assertEqual(decode(()), dict(_target_paths(p, (), horizon)))

    def test_best_first_stack_bound_and_float_verify_matches_rational(self):
        """Best-First [7,16,16] always satisfies DFS stack<=3, no dup siblings, and float verify matches."""
        rng = np.random.default_rng(12345)
        for scale in (0.0, 0.05, 0.5, 2.0, 10.0):
            for _ in range(10):
                cand_ids = rng.integers(100, 140, size=(7, 16)).tolist()
                scores = (rng.standard_normal((7, 16, 16)) * scale).tolist()
                plan = build_ddtree_best_first(42, cand_ids, scores)
                self.assertEqual(len(plan.tokens), 16)
                self.assertEqual(plan.tokens[0], 42)
                self.assertEqual(plan.parent_idx[0], -1)
                self.assertEqual(plan.depths[0], 0)
                self.assertLessEqual(plan.max_stack_depth, 3)
                self.assertEqual(_compute_dfs_stack_peak(plan.parent_idx), plan.max_stack_depth)
                # Verify tree invariants and causal mask
                seen_sib = defaultdict(set)
                for i in range(1, 16):
                    p_i = plan.parent_idx[i]
                    self.assertGreaterEqual(p_i, 0)
                    self.assertLess(p_i, i)
                    self.assertEqual(plan.depths[i], plan.depths[p_i] + 1)
                    self.assertLessEqual(plan.depths[i], 7)
                    self.assertNotIn(plan.tokens[i], seen_sib[p_i])
                    seen_sib[p_i].add(plan.tokens[i])
                mask, bits = build_tree_causal_mask(plan.parent_idx)
                self.assertEqual(plan.tree_mask, mask)
                self.assertEqual(plan.tree_mask_bits, bits)
                for i in range(16):
                    self.assertEqual(mask[i][i], 1)
                    self.assertEqual(mask[i][0], 1)
                    for j in range(i + 1, 16):
                        self.assertEqual(mask[i][j], 0)

        # Sanity check float verify vs greedy target matching a deep non-first branch
        pidx = [-1, 0, 1, 0, 3, 4]
        toks = [99, 10, 11, 20, 21, 22]
        targets = [
            {20: 1.0},  # at root 0 -> rejects 10, accepts 20 (node 3)
            {11: 1.0},
            {12: 1.0},
            {21: 1.0},  # at node 3 -> accepts 21 (node 4)
            {22: 1.0},  # at node 4 -> accepts 22 (node 5)
            {77: 1.0},  # at leaf 5 -> bonus token 77
        ]
        emitted, path = tree_residual_verify(
            toks, pidx, targets, [None] * 6, [0.5] * 6, 0.5
        )
        self.assertEqual(emitted, [20, 21, 22, 77])
        self.assertEqual(path, [0, 3, 4, 5])

    def test_gdn_3slot_stack_dfs_matches_per_leaf_linear_chains(self):
        """GDN 3-slot UB stack DFS recurrence is bit-exact vs independent per-leaf linear chains."""
        from qwen38_v2.patches.ddtree_27b import (
            build_tree_mrope_positions,
            ddtree_enabled,
            gdn_tree_recurrence_ref_f32,
            install,
        )

        # Stack peak == 3: 0 -> {1 -> {2 -> {3, 4}, 5 -> {6, 7}}, 8 -> {9 -> {10, 11}, 12}, 13 -> {14, 15}}
        parent = [-1, 0, 1, 2, 2, 1, 5, 5, 0, 8, 9, 9, 8, 0, 13, 13]
        depths = [0, 1, 2, 3, 3, 2, 3, 3, 1, 2, 3, 3, 2, 1, 2, 2]
        self.assertEqual(_compute_dfs_stack_peak(parent), 3)

        rng = np.random.default_rng(5511)
        q = (rng.standard_normal((16, 4, 128)) * 0.1).astype(np.float16)
        k = (rng.standard_normal((16, 4, 128)) * 0.1).astype(np.float16)
        v = (rng.standard_normal((16, 12, 128)) * 0.1).astype(np.float16)
        g = (-np.abs(rng.standard_normal((16, 12))) * 0.2).astype(np.float32)
        beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((16, 12))))).astype(np.float16)
        init_s = (rng.standard_normal((12, 128, 128)) * 0.05).astype(np.float16)
        scale = float(128.0 ** -0.5)

        out_tree, st_tree, peak = gdn_tree_recurrence_ref_f32(
            q, k, v, g, beta, init_s, parent, scale=scale, round_fp16=True
        )
        self.assertEqual(peak, 3)

        for node in range(16):
            chain = []
            cur = node
            while cur >= 0:
                chain.append(cur)
                cur = parent[cur]
            chain.reverse()
            lin_p = [-1] + list(range(len(chain) - 1))
            out_lin, st_lin, _ = gdn_tree_recurrence_ref_f32(
                q[chain], k[chain], v[chain], g[chain], beta[chain], init_s, lin_p,
                scale=scale, round_fp16=True,
            )
            np.testing.assert_array_equal(out_tree[node], out_lin[-1])
            np.testing.assert_array_equal(st_tree[node], st_lin[-1])

        # Verify per-node MRoPE positions share exact depth across siblings
        pos_1d = build_tree_mrope_positions(1000, depths, is_mrope=False)
        self.assertEqual(pos_1d[3], pos_1d[4])
        self.assertEqual(pos_1d[1], 1001)
        self.assertEqual(pos_1d[8], 1001)
        pos_3d = build_tree_mrope_positions(1000, depths, is_mrope=True)
        self.assertEqual(len(pos_3d), 3)
        self.assertEqual(pos_3d[0], pos_1d)
        self.assertEqual(pos_3d[2], pos_1d)

        # Verify env gate defaults to disabled & registers hooks only when QWEN38_DDTREE=1
        import os
        import types
        import torch
        from qwen38_v2.patches import ddtree_27b

        old = os.environ.pop("QWEN38_DDTREE", None)
        try:
            self.assertFalse(ddtree_enabled())
            registered = []
            self.assertEqual(install(lambda name, cb: registered.append(name)), "disabled")
            self.assertEqual(registered, [])

            os.environ["QWEN38_DDTREE"] = "1"
            self.assertTrue(ddtree_enabled())
            self.assertEqual(install(lambda name, cb: registered.append(name)), "ok")
            self.assertIn("qwen38_v2.patches.dflash2_opt_27b", registered)
            self.assertIn("vllm_ascend._310p.worker.v2.model_runner", registered)
            self.assertIn("vllm_ascend._310p.worker.v2.rejection_sampler", registered)
            self.assertIn("qwen38_v2.patches.gdn_ascendc_27b", registered)
            self.assertIn("vllm_ascend._310p.attention.attention_v1", registered)

            # Test speculator + runner hook end-to-end on CPU mock objects
            class FakeSpec:
                num_speculative_tokens = 15
                enable_prob_draft = False
                _q_ids_buf = torch.tensor([[42, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int64)

                def _walk_selector_path_npu(self, cand_ids, scores, idx_map, sampler, chunked):
                    return "orig_walk"

            fake_spec_mod = types.SimpleNamespace(DFlash2Speculator310P=FakeSpec)
            ddtree_27b._patch_dflash2_speculator(fake_spec_mod)
            spec = FakeSpec()
            cand = torch.randint(10, 80, (1, 7, 16), dtype=torch.int32)
            sc = torch.randn((1, 7, 16, 16), dtype=torch.float32)
            dt, dp, ip = spec._walk_selector_path_npu(
                cand, sc, np.array([3], dtype=np.int32), None, np.array([False])
            )
            self.assertEqual(tuple(dt.shape), (1, 15))
            self.assertEqual(tuple(dp.shape), (1, 15, 16))
            self.assertIn(3, spec._ddtree_plans)
            plan_ctx = spec._ddtree_plans[3]
            self.assertEqual(int(plan_ctx.tokens[0, 0].item()), 42)
            self.assertLessEqual(
                _compute_dfs_stack_peak(plan_ctx.parent_idx[0].tolist()), 3
            )

            # Verify runner activates ctx and updates 3D MRoPE positions
            seen_ctx = []

            class FakeRunner:
                def __init__(self):
                    self.speculator = spec
                    self.req_states = types.SimpleNamespace(req_id_to_index={"req-1": 3})
                    self.input_buffers = types.SimpleNamespace(
                        positions=torch.full((3, 32), 500, dtype=torch.int64)
                    )

                def execute_model(self, sched_out):
                    seen_ctx.append(ddtree_27b.get_active_ddtree_ctx())
                    return "ok"

            fake_runner_mod = types.SimpleNamespace(NPUModelRunner310V2=FakeRunner)
            ddtree_27b._patch_model_runner_ddtree(fake_runner_mod)
            runner = FakeRunner()
            sched_out = types.SimpleNamespace(num_scheduled_tokens={"req-1": 16})
            self.assertEqual(runner.execute_model(sched_out), "ok")
            self.assertIs(seen_ctx[0], plan_ctx)
            self.assertIsNone(ddtree_27b.get_active_ddtree_ctx())
            exp_pos = 500 + plan_ctx.depths[0].to(torch.int64)
            self.assertTrue(torch.equal(runner.input_buffers.positions[0, :16], exp_pos))
            self.assertTrue(torch.equal(runner.input_buffers.positions[2, :16], exp_pos))

            # Test RejectionSampler310V2 hook + accepted_leaf persistence into spec._ddtree_prev_leaf
            class FakeRej:
                sampler = types.SimpleNamespace(
                    _temperature_np=np.zeros(8, dtype=np.float32),
                    _top_k_np=np.zeros(8, dtype=np.int32),
                )

                def __call__(self, logits, input_batch, draft_logits):
                    return "orig_rej"

            fake_rej_mod = types.SimpleNamespace(RejectionSampler310V2=FakeRej)
            ddtree_27b._patch_rejection_ddtree(fake_rej_mod)
            rej = FakeRej()
            fake_logits = torch.full((16, 100), -10.0, dtype=torch.float32)
            # Make greedy target match root->node 1 token, then emit bonus token 91
            tok1 = int(plan_ctx.tokens[0, 1].item())
            fake_logits[0, tok1] = 10.0
            fake_logits[1, 91] = 10.0
            fake_batch = types.SimpleNamespace(idx_mapping_np=np.array([3], dtype=np.int32))
            tok_ctx = ddtree_27b.set_active_ddtree_ctx(plan_ctx)
            try:
                s_out, ns_out, _nr_out = rej(fake_logits, fake_batch, None)
            finally:
                ddtree_27b.reset_active_ddtree_ctx(tok_ctx)
            self.assertEqual(int(ns_out.item()), 2)
            self.assertEqual(s_out[0, :2].tolist(), [tok1, 91])
            self.assertEqual(int(spec._ddtree_prev_leaf[3].item()), 1)

            # Strictly inert when QWEN38_DDTREE=0
            os.environ["QWEN38_DDTREE"] = "0"
            self.assertEqual(
                spec._walk_selector_path_npu(
                    cand, sc, np.array([3], dtype=np.int32), None, np.array([False])
                ),
                "orig_walk",
            )
        finally:
            if old is None:
                os.environ.pop("QWEN38_DDTREE", None)
            else:
                os.environ["QWEN38_DDTREE"] = old

    def test_nz64_kv_branch_compaction_and_spec15_init_bridge(self):
        """Verify 16-layer NZ64 KV branch compaction (page-straddling + multi-hop) & spec=15 init bridge."""
        import os
        import types
        import torch
        from qwen38_v2.patches import ddtree_27b

        # 1. NZ64 KV compaction across non-contiguous page boundary & overlapping hops
        # base_pos = 62 (seq_len = 78): pos 62,63 -> phys block 3; pos 64..77 -> phys block 1
        bt = torch.tensor([3, 1, 2, 0], dtype=torch.int32)
        for acc_path in ([0, 5, 6], [0, 2, 3, 7], [0, 1, 2, 3]):
            k_cache = torch.zeros((4, 16, 64, 16), dtype=torch.float16)
            v_cache = torch.zeros((4, 16, 64, 16), dtype=torch.float16)
            # Tag every logical slot [0..77] with a unique fingerprint across all 16 fractals
            for pos in range(78):
                blk = int(bt[pos // 64].item())
                off = pos % 64
                for f in range(16):
                    k_cache[blk, f, off, :] = float(pos * 16 + f)
                    v_cache[blk, f, off, :] = float(-(pos * 16 + f) - 1)
            k_orig = k_cache.clone()
            v_orig = v_cache.clone()

            moved = ddtree_27b.compact_nz64_kv_branch(k_cache, v_cache, bt, 78, acc_path)
            expected_moved = sum(1 for d in range(1, len(acc_path)) if acc_path[d] != d)
            self.assertEqual(moved, expected_moved)

            # Prefix [0..62] (including anchor node 0 at pos 62) must be untouched
            for pos in range(63):
                blk = int(bt[pos // 64].item())
                off = pos % 64
                self.assertTrue(torch.equal(k_cache[blk, :, off, :], k_orig[blk, :, off, :]))
                self.assertTrue(torch.equal(v_cache[blk, :, off, :], v_orig[blk, :, off, :]))

            # Logical slot base_pos + d must now equal original base_pos + acc_path[d]
            for d, node_idx in enumerate(acc_path):
                dst_pos = 62 + d
                src_pos = 62 + node_idx
                dblk, doff = int(bt[dst_pos // 64].item()), dst_pos % 64
                sblk, soff = int(bt[src_pos // 64].item()), src_pos % 64
                self.assertTrue(torch.equal(k_cache[dblk, :, doff, :], k_orig[sblk, :, soff, :]))
                self.assertTrue(torch.equal(v_cache[dblk, :, doff, :], v_orig[sblk, :, soff, :]))

        # Non-DFS path (d > acc_path[d]) must raise ValueError
        with self.assertRaises(ValueError):
            ddtree_27b.compact_nz64_kv_branch(k_cache, v_cache, bt, 78, [0, 3, 1])

        # 2. DFlash2Speculator310P.__init__ num_speculative_tokens=15 bridge
        class FakeDFlash2Spec:
            def __init__(self, vllm_config, device, *args, **kwargs):
                self.device = device
                self.max_slots = 4
                self.block_size = 8
                self.num_spec_tokens = 7
                self.K = 16
                if vllm_config.speculative_config.num_speculative_tokens != self.num_spec_tokens:
                    raise ValueError("mismatch")
                shape = (self.max_slots, self.block_size)
                self._slot_cand_ids = torch.zeros((*shape, self.K), dtype=torch.int32)
                self._slot_draft_probs = torch.zeros((*shape, self.K), dtype=torch.float32)
                self._slot_draft_tokens = torch.full(shape, -1, dtype=torch.int32)
                self._slot_is_prob = torch.zeros(shape, dtype=torch.int32)

            def _walk_selector_path_npu(self, *args, **kwargs):
                return "orig"

            def _store_sparse_draft_probs(self, indices, cand_ids, draft_probs, draft_tokens, is_prob):
                raise AssertionError("orig _store_sparse_draft_probs should be wrapped for slot_w=16")

            def propose(self, *args, **kwargs):
                return torch.zeros((1, 7), dtype=torch.int64)

        mod = types.SimpleNamespace(DFlash2Speculator310P=FakeDFlash2Spec)
        ddtree_27b._patch_dflash2_speculator(mod)

        old = os.environ.pop("QWEN38_DDTREE", None)
        try:
            cfg15 = types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(num_speculative_tokens=15)
            )
            os.environ["QWEN38_DDTREE"] = "0"
            with self.assertRaises(ValueError):
                FakeDFlash2Spec(cfg15, torch.device("cpu"))

            os.environ["QWEN38_DDTREE"] = "1"
            sp = FakeDFlash2Spec(cfg15, torch.device("cpu"))
            self.assertEqual(cfg15.speculative_config.num_speculative_tokens, 15)
            self.assertEqual(sp.block_size, 8)
            self.assertEqual(sp.ddtree_num_spec_tokens, 15)
            self.assertEqual(tuple(sp._slot_cand_ids.shape), (4, 16, 16))
            self.assertEqual(tuple(sp._slot_draft_probs.shape), (4, 16, 16))
            self.assertEqual(tuple(sp._slot_draft_tokens.shape), (4, 16))
            self.assertEqual(tuple(sp._slot_is_prob.shape), (4, 16))

            # Verify _store_sparse_draft_probs dynamic pad to slot_w=16 (#130)
            idx = torch.tensor([2], dtype=torch.int64)
            sp._store_sparse_draft_probs(
                idx,
                torch.ones((1, 7, 16), dtype=torch.int32),
                torch.full((1, 15, 16), 0.25, dtype=torch.float32),
                torch.arange(1, 16, dtype=torch.int32).unsqueeze(0),
                torch.tensor([1], dtype=torch.int32),
            )
            self.assertEqual(sp._slot_draft_tokens[2, :15].tolist(), list(range(1, 16)))
            self.assertEqual(int(sp._slot_draft_tokens[2, 15].item()), -1)
            self.assertEqual(sp._slot_is_prob[2, :15].tolist(), [1] * 15)
            self.assertEqual(int(sp._slot_is_prob[2, 15].item()), 0)

            # Verify propose dummy_run / chunked width-7 return pads cleanly to 15
            dummy_dt = sp.propose(
                types.SimpleNamespace(num_reqs=1, num_tokens=1),
                None, None, None, None, None, None, dummy_run=True,
            )
            self.assertEqual(tuple(dummy_dt.shape), (1, 15))
        finally:
            if old is None:
                os.environ.pop("QWEN38_DDTREE", None)
            else:
                os.environ["QWEN38_DDTREE"] = old

    def test_preflight_e2e_prepare_sample_propose_and_tp4_lockstep(self):
        """Verify all 4 #114 catches + #115 TP4 global top-k & RNG lockstep."""
        import os
        import types
        import torch
        from qwen38_v2.patches import ddtree_27b

        old = os.environ.pop("QWEN38_DDTREE", None)
        try:
            os.environ["QWEN38_DDTREE"] = "1"
            # Build fixed 16-node tree where node 0 has children 1, 5, 10 (5 has child 6)
            parent = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11, 12, 13, 14]
            depths = [0, 1, 2, 3, 4, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6]
            toks = [100] + [10 + i for i in range(15)]
            mask, bits = build_tree_causal_mask(parent)

            # 1. Verify TP4 deterministic RNG lockstep & global top-k merge across 4 shards
            u_ranks = [ddtree_27b._deterministic_tp_u_rand(7, 2, torch.device("cpu")) for _ in range(4)]
            for r in range(1, 4):
                self.assertTrue(torch.equal(u_ranks[0], u_ranks[r]))

            full_logits = torch.randn((16, 128), dtype=torch.float32)
            shards = [full_logits[:, r * 32 : (r + 1) * 32] for r in range(4)]

            class FakeTPGroup:
                world_size = 4

                def __init__(self, all_tensors):
                    self._all = all_tensors

                def all_gather(self, x, dim=-1):
                    # Concatenate all 4 ranks' local tensors along dim
                    return torch.cat(self._all, dim=dim)

            loc_vals_list, loc_ids_list = [], []
            for r in range(4):
                v_r, i_r = torch.topk(shards[r], k=16, dim=-1)
                loc_vals_list.append(v_r)
                loc_ids_list.append((i_r + r * 32).to(torch.int32))

            class FakeTPPair:
                world_size = 4

                def all_gather(self, x, dim=-1):
                    return torch.cat(loc_vals_list if x.dtype == torch.float32 else loc_ids_list, dim=dim)

            g_vals, g_ids = ddtree_27b._gather_tp_global_topk(shards[0], 0, 16, tp_group=FakeTPPair())
            ref_vals, ref_ids = torch.topk(full_logits, k=16, dim=-1)
            self.assertTrue(torch.equal(g_ids, ref_ids.to(torch.int32)))
            self.assertTrue(torch.allclose(g_vals, ref_vals))

            # 2. End-to-end prepare_inputs -> sample (num_rejected=16-ns, packed_cpu) -> propose (aux gather)
            propose_seen = {}

            class FakeSpec:
                def __init__(self):
                    self._ddtree_plans = {}
                    self._ddtree_prev_leaf = {}
                    self._ddtree_last_verified = {}

                def _walk_selector_path_npu(self, *a, **kw):
                    return "orig"

                def propose(self, input_batch, attn_metadata, slot_mappings, last_h, aux_h, ns, nr, *a, **kw):
                    propose_seen["num_tokens"] = input_batch.num_tokens
                    propose_seen["positions"] = input_batch.positions.tolist()
                    propose_seen["seq_lens_np"] = input_batch.seq_lens_np.tolist()
                    propose_seen["aux_rows"] = aux_h[0][:, 0].tolist()
                    propose_seen["last_h_rows"] = last_h[:, 0].tolist()
                    propose_seen["nr"] = nr.tolist()
                    return "proposed"

            ddtree_27b._patch_dflash2_speculator(types.SimpleNamespace(DFlash2Speculator310P=FakeSpec))
            spec = FakeSpec()
            ctx = ddtree_27b.DDTreeStepContext(
                tokens=torch.tensor([toks], dtype=torch.int32),
                parent_idx=torch.tensor([parent], dtype=torch.int32),
                depths=torch.tensor([depths], dtype=torch.int32),
                tree_mask=torch.tensor([mask], dtype=torch.int32),
                tree_mask_bits=torch.tensor([bits], dtype=torch.uint16),
                conv_rings={},
                kv_layers={},
                req_slot=0,
                spec_ref=spec,
            )
            spec._ddtree_plans[0] = ctx

            # Greedy logits where sibling branch [0 -> 5 -> 6] wins + bonus token 99!
            logits_16 = torch.full((16, 128), -10.0, dtype=torch.float32)
            logits_16[0, toks[5]] = 10.0   # root 0 picks child 5 (toks[5]=14)
            logits_16[5, toks[6]] = 10.0   # node 5 picks child 6 (toks[6]=15)
            logits_16[6, 99] = 10.0        # node 6 emits bonus 99 (stops -> path=[0,5,6], ns=3)

            class FakeRunner:
                def __init__(self):
                    self.speculator = spec
                    self.req_states = types.SimpleNamespace(req_id_to_index={"r0": 0})
                    self.input_buffers = types.SimpleNamespace(
                        positions=torch.arange(200, 216, dtype=torch.int64)
                    )
                    self.sampler = types.SimpleNamespace(
                        _temperature_np=np.zeros(4, dtype=np.float32),
                        _top_k_np=np.zeros(4, dtype=np.int32),
                    )
                    self.rejection_sampler = types.SimpleNamespace(
                        num_speculative_steps=15,
                        _packed_dev=torch.zeros(64, dtype=torch.int32),
                        _packed_cpu=torch.zeros(64, dtype=torch.int32),
                        _copy_event=None,
                        _copy_pending=False,
                        _pending_num_reqs=0,
                    )
                    # Match Qwen3_5ForConditionalGeneration nested language_model.{lm_head, logits_processor}
                    self.model = types.SimpleNamespace(
                        language_model=types.SimpleNamespace(
                            lm_head=types.SimpleNamespace(shard_indices=None),
                            logits_processor=lambda lm_head, h, skip_gather=True: logits_16,
                        )
                    )
                    self.pos_seen_by_model = None

                def _prepare_inputs_310p(self, sched_out):
                    # Simulates vLLM overwriting positions with linear [200..215]
                    lin = torch.arange(200, 216, dtype=torch.int64)
                    self.input_buffers.positions.copy_(lin)
                    return types.SimpleNamespace(
                        num_reqs=1,
                        num_tokens=16,
                        num_draft_tokens=15,
                        idx_mapping_np=np.array([0], dtype=np.int32),
                        logits_indices=torch.arange(16, dtype=torch.int64),
                        positions=lin,
                        seq_lens_np=np.array([216], dtype=np.int32),
                    )

                def sample(self, h, ib, grammar=None):
                    raise AssertionError("orig_sample should be bypassed by DDTree sample hook")

                def execute_model(self, sched_out):
                    self._last_ib = self._prepare_inputs_310p(sched_out)
                    self.pos_seen_by_model = self._last_ib.positions.tolist()
                    self._last_h = torch.arange(16, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
                    return None

                def sample_tokens(self, grammar_output=None):
                    so, ns, nr = self.sample(self._last_h, self._last_ib, grammar_output)
                    spec.propose(self._last_ib, None, None, self._last_h, [self._last_h], ns, nr)
                    return so, ns, nr

            ddtree_27b._patch_model_runner_ddtree(types.SimpleNamespace(NPUModelRunner310V2=FakeRunner))
            # Simulate sampling_27b_310p wrapping FakeRunner.sample OUTSIDE _ddtree_sample with @functools.wraps
            import functools

            prev_s = FakeRunner.sample

            @functools.wraps(prev_s)
            def _fake_sharded_outer(self, *a, **kw):
                raise AssertionError("sampling_27b_310p outer wrapper must be re-wrapped by _ddtree_sample")

            FakeRunner.sample = _fake_sharded_outer
            runner = FakeRunner()
            # Separate vLLM V1 MRv2 RPCs: execute_model() re-asserts outermost sample hook & returns BEFORE sample_tokens()!
            runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={"r0": 16}))
            self.assertIsNone(ddtree_27b.get_active_ddtree_ctx())
            self.assertIs(runner._ddtree_pending_ctx, ctx)
            so, ns, nr = runner.sample_tokens(None)
            self.assertIsNone(runner._ddtree_pending_ctx)
            self.assertIsNotNone(prev_s)

            # Check Fix 1: model saw tree depths [200 + depths[i]] AFTER _prepare_inputs_310p!
            self.assertEqual(runner.pos_seen_by_model, [200 + d for d in depths])
            # Check Fixes 2 & 3: sampled width == 16, ns == 3, num_rejected == 16 - 3 == 13!
            self.assertEqual(tuple(so.sampled_token_ids.shape), (1, 16))
            self.assertEqual(so.sampled_token_ids[0, :3].tolist(), [toks[5], toks[6], 99])
            self.assertEqual(so.sampled_token_ids[0, 3:].tolist(), [-1] * 13)
            self.assertEqual(int(ns.item()), 3)
            self.assertEqual(int(nr.item()), 13)
            self.assertEqual(int(spec._ddtree_prev_leaf[0].item()), 6)
            # Check Fix 4: propose gathered aux_hidden_states along acc_path=[0, 5, 6] & anchor_pos=203!
            self.assertEqual(propose_seen["num_tokens"], 3)
            self.assertEqual(propose_seen["aux_rows"], [0.0, 5.0, 6.0])
            self.assertEqual(propose_seen["last_h_rows"], [0.0, 5.0, 6.0])
            self.assertEqual(propose_seen["positions"], [200, 201, 202])
            self.assertEqual(propose_seen["seq_lens_np"], [203])
            self.assertEqual(propose_seen["nr"], [0])
        finally:
            if old is None:
                os.environ.pop("QWEN38_DDTREE", None)
            else:
                os.environ["QWEN38_DDTREE"] = old


if __name__ == "__main__":
    unittest.main()
