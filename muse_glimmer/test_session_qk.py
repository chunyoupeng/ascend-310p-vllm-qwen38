"""Verify the worker switch, not NPU arithmetic (see bench_hot_qk.py)."""
import io
import json
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from muse_glimmer.s6 import session_qk as qk


class Bits(int):
    def cpu(self):
        return self

    def contiguous(self):
        return self

    def view(self, _):
        return self

    def __ne__(self, other):
        return NS(sum=lambda: int(int(self) != int(other)))


class SessionQK(unittest.TestCase):
    def setUp(self):
        self.writes = []
        self.calls = 0
        self.different = False
        self.raise_in_joint = False

        def joint(frame, pos, hidden):
            self.calls += 1
            if self.raise_in_joint:
                raise RuntimeError('aborted candidate')
            return frame.attn(Bits(1), Bits(9 if self.different else 2), Bits(3))

        class Attention:
            head_dim, q_size, kv_size = 128, 1024, 128
            scale_query_by, qk_norm, use_qk_norm = 3.87, None, True

            def qkv_proj(layer, hidden):
                return (None, None)

            def attn(layer, q, k, v):
                self.writes.append((q, k, v))

            def attend(layer, positions, hidden_states):
                return layer.attn(Bits(1), Bits(2), Bits(3))

        class Runner:
            def execute_model(runner, turn):
                for i in range(52):
                    layer = Attention()
                    layer.layer_idx, layer.rotary_emb = i, None if i % 4 == 3 else True
                    hidden = NS(device=NS(type='npu'), dtype='half', shape=(turn.total_num_scheduled_tokens, 6656))
                    layer.attend(NS(numel=lambda: turn.total_num_scheduled_tokens), hidden)

        qk._patch_attention(NS(MuseGlimmerAttention=Attention))
        qk._patch_runner(NS(NPUModelRunner310V2=Runner))
        self.runner = Runner()
        self.enterContext(patch.dict(sys.modules, {
            'vllm.distributed': NS(get_tensor_model_parallel_rank=lambda: 3),
            'torch': NS(npu=NS(is_current_stream_capturing=lambda: False), float16='half', int16='bits'),
            'muse_glimmer.s6.bench_hot_qk': NS(joint=joint),
        }))

    def run_turn(self, mode, rows=52, start=13824, token=1):
        req = NS(sampling_params=NS(extra_args={'muse_hot_qk': mode}), mm_features=[], req_id='t',
                 num_computed_tokens=start, prompt_token_ids=[token] * (start + rows))
        batch = NS(scheduled_new_reqs=[req], num_scheduled_tokens={'t': rows},
                   total_num_scheduled_tokens=rows, scheduled_spec_decode_tokens={})
        self.writes.clear()
        with redirect_stdout(io.StringIO()) as log:
            self.runner.execute_model(batch)
        self.assertEqual(self.writes, [(1, 2, 3)] * 52)
        return json.loads(log.getvalue().split('[Muse hot QK] ')[1]) if log.getvalue() else None

    def test_verified_input_only(self):
        self.assertIsNone(self.run_turn('joint'))
        self.assertIsNone(self.run_turn('audit', start=0))
        self.assertIsNone(self.run_turn('audit', rows=65))
        self.assertEqual(self.calls, 0)
        for n in (52, 60):
            audit = self.run_turn('audit', rows=n)
            self.assertTrue(audit['complete'])
            self.assertEqual((audit['rank'], audit['layers'], audit['rope']), (3, 52, 39))
            self.assertIsNone(self.run_turn('joint', rows=n, token=2))
            self.assertTrue(self.run_turn('joint', rows=n)['complete'])
        self.assertEqual(self.calls, 208)

    def test_mismatch_never_writes_candidate_or_allows_reuse(self):
        self.run_turn('audit')
        self.different = True
        result = self.run_turn('audit')
        self.assertEqual(result['mismatches'], 52)
        self.assertFalse(result['complete'])
        self.assertIsNone(self.run_turn('joint'))

    def test_failed_audit_clears_context(self):
        self.raise_in_joint = True
        with self.assertRaisesRegex(RuntimeError, 'aborted candidate'):
            self.run_turn('audit')
        self.assertIsNone(qk._current.get())
        self.assertIsNone(self.run_turn('joint'))
