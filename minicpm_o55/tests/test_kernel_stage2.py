"""CPU-only tests for worker registration, safety gates and MRv2 adapters."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import torch

from minicpm_o55.csrc import roofline_310p as roof
from minicpm_o55.csrc import stage2_310p as stage2


class Stage2Tests(unittest.TestCase):
    def test_media_prefill_bypass(self):
        class Inner:
            config = NS(mrope_mode='canvas')
            def __call__(self, *args, **kwargs):
                return 'aot'
            def forward(self, *args, **kwargs):
                return 'eager'

        stage2._canvas_prefill(NS(Qwen3_5Model=Inner))
        model = Inner()
        self.assertEqual(model(1, 2, None, None), 'aot')
        self.assertEqual(model(None, 2, None, 3), 'eager')
        self.assertEqual(model(None, 2, inputs_embeds=3), 'eager')
        model.config.mrope_mode = 'disabled'
        self.assertEqual(model(None, 2, None, 3), 'aot')

    def setUp(self):
        env = mock.patch.dict(os.environ, {'O55_CANVAS_310P': '0', 'O55_STAGE2': ''})
        self.addCleanup(env.stop)
        env.start()
        self.hooks = []
        self.add = lambda name, cb: self.hooks.append((name, cb)) if not name.endswith('.qwen3_5') else None

    def test_dormant(self):
        stage2.register(self.add)
        self.assertFalse(self.hooks)
        os.environ['O55_STAGE2'] = 'w8_ba'
        with self.assertRaises(ValueError):
            stage2.register(self.add)
        self.assertFalse(self.hooks)

    def test_pinned_dso_and_scoped_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ.update(O55_STAGE2='moe,gdn_decode,gdn_prefill', O55_KERNEL_DIR=tmp,
                              QWEN4_GDN_MERGE_BA='1')
            with self.assertRaises(FileNotFoundError):
                stage2.register(self.add)
            self.assertFalse(self.hooks)
            for name in ('libo55_moe.so', 'libo55_prefill.so'):
                (root/name).touch()
            stage2.register(self.add)
            self.assertEqual(os.environ['QWEN4_GDN_MERGE_BA'], '0')
            self.assertEqual(os.environ['QWEN4_MOE_SHARED_OVERLAP'], '0')
            self.assertEqual(os.environ['QWEN4_MOE_SHARED_CUBE'], '0')
            self.assertEqual(Path(os.environ['QWEN4_MOE_GDN_LIB']), (root/'libo55_moe.so').resolve())
            self.assertCountEqual([n.split('.')[-1] for n,_ in self.hooks],
                                  ['gdn_310', 'layernorm', 'gdn_310', 'fused_moe'])
            with self.assertRaises(RuntimeError):
                stage2._verify_lib(NS(_name=str(root/'stale.so')), root/'libo55_moe.so')

    def test_filter(self):
        os.environ['O55_STAGE2'] = 'filter'
        stage2.register(self.add)
        self.assertCountEqual([n.split('.')[-1] for n,_ in self.hooks], ['sample', 'sampler'])
        native = mock.Mock(return_value='ok')
        with mock.patch.dict(sys.modules, {'torch_npu': NS(npu_top_k_top_p=native)}):
            for name, cb in self.hooks:
                module = NS(__name__=name, apply_top_k_top_p=None)
                cb(module)
                logits = torch.randn(1, 256)
                self.assertIs(module.apply_top_k_top_p(logits, None, None), logits)
                result = module.apply_top_k_top_p(logits, torch.tensor([20]), torch.tensor([.95]).half())
                self.assertEqual(result, 'ok')
                self.assertEqual(native.call_args.kwargs['k'].dtype, torch.int32)
                self.assertEqual(native.call_args.kwargs['p'].dtype, logits.dtype)
        self.assertEqual(native.call_count, 2)

    def test_audit_capture_and_first_replay(self):
        class Manager:
            cudagraph_mode = 'FULL_DECODE_ONLY'

            def capture(self):
                self.graphs = {1: 'a', 2: 'b'}
                return 13

            def run_fullgraph(self, desc, metadata=None):
                return self.graphs[desc], metadata

        os.environ['O55_STAGE2'] = 'audit'
        stage2.register(self.add)
        self.assertEqual(len(self.hooks), 1)
        callback = self.hooks[0][1]
        for _ in range(2):
            callback(NS(ModelAclGraphManager310=Manager))
        with mock.patch.object(stage2, '_info') as info:
            manager = Manager()
            self.assertEqual(manager.capture(), 13)
            self.assertEqual(manager.run_fullgraph(1, metadata=9), ('a', 9))
            self.assertEqual(manager.run_fullgraph(1), ('a', None))
            self.assertEqual(manager.run_fullgraph(2), ('b', None))
            self.assertEqual(info.call_count, 3)

    def test_dense_allowlist(self):
        def module(shape):
            return NS(quant_method='unquantized', weight=NS(shape=shape))
        inventory = [('lm_head', module((62048, 2048)))]
        for i in range(40):
            base = f'model.layers.{i}.'
            for field, shape in [('mlp.shared_expert.gate_up_proj', (256, 2048)),
                                 ('mlp.shared_expert.down_proj', (2048, 128)),
                                 ('mlp.gate', (256, 2048)), ('mlp.shared_expert_gate', (1, 2048)),
                                 ('mlp.experts', (256, 256, 2048))]:
                inventory.append((base+field, module(shape)))
            attn = [('self_attn.qkv_proj', (2560, 2048)), ('self_attn.o_proj', (2048, 1024))]
            gdn = [('linear_attn.in_proj_ba', (16, 2048)), ('linear_attn.in_proj_qkvz', (3072, 2048)),
                   ('linear_attn.out_proj', (2048, 1024))]
            for field, shape in (attn if i%4 == 3 else gdn):
                inventory.append((base+field, module(shape)))
        for f, count in [('w8_attn', 20), ('w8_gdn', 60), ('w8_shared', 80)]:
            self.assertEqual(len(stage2._dense_plan(inventory, [f])), count)
        plan = stage2._dense_plan(inventory, stage2._DENSE)
        self.assertEqual(len(plan), 160)
        self.assertFalse(any(n.endswith(('in_proj_ba', 'lm_head', '.gate', 'shared_expert_gate'))
                             for n, _ in plan))
        with self.assertRaises(ValueError):
            stage2._dense_plan(inventory[:-1], stage2._DENSE)
        inventory[-1][1].weight.shape = (2048, 1536)
        with self.assertRaises(ValueError):
            stage2._dense_plan(inventory, stage2._DENSE)

    def test_state_traffic(self):
        a = roof.decode(1, 4096)
        b = roof.decode(1, 4096, fp32_ssm=True)
        self.assertEqual(b['bytes']['state'] - a['bytes']['state'], 15728640)
        self.assertAlmostEqual(a['hbm_ms'], 8.06, places=2)


if __name__ == '__main__':
    unittest.main()
