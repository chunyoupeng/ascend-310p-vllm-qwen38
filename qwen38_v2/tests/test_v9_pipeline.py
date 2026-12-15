# SPDX-License-Identifier: Apache-2.0
"""Offline v9 dependency/dispatch checks. Real data requires the halfstate bench."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2 import patches
from qwen38_v2.patches import v9_pipeline as v9
from qwen38_v2.tests.test_bench_v8_pipeline_edges import EdgeSim
from qwen38_v2.tests.test_v8_pipeline import Stream, Tensor


class V9Tests(unittest.TestCase):
    def test_disabled(self):
        with (patch.dict(os.environ, {}, clear=True), patch.object(v9.edges, 'install') as install,
              patch.object(v9.edges, '_attach') as attach):
            v9.install()
            install.assert_called_once_with()
            self.assertIs(v9.edges._attach, attach)
            os.environ['QWEN38_V9_PIPELINE'] = '1'
            with self.assertRaises(ValueError):
                v9.install()

    def test_whole_ba_and_input_projection(self):
        x, q, r, ba, b, a, mixed = NS(shape=(4096, 5120)), object(), object(), object(), object(), object(), object()
        z = NS(reshape=Mock(return_value='z'))
        qkvz = NS(split=Mock(return_value=(mixed, z)))
        gdn = NS(in_proj_ba=Mock(return_value=(ba, None)), split_ba=Mock(return_value=(b, a)),
                 in_proj_qkvz=Mock(return_value=(qkvz, None)))
        layer = NS(linear_attn=gdn, _edge_receiver=False, input_layernorm=NS(weight=1, variance_epsilon=1.e-6))
        dense = NS(dense_add_rmsnorm_quant=Mock(return_value=(x, q, r)))
        expected = (r, mixed, 'z', b, a)
        self.assertEqual(v9._inputs(layer, [object()], dense), expected)
        gdn.in_proj_ba.assert_called_once_with(x)
        gdn.split_ba.assert_called_once_with(ba)
        z.reshape.assert_called_once_with(4096, 12, 128)
        layer._edge_receiver = True
        gdn.in_proj_ba.reset_mock()
        self.assertEqual(v9._inputs(layer, [object(), r, x, qkvz, object()], dense), expected)
        gdn.in_proj_ba.assert_called_once_with(x)
        gdn.in_proj_qkvz.assert_called_once_with(q)
        dense.dense_add_rmsnorm_quant.assert_called_once()

    def test_core_order(self):
        for rows in (4096, 3584):
            for route in 'BD':
                with self.subTest(rows=rows, route=route):
                    self.check_order(rows, route)

    def check_order(self, rows, route):
        sim = EdgeSim()
        sim.ops = NS(vllm=NS(qwen38_v5_mm=lambda q, *args: q,
                              qwen38_gdn_rmsnorm_gated_quant_matmul_310p=lambda core, *args: core))
        linear = NS(weight=1, weight_scale=2)
        layer = NS(linear_attn=NS(norm=NS(activation='silu', weight=1, eps=1.e-6), out_proj=linear),
                   _edge_route=route, _edge_next=(1, 2, 3, 1.e-6),
                   post_attention_layernorm=NS(weight=1, variance_epsilon=1.e-6),
                   mlp=NS(gate_up_proj=linear, down_proj=linear))
        r = Tensor([1] * rows)
        r.new_empty = lambda shape: Tensor([])
        completed = []
        half = rows // 2

        def enqueue(i):
            self.assertIs(sim.active, sim.main)
            y = Tensor([None] * half)

            def compute():
                self.assertEqual(completed, list(range(i)))
                y.write(range(i * half, (i + 1) * half))
                completed.append(i)

            sim.main.commands.append(compute)
            return y

        def norm(torch, dense, out, post, weight, span, next_r, x, eps):
            q = Tensor([None] * half)

            def work():
                next_r[span].write([a + b for a, b in zip(out[span].read(), post[span].read())])
                x[span].write([2 * a for a in next_r[span].read()])
                q.write([a + 3 for a in x[span].read()])

            sim.main.commands.append(work)
            return q, None

        parts = NS(first=lambda: enqueue(0), second=lambda: enqueue(1))
        with patch.object(v9.edges.pipe, 'mlp', sim.mlp), patch.object(v9.edges, 'norm_into', norm):
            result = v9._run(sim, None, sim, 1, Stream(), layer, r, r, parts)
        sim.main.drain()
        self.assertEqual(completed, [0, 1])
        self.assertTrue(sim.log[0][1], 'second GDN half must be queued but not waited on by AR0')
        self.assertEqual([v for v, _ in sim.log], [0, half, 3, 12 * half + 3])
        out, post, next_r, x, q = result
        self.assertEqual(post.read(), [4 * v + 1 for v in range(rows)])
        self.assertEqual(out.read(), [12 * v for v in post.read()])
        if route == 'D':
            self.assertEqual(next_r.read(), [13 * a for a in post.read()])
            self.assertEqual(x.read(), [2 * a for a in next_r.read()])
            self.assertEqual(q.read(), [a + 3 for a in x.read()])
        else:
            self.assertEqual([next_r.read(), x.read(), q.read()], [[], [], []])

    def test_dispatch_and_fail_closed(self):
        layers = []
        for i in range(64):
            label = 'full_attention' if i % 4 == 3 else 'linear_attention'
            layers.append(NS(layer_type=label, _edge_route='D' if i % 4 < 2 else 'B',
                             linear_attn=NS(prefix=str(i)), _edge_receiver=i != 0,
                             forward=Mock(return_value=(('h', 'r', 'x', 'q'), 'post'))))
        model = NS(model=NS(layers=layers))
        old, full = layers[1].forward, layers[3].forward
        h = Tensor([0] * 4096)
        original_h = (h, 'r', 'x', 'q')
        ops = NS()
        torch = NS(ops=NS(vllm=ops), float16='fp16', npu=NS(Stream=Stream, is_current_stream_capturing=lambda: False))
        meta = NS(num_actual_tokens=4096, num_prefills=1, num_decodes=0, spec_sequence_masks=None)
        context = NS(attn_metadata={'1': meta})
        stubs = {'torch': torch, 'torch_npu': NS(get_npu_format=lambda x: 2),
                 'vllm.distributed': NS(get_tp_group=lambda: NS(device_communicator=NS(shm_comm=1))),
                 'vllm.forward_context': NS(get_forward_context=lambda: context),
                 'vllm.utils.torch_utils': NS(direct_register_custom_op=lambda op_name, op_func, **kw:
                                             setattr(ops, op_name, op_func))}
        registry = NS(_import_peer_module=lambda name: NS(_SHM_LIB=1))
        prepare = Mock(return_value=None)
        with (patch.dict(sys.modules, stubs), patch.object(v9, 'torch', None, create=True),
              patch.object(patches, 'v9_halfstate', NS(prepare=prepare), create=True),
              patch.object(v9, '_inputs', return_value=(h, 1, 2, 3, 4)),
              patch.object(v9, '_run', return_value=(11, 12, 13, 14, 15)) as run):
            v9._attach(model, registry)
            self.assertIs(full, layers[3].forward)
            forward = layers[1].forward
            for overrides in (dict(num_prefills=2), dict(num_decodes=1), dict(num_spec_decodes=1),
                              dict(spec_sequence_masks=[]), dict(num_actual_tokens=4095)):
                with patch.dict(vars(meta), overrides):
                    self.assertEqual(forward(original_h, 'post', None), old.return_value)
            with patch.object(torch.npu, 'is_current_stream_capturing', lambda: True):
                self.assertEqual(forward(original_h, 'post', None), old.return_value)
            q8 = (Tensor([0] * 8), 'r', 'x', 'q')
            self.assertEqual(forward(q8, 'post', None), old.return_value)
            old.assert_called_with(q8, 'post', None)
            prepare.assert_not_called()
            self.assertEqual(forward(original_h, 'post', None), old.return_value)
            prepare.assert_called_once_with(layers[1].linear_attn, meta, 1, 3, 4)
            run.assert_not_called()
            old.reset_mock()
            prepare.return_value = object()
            self.assertEqual(forward(original_h, 'post', None), ((11, 13, 14, 15), 12))
            run.side_effect = RuntimeError('live state changed')
            with self.assertRaisesRegex(RuntimeError, 'live state changed'):
                forward(original_h, 'post', None)
            old.assert_not_called()


if __name__ == '__main__':
    unittest.main()
