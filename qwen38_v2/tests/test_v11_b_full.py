# SPDX-License-Identifier: Apache-2.0
"""CPU dependency and tap-carrier tests; apply v11_b_full.patch to v11-B first."""
import inspect
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2 import patches
from qwen38_v2.patches import v11_b_full as bf, v8_pipeline_edges as edges, v9_lookahead as ahead
from qwen38_v2.tests.test_bench_v8_pipeline_edges import EdgeSim
from qwen38_v2.tests.test_v8_pipeline import Stream, Tensor


class BFullTests(unittest.TestCase):
    def test_preflight(self):
        torch = NS(int8='i8', float32='f32')
        proj = NS(weight=NS(shape=(5120, 3584), dtype='i8'), weight_scale=NS(shape=(3584,), dtype='f32'))
        full = NS(self_attn=NS(qkv_proj=proj))
        with patch.dict(os.environ, {'QWEN38_V11_DENSE': '1', 'QWEN38_V10_ATTN_OUT': '1'}, clear=True):
            bf.check(torch, full)
            for key in ('QWEN38_V11_DENSE_NZ_DOWN', 'QWEN38_V11_EARLY_AR'):
                with patch.dict(os.environ, {key: '1'}), self.assertRaises(ValueError):
                    bf.check(torch, full)
            proj.bias = object()
            with self.assertRaises(RuntimeError):
                bf.check(torch, full)

    def test_eight_passthrough(self):
        values = tuple(range(8))
        self.assertIs(bf.complete(values, None, None), values)
        with self.assertRaises(RuntimeError):
            bf.complete(values[:5], None, None)

    @unittest.skipUnless(hasattr(edges, 'residual_target'), 'needs v11-B edge base')
    def test_both_spans(self):
        for rows in (3584, 4096):
            sim = EdgeSim()
            full = NS(input_layernorm=NS(weight=1, variance_epsilon=1e-6),
                      self_attn=NS(qkv_proj=NS(weight=2, weight_scale=3)))
            starts = []

            def norm(torch, x, r, w, dst, fp16, eps):
                self.assertIsNone(fp16)
                starts.append((x.start, len(sim.log)))
                q = sim.empty_like(x)

                def work():
                    dst.write([p + v for p, v in zip(x.read(), r.read())])
                    q.write([a + w for a in dst.read()])

                sim.main.commands.append(work)
                return q, None

            def mm(q, w, scale, xs):
                result = sim.empty_like(q)
                sim.main.commands.append(lambda: result.write([v * w + scale for v in q.read()]))
                return result

            y = Tensor(list(range(rows)))
            with (patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, v11_dense=NS(norm_into=norm)),
                  patch.object(edges.pipe, 'mlp', sim.mlp)):
                result = bf.run(sim, edges, None, sim, 1, Stream(), mm, Tensor([1] * rows),
                                None, y.__getitem__, full)
            sim.main.drain()
            self.assertEqual(starts, [(0, 3), (rows // 2, 4)])
            self.assertEqual([v for v, _ in sim.log], [0, rows // 2, 3, 6*rows + 3])
            out, post, next_r, qkv = result
            self.assertEqual(post.read(), [4*i+1 for i in range(rows)])
            self.assertEqual(out.read(), [12*p for p in post.read()])
            self.assertEqual(next_r.read(), [13*p for p in post.read()])
            self.assertEqual(qkv.read(), [(13*p + 1)*2 + 3 for p in post.read()])

    @unittest.skipUnless('full' in inspect.signature(ahead._group).parameters, 'needs v11_b_full.patch')
    def test_all_16_q8_groups_and_fake_schema(self):
        layers = []
        for i in range(64):
            def forward(h, r, pos, i=i):
                result = Tensor([i] * 8)
                if i % 4 < 2:
                    result = (result, i, i+1, i+2)
                return result, 100+i

            proj = Mock(return_value=(f'QKV{i}', None))
            proj.weight, proj.weight_scale, proj.bias = NS(shape=(5120, 3584), dtype=1), NS(shape=(3584,), dtype=2), None
            layers.append(NS(_edge_route='DDBC'[i%4], _edge_receiver=i>0,
                             layer_type='full_attention' if i%4 == 3 else 'linear_attention',
                             input_layernorm=NS(weight=i, variance_epsilon=1.e-6),
                             self_attn=NS(qkv_proj=proj), linear_attn=NS(prefix=str(i)), forward=forward))

        def norm(h, r, w, eps, **kwargs):
            self.assertEqual((h.read(), r), ([w-1]*8, 99+w))
            self.assertFalse(kwargs['emit_fp16'])
            return None, w, 200+w

        dense = NS(dense_add_rmsnorm_quant=norm)
        ops, fake = NS(), NS()
        torch = NS(ops=NS(vllm=ops), npu=NS(Stream=Stream), int8=1, float32=2, empty_like=lambda x: x.shape)
        registry = NS(_import_peer_module=lambda name: dense if name.startswith('dense') else NS(_SHM_LIB=1))

        def register(op_name, op_func, fake_impl, **kw):
            setattr(ops, op_name, op_func)
            setattr(fake, op_name, fake_impl)

        stubs = {'torch': torch, 'torch_npu': NS(),
                 'vllm.distributed': NS(get_tp_group=lambda: NS(device_communicator=NS(shm_comm=1))),
                 'vllm.forward_context': NS(get_forward_context=None),
                 'vllm.utils.torch_utils': NS(direct_register_custom_op=register)}
        env = {'QWEN38_V11_DENSE': '1', 'QWEN38_V10_ATTN_OUT': '1', 'QWEN38_V11_B_FULL_OVERLAP': '1'}
        with (patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, stubs),
              patch.object(ahead, 'torch', None, create=True),
              patch.object(patches, 'v9_halfstate', NS(prepare_split=Mock()), create=True)):
            ahead._attach(NS(model=NS(layers=layers)), registry)
            x = NS(shape=(8, 5120), new_empty=lambda shape: shape)
            self.assertEqual(fake.qwen38_v11_b_full([x], '0'), ((8, 5120),)*7 + ((8, 3584),))
            for i in range(0, 64, 4):
                h, r = Tensor([0] * 8), None
                if i:
                    h = (h, 0, 1, 2)
                for j in range(i, i+3):
                    h, r = layers[j].forward(h, r, None)
                    self.assertEqual((h[0].read(), r), ([j]*8, 100+j))
                self.assertEqual(h[1:], (203+i, f'QKV{i+3}'))
                layers[i+3].self_attn.qkv_proj.assert_called_once_with(i+3)
