# SPDX-License-Identifier: Apache-2.0
"""No-torch stream dependency and raw launch tests for the edge experiment."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from qwen38_v2.patches import v8_pipeline as pipe
from qwen38_v2.patches import v8_pipeline_edges as edges
from qwen38_v2.tests.test_v8_pipeline import Sim, Stream, Tensor


class EdgeSim(Sim):
    def cat(self, tensors, dim):
        out = Tensor([None] * sum(t.shape[0] for t in tensors))
        self.active.commands.append(lambda: out.write([x for t in tensors for x in t.read()]))
        return out


class EdgeTests(unittest.TestCase):
    def test_schedule(self):
        for rows in (3584, 4096):
            for mode in 'AEBCD':
                with self.subTest(rows=rows, mode=mode):
                    self.check_schedule(rows, mode)

    def test_early_schedule(self):
        for rows in (3584, 4096):
            for mode in 'BD':
                with self.subTest(rows=rows, mode=mode):
                    self.check_schedule(rows, mode, True)

    def check_schedule(self, rows, mode, early=False):
        sim, side = EdgeSim(), Stream()
        side.synchronize = side.drain
        launches = []

        def kick(comm, dst, src, n):
            self.assertIs(sim.active, side)
            self.assertEqual(n, rows // 2)
            launches.append(len(projected))

            def run():
                sim.log.append((src.read()[0], sim.main.cursor < len(sim.main.commands)))
                dst.write([4 * v for v in src.read()])

            side.commands.append(run)
            return 0

        sim.shm_v11_kick = kick
        residual = Tensor([1] * rows)
        rr, x = Tensor([None] * rows), Tensor([None] * rows)
        projected, inputs = [], []

        def project(span):
            projected.append(span)
            y = Tensor([None] * (span.stop - span.start))
            sim.active.commands.append(lambda: y.write(range(span.start, span.stop)))
            return y

        def next_input(out, r, span):
            inputs.append(span)
            qkvz = Tensor([None] * (span.stop - span.start))

            def compute():
                rr[span].write([a + b for a, b in zip(out[span].read(), r[span].read())])
                x[span].write([v * 2 for v in rr[span].read()])
                qkvz.write([v + 5 for v in x[span].read()])

            sim.active.commands.append(compute)
            return qkvz

        with patch.object(pipe, 'mlp', sim.mlp):
            z, r, qkvz = edges.schedule(sim, pipe, sim, 1, side, None, mode,
                                       residual, None, project, next_input, early=early)
        if early:
            self.assertEqual(launches, [1, 2, 2, 2])
            self.assertEqual(side.cursor, len(side.commands))
        self.assertIs(sim.active, sim.main)
        sim.main.drain()
        self.assertEqual(r.read(), [4 * v + 1 for v in range(rows)])
        self.assertEqual(z.read(), [12 * v for v in r.read()])
        self.assertEqual(rr.read(), [13 * v for v in r.read()])
        self.assertEqual(x.read(), [2 * v for v in rr.read()])
        self.assertEqual(qkvz.read(), [v + 5 for v in x.read()])
        whole = [slice(0, rows)]
        halves = [slice(0, rows // 2), slice(rows // 2, rows)]
        self.assertEqual(projected, halves if mode in 'BD' else whole)
        self.assertEqual(inputs, halves if mode in 'CD' else whole)
        self.assertEqual([v for v, _ in sim.log], [0, rows // 2, 3, 6 * rows + 3])
        self.assertEqual(sim.log[0][1], mode in 'BD')
        self.assertEqual(sim.log[-1][1], mode != 'A')

    def test_early_schedule_exception_fences_side(self):
        sim, side, done = EdgeSim(), Stream(), []
        side.synchronize = side.drain
        sim.shm_v11_kick = lambda *args: side.commands.append(lambda: done.append(1))

        def project(span):
            if span.start:
                raise RuntimeError('second projection failed')
            return Tensor([1] * span.stop)

        with self.assertRaisesRegex(RuntimeError, 'second projection'):
            edges.schedule(sim, pipe, sim, 1, side, None, 'D', Tensor([1] * 4096),
                           None, project, None, early=True)
        self.assertEqual(done, [1])
        self.assertIs(sim.active, sim.main)
        sim.capturing = True
        with self.assertRaisesRegex(RuntimeError, 'eager'):
            edges.schedule(sim, pipe, sim, 1, side, None, 'B', Tensor([1] * 4096),
                           None, project, None, early=True)
        self.assertEqual(done, [1])

    def test_norm_into(self):
        calls = []
        dense = NS(_DENSE_ATTN_LIB=NS(launch_dense_add_rmsnorm_quant_fp16=lambda *a: calls.append(a)))
        torch = NS(int8='i8', float32='f32', npu=NS(current_stream=lambda: NS(npu_stream=23)),
                   empty=lambda shape, **kw: Tensor([None] * (shape[0] if isinstance(shape, tuple) else shape)))
        out, r, rr, fp16, weight = [Tensor([0] * 3584) for _ in range(5)]
        out.device = 'sim'
        span = slice(1792, 3584)
        q, xs = edges.norm_into(torch, dense, out, r, weight, span, rr, fp16)
        stream, y, res, w, new_r, x, qq, ss, *params = calls[0]
        self.assertEqual((stream, w, qq, ss), (23, weight, q, xs))
        for ptr, dst in zip((y, res, new_r, x), (out, r, rr, fp16)):
            self.assertIs(ptr.data, dst.data)
            self.assertEqual((ptr.start, ptr.stop), (1792, 3584))
        self.assertEqual(params, [1792, 5120, 1.e-6, 1, 1, 1, 1, 0, 1])


class WiringTests(unittest.TestCase):
    def test_disabled_preserves_base_hook(self):
        with (patch.dict(os.environ, {}, clear=True), patch.object(pipe, 'install') as install,
              patch.object(pipe, '_attach') as attach):
            edges.install()
            install.assert_called_once_with()
            self.assertIs(pipe._attach, attach)
            os.environ['QWEN38_V8_EDGES'] = 'D'
            with self.assertRaises(ValueError):
                edges.install()

    def test_q8_fallback_all_aux_and_ba(self):
        for mode, split in (('B', False), ('D', False), ('D', True)):
            with self.subTest(mode=mode, split=split), patch.dict(os.environ, QWEN38_V10_ATTN_OUT=str(int(split))):
                self.check_wiring(mode, split)

    def check_wiring(self, mode, split):
        # Scalar stand-ins model data dependencies through all 64 layers,
        # including full->GDN transitions and taps after *every* layer.
        class T(int):
            shape = (8, 5120)

            def new_empty(self, shape):
                return T(0)

            def __getitem__(self, span):
                return self

        ba, qkv_calls, attn_calls = [], [], []

        def norm(h, r, w, eps, *args):
            y = T(h + (r or 0))
            return y, T(y + w), T(y - w), 1

        def pre(h, r, w, eps, **kw):
            r, x, q, _ = norm(h, r, w, eps)
            return x, q, r

        def mm(q, w, ws, xs):
            if isinstance(w, int):
                return T(q + w)
            qkv_calls.append(w.index)
            return T(q + w.index * 3)

        def project(core, z, gn, ow, scale, geps, act, nz):
            return T(core + z + gn)

        def mlp(y, r, post, *args):
            return T(y + 13), T(r + post)

        class GDN:
            gqa_interleaved_layout = False
            _fused_gdn_gated_rms_norm = None

            def __init__(self, i):
                self.prefix = str(i)
                self.norm = NS(weight=i + 11, eps=1.e-6, activation='silu')
                self.out_proj = NS(reduce_results=False, weight=None, weight_scale=None)
                w = NS(shape=(5120, 4096), dtype='i8', index=i)
                ws = NS(shape=(4096,), dtype='f32')
                self.in_proj_qkvz = NS(weight=w, weight_scale=ws, forward=lambda q: (mm(q, w, ws, 1), None))

            def __call__(self, hidden_states, qkvz_input):
                ba.append(hidden_states)
                qkvz, _ = self.in_proj_qkvz.forward(qkvz_input)
                return self._output_projection(qkvz, hidden_states)

            def _output_projection(self, core, z):
                return project(core, z, self.norm.weight, None, None, 1.e-6, 1, 2)

        class Attention(int):
            def qkv_proj(self, q):
                return q, None

            def _project_qkv_gate(self, qkv, positions):
                return qkv, None, None, T(0)

            def attn(self, query, key, value):
                attn_calls.append(int(self))
                return query

            @property
            def o_proj(self):
                return NS(weight=int(self), weight_scale=1)

        class Layer:
            def __init__(self, i):
                self.layer_type = 'full_attention' if i % 4 == 3 else 'linear_attention'
                if i % 4 != 3:
                    self.linear_attn = GDN(i)
                else:
                    self.self_attn = Attention(i)
                self.input_layernorm = NS(weight=i + 1, variance_epsilon=1.e-6)
                self.post_attention_layernorm = NS(weight=i + 7, variance_epsilon=1.e-6)
                self.mlp = NS(gate_up_proj=NS(weight=None, weight_scale=None),
                              down_proj=NS(weight=None, weight_scale=None))

            def forward(self, h, r, pos):
                x, q, r = pre(h, r, self.input_layernorm.weight, 1.e-6)
                y = T(q + self.self_attn) if self.layer_type == 'full_attention' else self.linear_attn(x, q)
                return mlp(y, r, self.post_attention_layernorm.weight)

        layers = [Layer(i) for i in range(64)]
        backbone = NS(layers=layers, start_layer=0, end_layer=64, use_sequence_parallel=False,
                      _maybe_add_hidden_state=lambda taps, i, h, r: taps.append((i, h, r)))

        def run():
            ba.clear()
            qkv_calls.clear()
            h, r, taps = T(3), None, []
            for i, layer in enumerate(layers):
                h, r = layer.forward(h, r, 'pos')
                backbone._maybe_add_hidden_state(taps, i + 1, h, r)
            self.assertIsInstance(h, T)
            return h, r, taps, list(ba), list(qkv_calls)

        expected = run()
        ops = NS(qwen38_v5_mm=mm, qwen38_add_rmsnorm_fp16_quant_fp16=norm,
                 qwen38_gdn_rmsnorm_gated_quant_matmul_310p=project, qwen38_v8_pipeline=mlp)
        torch = NS(ops=NS(vllm=ops), int8='i8', float32='f32', npu=NS(Stream=Stream))
        register = lambda op_name, op_func, **kw: setattr(ops, op_name, op_func)
        stubs = {'torch': torch, 'torch_npu': NS(),
                 'vllm.distributed': NS(get_tp_group=lambda: NS(device_communicator=NS(shm_comm=1))),
                 'vllm.forward_context': NS(get_forward_context=None),
                 'vllm.utils.torch_utils': NS(direct_register_custom_op=register)}
        dense = NS(dense_add_rmsnorm_quant=pre,
                   full_attn_out_gate_quant=lambda src, gate: NS(data=T(src + gate), scale=1))
        registry = NS(_import_peer_module=lambda m: dense if m.startswith('dense') else NS(_SHM_LIB=1))
        with (patch.dict(sys.modules, stubs), patch.object(edges, 'torch', None, create=True),
              patch.object(pipe, '_full_local', lambda attn, q, *a: T(q + attn))):
            routes = edges._routes(backbone, mode, torch)
            self.assertEqual([routes.count(c) for c in 'BCD'], [16, 15, 32] if mode == 'D' else [48, 0, 0])
            edges._attach(NS(model=backbone), registry, mode)
            self.assertEqual(run(), expected)
            self.assertEqual(len(ba), 48)
            self.assertEqual(len(qkv_calls), 48)
            self.assertEqual(attn_calls, list(range(3, 63, 4)) if split else [])


if __name__ == '__main__':
    unittest.main()
