# SPDX-License-Identifier: Apache-2.0
"""No-hardware stream-order, fallback and DFlash2 carrier tests."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2 import patches
from qwen38_v2.patches import v9_lookahead as ahead
from qwen38_v2.tests.test_v8_pipeline import Sim, Stream, Tensor


class Rows(Tensor):
    def __getitem__(self, span):
        # Scalar stand-in for each row, irrespective of the column slice.
        return self if isinstance(span, tuple) else super().__getitem__(span)

    def reshape(self, *args):
        return self

    def view(self, *shape):
        if shape != (self.shape[0], 12, 128):
            raise AssertionError(shape)
        return self

    def new_empty(self, shape):
        return Rows([None] * shape[0])


class GroupSim(Sim):
    def __init__(self):
        super().__init__()
        self.cats = 0

    def empty_like(self, x):
        return Rows([None] * x.shape[0])

    def cat(self, tensors, dim):
        self.cats += 1
        result = Rows([None] * sum(t.shape[0] for t in tensors))
        self.active.commands.append(lambda: result.write([x for t in tensors for x in t.read()]))
        return result


class LookaheadTests(unittest.TestCase):
    def test_disabled(self):
        with (patch.dict(os.environ, {}, clear=True), patch.object(ahead.v9, 'install') as install,
              patch.object(ahead.v9, '_attach') as attach):
            ahead.install()
            install.assert_called_once_with()
            self.assertIs(ahead.v9._attach, attach)
            os.environ['QWEN38_V10_SPLIT_Z'] = '1'
            with self.assertRaisesRegex(ValueError, 'SPLIT_Z'):
                ahead.install()
            os.environ['QWEN38_V9_LOOKAHEAD'] = '1'
            with self.assertRaisesRegex(ValueError, 'PIPELINE'):
                ahead.install()

    def test_staging_and_partial_fallback(self):
        for rows in (4096, 3584):
            for reject in (None, 0, 1, 2):
                for split_z in (False, True):
                    with self.subTest(rows=rows, reject=reject, split_z=split_z):
                        self.check_staging(rows, reject, split_z)

    def test_views_preserve_full_ba_and_late_start(self):
        for rows in (4096, 3584):
            for reject in (None, 0, 1, 2):
                with self.subTest(rows=rows, reject=reject):
                    self.check_staging(rows, reject, True, whole_ba=True)

    def check_staging(self, rows, reject, split_z, whole_ba=False):
        sim = GroupSim()
        z_calls, projections = [], []

        def project(core, z, *args):
            z_calls.append(z)
            return core

        sim.ops = NS(vllm=NS(qwen38_v5_mm=lambda q, *args: q,
                              qwen38_gdn_rmsnorm_gated_quant_matmul_310p=project))
        meta = NS(num_actual_tokens=rows, num_prefills=1, num_decodes=0, spec_sequence_masks=None)
        dense = NS(get_npu_format=lambda r: 2)
        linear = NS(weight=1, weight_scale=2)
        ba_spans, log, legacy = [], [], []

        def ba(x):
            ba_spans.append((x.start, x.stop))
            return x, None

        def layer(i):
            gdn = NS(prefix=i, norm=NS(activation='silu', weight=1, eps=1.e-6), out_proj=linear,
                     in_proj_ba=ba, split_ba=lambda x: (x, x))
            return NS(linear_attn=gdn, _edge_route='D' if i < 2 else 'B', _edge_next=(1, 2, 3, 1.e-6),
                      post_attention_layernorm=NS(weight=1, variance_epsilon=1.e-6),
                      mlp=NS(gate_up_proj=linear, down_proj=linear))

        def prepare(gdn, meta, mixed, b, a):
            i = gdn.prefix
            if i == reject:
                return None

            def enqueue(j, x, beta):
                log.append((i, j, len(sim.log)))
                core = sim.empty_like(x)
                sim.main.commands.append(lambda: core.write([u + v for u, v in zip(x.read(), beta.read())]))
                return core

            if i == 0:
                lo, hi = slice(0, rows // 2), slice(rows // 2, rows)
                return NS(first=lambda: enqueue(0, mixed[lo], b[lo]),
                          second=lambda: enqueue(1, mixed[hi], b[hi]))
            return NS(first=lambda: enqueue(0, mixed, b), second=lambda x, u, v: enqueue(1, x, u))

        def norm(torch, dense, out, post, weight, span, next_r, x, eps):
            q = Rows([None] * (span.stop - span.start))
            projections.append(q)

            def work():
                next_r[span].write([a + b for a, b in zip(out[span].read(), post[span].read())])
                x[span].write([2 * a for a in next_r[span].read()])
                q.write([3 * a for a in next_r[span].read()])

            sim.main.commands.append(work)
            return q, None

        def old(i, hidden, r):
            if i == reject and i > 0:
                self.assertIsInstance(hidden[3], Rows)
                self.assertEqual(hidden[3].shape[0], rows)
            legacy.append(i)
            return ((i, 'r', 'x', 'q') if i < 2 else i), i + 1

        inputs = [Rows([1] * rows)]
        zeros = Rows([0] * rows)
        args = (inputs[0], Rows(list(range(rows))), zeros, zeros, zeros)
        layers = [layer(i) for i in range(3)]
        methods = [(lambda h, r, pos, i=i: old(i, h, r)) for i in range(3)]
        with (patch.object(ahead.v9, '_inputs', return_value=args),
              patch.object(ahead.v9.edges.pipe, 'mlp', sim.mlp),
              patch.object(ahead.v9.edges, 'norm_into', norm)):
            result, staged = ahead._group(sim, dense, dense, sim, 1, Stream(),
                                           NS(prepare=prepare, prepare_split=prepare),
                                           layers, methods, inputs, dict.fromkeys(range(3), meta), split_z, whole_ba)
        sim.main.drain()
        completed = 3 if reject is None else reject
        self.assertEqual(len(result), 6)
        self.assertEqual(staged, max(0, completed - 1))
        # Always one residual cat per executed layer. The D that failed to
        # pre-stage its successor must still reconstruct one complete QKVZ.
        saved = staged if split_z else 0
        self.assertEqual(sim.cats, completed + min(completed, 2) - saved)
        self.assertEqual(len(z_calls), 2 * completed)
        for j, z in enumerate(z_calls[2:]):
            self.assertEqual(z.read(), projections[j].read())
            self.assertEqual(z.data is projections[j].data, split_z)
        self.assertEqual(legacy, list(range(completed, 3)))
        self.assertEqual(len(sim.log), 4 * completed)
        late = int(whole_ba)
        self.assertEqual(log, [(0, 0, 0), (0, 1, 0), (1, 0, 3 + late), (1, 1, 4),
                               (2, 0, 7 + late), (2, 1, 8)][:2 * completed])
        if reject is None:
            spans = [(0, rows)] if whole_ba else [(0, rows // 2), (rows // 2, rows)]
            self.assertEqual(ba_spans, spans * 2)
        core, r = range(rows), [1] * rows
        for i in range(completed):
            post = [4 * a + b for a, b in zip(core, r)]
            self.assertEqual(result[2 * i].read(), [12 * a for a in post])
            self.assertEqual(result[2 * i + 1].read(), post)
            r = [13 * a for a in post]
            core = [5 * a for a in r]

    def test_packed_qkvz_is_never_sliced(self):
        # object() has no slicing API; packed low and high are opaque tensors.
        low, high = object(), object()
        with patch.object(ahead, '_QKVZ_NZ', True):
            halves = ahead._SplitZ((low, high), 4096)
            self.assertIs(halves[0:2048], low)
            self.assertIs(halves[2048:4096], high)
            full = Rows([1] * 4096)
            gdn = NS(in_proj_ba=Mock(return_value=(full, None)), split_ba=lambda ba: (ba, ba))
            parts = NS(first=Mock(return_value=0), second=Mock(return_value=1))
            prepare = Mock(return_value=parts)
            holder = ahead._WholeBA(gdn, None, prepare)
            holder.stage(slice(0, 2048), full, low)
            gdn.in_proj_ba.assert_not_called()
            holder.stage(slice(2048, 4096), full, high)
            gdn.in_proj_ba.assert_called_once_with(full)
            self.assertIs(prepare.call_args.args[2], low)
            self.assertEqual((holder.first(), holder.second()), (0, 1))
            self.assertIs(parts.second.call_args.args[0], high)
            with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'QKVZ_NZ'):
                ahead.install()

    def test_fused_ba_native_projection_not_repeated(self):
        full = Rows([1] * 4096)
        gdn = NS(in_proj_ba=Mock(side_effect=AssertionError('BA already computed')),
                 split_ba=lambda ba: (ba, ba))
        parts = NS(first=Mock(return_value=0), second=Mock(return_value=1))
        prepare = Mock(return_value=parts)
        pending = ahead._WholeBA(gdn, None, prepare)
        carrier = Mock()
        carrier.__getitem__ = Mock(return_value=NS(contiguous=lambda: full))
        with patch.object(ahead, '_FUSED_BA', True), patch.object(ahead, '_QKVZ_NZ', True):
            pending.stage(slice(0, 2048), carrier, object())
            carrier.__getitem__.assert_not_called()
            pending.stage(slice(2048, 4096), carrier, object())
            carrier.__getitem__.assert_called_once_with((slice(None), slice(None, 24)))
            self.assertEqual((pending.first(), pending.second()), (0, 1))
            self.assertEqual(prepare.call_args.args[3].shape[0], 2048)
            self.assertEqual(parts.second.call_args.args[1].start, 2048)
        gdn.in_proj_ba.assert_not_called()

    def test_split_z_layout(self):
        # Verify the exact column offset and row stride in both physical halves.
        class QKVZ:
            def __init__(self, base):
                self.base = base

            def __getitem__(self, key):
                self.key = key
                return self

            def view(self, rows, heads, dim):
                self.shape = rows, heads, dim
                return lambda i, h, d: self.base + 4096 * i + self.key[1].start + h * dim + d

        for n in (1792, 2048):
            halves = (QKVZ(0), QKVZ(1 << 30))
            split = ahead._SplitZ(halves, 2 * n)
            for j, chunk in enumerate(halves):
                self.assertEqual(chunk.key, (slice(None), slice(2560, None)))
                self.assertEqual(chunk.shape, (n, 12, 128))
                read = split[j * n:(j + 1) * n]
                self.assertEqual(read(0, 0, 0), chunk.base + 2560)
                self.assertEqual(read(n - 1, 11, 127), chunk.base + n * 4096 - 1)
            with self.assertRaises(ValueError):
                split[1:n + 1]

    def test_c_still_returns_contiguous_qkvz(self):
        sim = GroupSim()
        x = Rows(list(range(3584)))
        with patch.object(ahead.v9.edges.pipe, 'mlp', sim.mlp):
            _, _, qkvz = ahead.v9.edges.schedule(
                sim, ahead.v9.edges.pipe, sim, 1, Stream(), None, 'C', x, None,
                lambda span: x[span], lambda out, r, span: x[span], return_qkvz_halves=True)
        sim.main.drain()
        self.assertEqual(sim.cats, 2)
        self.assertIsInstance(qkvz, Rows)
        self.assertEqual(qkvz.read(), x.read())
        self.assertIsNot(qkvz.data, x.data)

    def test_first_failure_is_never_retried(self):
        proj = NS(in_proj_ba=lambda x: (x, None), split_ba=lambda x: (x, x))
        work = NS(first=Mock(side_effect=RuntimeError('cache write')))
        future = ahead._Pending(proj, None, lambda *args: work)
        with self.assertRaisesRegex(RuntimeError, 'cache write'):
            future.stage(slice(0, 1), Rows([1, 2]), Rows([1]))
        work.first.assert_called_once_with()

    def test_q8_carriers_keep_all_64_taps_and_full_layers(self):
        layers, calls = [], []
        for i in range(64):
            def previous(h, r, positions, i=i):
                calls.append((i, h, r))
                result = Rows([i] * 8)
                if i % 4 in (0, 1) or (i % 4 == 3 and i < 63):
                    result = (result, i, i + 1, i + 2)
                return result, i * 2

            layers.append(NS(_edge_receiver=i > 0, _edge_route='DDBC'[i % 4],
                             layer_type='full_attention' if i % 4 == 3 else 'linear_attention',
                             linear_attn=NS(prefix=str(i)), forward=previous))
        full = [ly.forward for ly in layers[3::4]]
        ops = NS()
        torch = NS(ops=NS(vllm=ops), npu=NS(Stream=Stream))
        registry = NS(_import_peer_module=lambda name: NS(_SHM_LIB=1))
        stubs = {'torch': torch, 'torch_npu': NS(),
                 'vllm.distributed': NS(get_tp_group=lambda: NS(device_communicator=NS(shm_comm=1))),
                 'vllm.forward_context': NS(get_forward_context=None),
                 'vllm.utils.torch_utils': NS(direct_register_custom_op=lambda op_name, op_func, **kw:
                                             setattr(ops, op_name, op_func))}
        with (patch.dict(sys.modules, stubs), patch.object(ahead, 'torch', None, create=True),
              patch.object(patches, 'v9_halfstate', NS(prepare_split=Mock()), create=True)):
            ahead._attach(NS(model=NS(layers=layers)), registry)
            self.assertEqual(full, [ly.forward for ly in layers[3::4]])
            h, r = Rows([0] * 8), None
            for i, layer in enumerate(layers):
                h, r = layer.forward(h, r, None)
                tap = h[0] if isinstance(h, tuple) else h
                self.assertEqual(tap.read(), [i] * 8)
                self.assertEqual(r, i * 2)
            self.assertEqual([item[0] for item in calls], list(range(64)))
            for i, data, residual in calls[1:]:
                if i % 4 != 3:
                    self.assertEqual(data[1:], (i - 1, i, i + 1))
                self.assertEqual(residual, 2 * (i - 1))


if __name__ == '__main__':
    unittest.main()
