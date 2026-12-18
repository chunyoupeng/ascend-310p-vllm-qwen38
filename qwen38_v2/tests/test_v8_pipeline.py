# SPDX-License-Identifier: Apache-2.0
"""Offline dispatch and stream-order tests; no torch or NPU needed."""
import contextlib
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from qwen38_v2.patches import v8_pipeline as pipe
from qwen38_v2.tests import bench_v8_pipeline as bench


class Tensor:
    """One sentinel per 5120-column row. Slices share storage."""
    dtype = 'fp16'

    def __init__(self, data, start=0, stop=None):
        self.data = data
        self.start = start
        self.stop = len(data) if stop is None else stop
        self.shape = (self.stop - self.start, 5120)

    def __getitem__(self, span):
        return Tensor(self.data, self.start + span.start, self.start + span.stop)

    def numel(self):
        return self.shape[0] * 5120

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self

    def read(self):
        return self.data[self.start:self.stop]

    def write(self, data):
        self.data[self.start:self.stop] = data


class Stream:
    def __init__(self):
        self.commands = []
        self.cursor = 0

    def wait_event(self, event):
        self.commands.append(lambda: event.stream.drain(event.index))

    def drain(self, until=None):
        while self.cursor < (len(self.commands) if until is None else until):
            f = self.commands[self.cursor]
            self.cursor += 1
            f()


class Event:
    def record(self, stream):
        self.stream = stream
        self.index = len(stream.commands)


class Sim:
    """An AR synchronizes only the current stream, never the whole device."""
    Event = Event
    float16 = 'fp16'

    def __init__(self):
        self.npu = self
        self.main = self.active = Stream()
        self.log = []
        self.capturing = False

    def current_stream(self):
        return self.active

    def is_current_stream_capturing(self):
        return self.capturing

    @contextlib.contextmanager
    def stream(self, side):
        self.active = side
        try:
            yield
        finally:
            self.active = self.main

    def empty_like(self, x):
        return Tensor([None] * x.shape[0])

    def cat(self, tensors, dim):
        return Tensor([x for t in tensors for x in t.read()])

    def mlp(self, torch, mm, x, residual, weights):
        down, r = self.empty_like(x), self.empty_like(x)

        def compute():
            r.write([a + b for a, b in zip(x.read(), residual.read())])
            down.write([v * 3 for v in r.read()])

        self.active.commands.append(compute)
        return down, r

    def shm_all_reduce(self, comm, out, x, n, dtype, op, ptr, cap):
        self.active.drain()
        assert n == x.numel() and (dtype, op, ptr, cap) == (0, 0, None, 0)
        self.log.append((x.read()[0], self.main.cursor < len(self.main.commands)))
        out.write([4 * v for v in x.read()])
        return 0


class PipelineTests(unittest.TestCase):
    def test_eligibility(self):
        def allowed(rows, parts, **overrides):
            meta = dict(num_prefills=1, num_decodes=0, spec_sequence_masks=None, num_actual_tokens=rows)
            return pipe.eligible(rows, parts, NS(**(meta | overrides)))

        self.assertTrue(allowed(2048, 4))
        self.assertTrue(allowed(3616, 2))
        self.assertTrue(allowed(2387, 2))
        self.assertTrue(allowed(512, 2))
        self.assertFalse(allowed(3616, 4))
        self.assertTrue(allowed(4096, 4))
        for rows in (0, 8, 128, 511, 4097, 8192):
            self.assertFalse(allowed(rows, 2))
        for overrides in (dict(num_prefills=2), dict(num_decodes=1),
                          dict(spec_sequence_masks=[]), dict(num_actual_tokens=4095)):
            self.assertFalse(allowed(4096, 4, **overrides))
        self.assertFalse(pipe.eligible(4096, 2, None))

    def test_order_and_dependency(self):
        for parts in (1, 2, 4):
            for serial in (True, False):
                sim = Sim()
                rows = 4096
                y = Tensor([None] * rows)
                residual = Tensor([1] * rows)
                sim.main.commands.append(lambda: y.write(range(rows)))
                with patch.object(pipe, 'mlp', sim.mlp):
                    z, r = pipe.run(sim, sim, 1, sim.main if serial else Stream(),
                                    None, y, residual, None, parts)
                self.assertEqual(r.read(), [4 * v + 1 for v in range(rows)])
                self.assertEqual(z.read(), [12 * v for v in r.read()])
                self.assertEqual(len(sim.log), 2 * parts)
                expected = {1: [0, 3], 2: [0, 2048, 3, 24579],
                            4: [0, 1024, 3, 2048, 12291, 3072, 24579, 36867]}
                self.assertEqual([x for x, _ in sim.log], expected[parts])
                self.assertEqual(any(inflight for _, inflight in sim.log), not serial and parts > 1)
                self.assertIs(sim.active, sim.main)

    def test_feed_plans(self):
        self.assertEqual(bench.feed_plans(4096, []), {})
        self.assertEqual(bench.feed_plans(4096, [2, 3, 4]), {
            'Y2': (2048, 2048), 'Y3-1024': (1024, 2048, 1024),
            'Y3-1216': (1216, 1664, 1216), 'Y3-1280': (1280, 1536, 1280),
            'Y4': (1024,) * 4})
        self.assertEqual(bench.feed_plans(3584, [3]), {'Y3-1024': (1024, 1536, 1024)})
        self.assertEqual(bench.feed_plans(3584, [3], [1088]), {'Y3-1088': (1088, 1408, 1088)})
        for args in ((4096, [2], [1024]), (4096, [3], [1025]), (3584, [3], [1344]),
                     (2048, [3]), (3616, [4])):
            with self.assertRaises(ValueError):
                bench.feed_plans(*args)

    def test_feed_y_queues_all_inputs_before_outputs(self):
        class FeedSim(Sim):
            def cat(self, tensors, dim):
                out = Tensor([None] * sum(t.shape[0] for t in tensors))
                self.active.commands.append(lambda: out.write([x for t in tensors for x in t.read()]))
                return out

        for rows in (4096, 3584):
            for sizes in bench.feed_plans(rows, [2, 3, 4]).values():
                sim = FeedSim()
                y, residual = Tensor([None] * rows), Tensor([1] * rows)
                sim.main.commands.append(lambda: y.write(range(rows)))
                with patch.object(pipe, 'mlp', sim.mlp):
                    z, r = bench.feed_y(sim, sim, 1, Stream(), None, y, residual, None, sizes, pipe)
                # cat is queued on main but is deliberately not waited on by AR.
                self.assertIs(sim.active, sim.main)
                self.assertEqual(len(sim.main.commands) - sim.main.cursor, 1)
                sim.main.drain()
                starts = [sum(sizes[:i]) for i in range(len(sizes))]
                self.assertEqual([x for x, _ in sim.log], starts + [12 * x + 3 for x in starts])
                self.assertEqual(r.read(), [4 * v + 1 for v in range(rows)])
                self.assertEqual(z.read(), [12 * v for v in r.read()])

    def test_fail_before_collective(self):
        sim = Sim()
        for rows, parts, capturing in ((4096, 2, True), (4096, 3, False), (8, 4, False)):
            sim.capturing = capturing
            x = Tensor([1] * rows)
            with self.assertRaises(ValueError):
                pipe.run(sim, sim, 1, Stream(), None, x, x, None, parts)
        self.assertEqual(sim.log, [])

    def test_attach_atomic_and_q8_serial_path(self):
        # Verify the paired switch and serial fallback inside the opaque op,
        # including the absence of context and event queries in decode.
        dense = NS(_DENSE_ATTN_ACTIVE=True, _FUSE_NORM_QUANT=True,
                   _FUSE_SWIGLU_QUANT=True, _QUANT_NZ_MODE=2)
        runtime = NS(_SHM_LIB=object())
        registry = NS(_import_peer_module=lambda name: dense if name.startswith('dense') else runtime)
        comm = NS(shm_comm=1, world_size=4, _shm_hccl_v034_patched=True,
                  all_reduce=lambda x: x + 10)
        registered = {}
        fake = NS(ops=NS(vllm=NS(qwen38_v5_mm=object())), npu=NS(Stream=Stream))
        stubs = {'torch': fake, 'torch_npu': NS(),
                 'vllm.distributed': NS(get_tp_group=lambda: NS(device_communicator=comm)),
                 'vllm.forward_context': NS(get_forward_context=None),
                 'vllm.utils.torch_utils': NS(direct_register_custom_op=registered.update),
                 'vllm_ascend.utils': NS(enable_sp=lambda: False)}
        layers = [NS(layer_type='linear_attention', mlp=NS(),
                     linear_attn=NS(out_proj=NS(reduce_results=True))) for _ in range(48)]
        model = NS(modules=lambda: layers)
        with (patch.dict(sys.modules, stubs), patch.dict(os.environ, SHM_HCCL_FP16_REDUCE='0'),
              patch.object(pipe, 'torch', None, create=True), patch.object(pipe, '_validate') as check):
            check.side_effect = [None] * 47 + [RuntimeError('bad last layer')]
            with self.assertRaisesRegex(RuntimeError, 'bad last layer'):
                pipe._attach(model, 2, registry)
            self.assertTrue(all(x.linear_attn.out_proj.reduce_results for x in layers))
            self.assertFalse(registered)
            check.side_effect = None
            pipe._attach(model, 2, registry)
            self.assertTrue(all(not x.linear_attn.out_proj.reduce_results for x in layers))
            self.assertTrue(all(callable(x.forward) for x in layers))

            class Decode(int):
                shape = (8, 5120)

            with patch.object(pipe, 'mlp', lambda t, mm, x, r, weights: (x * 2, r + 1)):
                self.assertEqual(registered['op_func'](Decode(3), 4, 0, 0., 0, 0, 0, 0, ''), (36, 5))

    def test_full_validation_and_projection(self):
        # A non-callable o_proj catches accidental RowParallelLinear dispatch
        # (which would perform the collective twice).
        def linear(k, n):
            return NS(weight=NS(shape=(k, n), dtype='i8'), weight_scale=NS(shape=(n,), dtype='f32'),
                      reduce_results=True, tp_size=4, bias=None)

        out = linear(1536, 5120)
        attn = NS(_qwen38_ascendc_patched=True, num_heads=6, num_kv_heads=1, head_dim=256,
                  attn_output_gate=True, o_proj=out, qkv_proj=lambda x: (x + 'qkv', None),
                  _project_qkv_gate=lambda qkv, pos: (qkv, pos, 'v', 'gate'),
                  attn=lambda q, k, v: q + k + v)
        norm = NS(weight=NS(shape=(5120,), dtype='f16'))
        layer = NS(layer_type='full_attention', _qwen38_ascendc_patched=True, self_attn=attn,
                   input_layernorm=norm, post_attention_layernorm=norm,
                   mlp=NS(gate_up_proj=linear(5120, 8704), down_proj=linear(4352, 5120), expert_gate=None))
        dense = NS(_FUSE_ATTN_OUT_GATE_QUANT=True, _is_w8a8_dynamic_310_linear=lambda m: True,
                   full_attn_out_gate_quant=lambda x, g: NS(data=x + g, scale='xs'))
        torch = NS(int8='i8', float16='f16', float32='f32')
        pipe._validate(layer, dense, torch)
        result = pipe._full_local(attn, 'input', 'pos', dense, lambda *args: args)
        self.assertEqual(result, ('inputqkvposvgate', out.weight, out.weight_scale, 'xs'))
        self.assertTrue(out.reduce_results)
        for obj, arg in ((out, dict(bias=1)), (attn, dict(attn_output_gate=False)),
                         (attn, dict(num_heads=12)), (out, dict(reduce_results=False)),
                         (dense, dict(_FUSE_ATTN_OUT_GATE_QUANT=False))):
            with patch.dict(vars(obj), arg), self.assertRaises(RuntimeError):
                pipe._validate(layer, dense, torch)

    def test_full_dispatch_uses_same_batch_metadata(self):
        dense = NS(_DENSE_ATTN_ACTIVE=True, _FUSE_NORM_QUANT=True,
                   _FUSE_SWIGLU_QUANT=True, _QUANT_NZ_MODE=2)
        runtime = NS(_SHM_LIB=object())
        registry = NS(_import_peer_module=lambda name: dense if name.startswith('dense') else runtime)
        comm = NS(shm_comm=1, world_size=4, _shm_hccl_v034_patched=True)
        registered = {}
        fake = NS(ops=NS(vllm=NS(qwen38_v5_mm=object())),
                  npu=NS(Stream=Stream, is_current_stream_capturing=lambda: False))
        ctx = NS(attn_metadata={'gdn.0': NS(num_prefills=1, num_decodes=0,
                                             num_actual_tokens=3616, spec_sequence_masks=None)})
        stubs = {'torch': fake, 'torch_npu': NS(get_npu_format=lambda x: 2),
                 'vllm.distributed': NS(get_tp_group=lambda: NS(device_communicator=comm)),
                 'vllm.forward_context': NS(get_forward_context=lambda: ctx),
                 'vllm.utils.torch_utils': NS(direct_register_custom_op=registered.update),
                 'vllm_ascend.utils': NS(enable_sp=lambda: False)}
        gdn = [NS(layer_type='linear_attention', mlp=NS(),
                  linear_attn=NS(prefix=f'gdn.{i}', out_proj=NS(reduce_results=True))) for i in range(48)]
        full = [NS(layer_type='full_attention', mlp=NS(),
                   self_attn=NS(o_proj=NS(reduce_results=True))) for _ in range(16)]
        with (patch.dict(sys.modules, stubs), patch.dict(os.environ, SHM_HCCL_FP16_REDUCE='0'),
              patch.object(pipe, 'torch', None, create=True), patch.object(pipe, '_validate'),
              patch.object(pipe, 'run', return_value=(1, 2)) as run):
            with self.assertRaisesRegex(RuntimeError, '16 full layers'):
                pipe._attach(NS(modules=lambda: gdn + full[:-1]), 2, registry, full=True)
            self.assertTrue(all(x.linear_attn.out_proj.reduce_results for x in gdn))
            pipe._attach(NS(modules=lambda: gdn + full), 2, registry, full=True)
            self.assertTrue(all(callable(x.forward) for x in gdn + full))
            self.assertTrue(all(x.self_attn.o_proj.reduce_results for x in full))
            y = Tensor([1] * 3616)
            for prefix in ('gdn.0', ''):
                self.assertEqual(registered['op_func'](y, y, 0, 0., 0, 0, 0, 0, prefix), (1, 2))
            self.assertEqual(run.call_count, 2)

    def test_no_default_hook(self):
        with patch.dict(os.environ, {}, clear=True):
            pipe.install()
            os.environ.update(QWEN38_V8_PIPELINE='1', QWEN38_310P_PATCHES='1')
            with self.assertRaises(ValueError):
                pipe.install()


if __name__ == '__main__':
    unittest.main()
