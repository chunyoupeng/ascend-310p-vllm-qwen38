# SPDX-License-Identifier: Apache-2.0
"""CPU metadata-only checks for V5-MM registration and capture dispatch."""
import ctypes
import itertools
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import dense_attn_ascendc_27b as dense
from qwen38_v2.patches import v5_mm as mm


class Tensor:
    addrs = itertools.count(0x100000, 512)

    def __init__(self, shape, dtype, device=None, fmt=2, size=None, strides=None):
        self.shape, self.ndim = shape, len(shape)
        self.device = device or NS(type='npu')
        self.fmt, self.dtype = fmt, dtype
        self.ptr, self.offset, self.size = next(self.addrs), 0, size
        self.strides = strides
        self.data = self

    def dim(self):
        return self.ndim

    def storage_offset(self):
        return self.offset

    def stride(self):
        return self.strides

    def data_ptr(self):
        return self.ptr

    def untyped_storage(self):
        return NS(nbytes=lambda: self.size)

    def __bool__(self):
        raise AssertionError('must not access device values')

    __int__ = item = tolist = cpu = __bool__


def data(k, n):
    return (Tensor((8, k), 'i8', fmt=29, size=16*k, strides=(k, 1)),
            Tensor((k, n), 'i8', fmt=29, size=n*k, strides=(1, k)),
            Tensor((n,), 'fp32', size=n*4, strides=(1,)),
            Tensor((8,), 'fp32', size=256, strides=(8,)))


class TestMM(unittest.TestCase):
    def setUp(self):
        class Graph:
            cudagraph_mode = NS(name='FULL_DECODE_ONLY')
            vllm_config = NS(speculative_config=object())
            tp_size, dp_size, decode_query_len, varlen_decode = 4, 1, 8, False

            def capture(self, forward):
                return forward()

        self.graph = Graph()
        self.desc = NS(cg_mode=NS(name='FULL'), num_tokens=8, num_reqs=1,
                       uniform_token_count=8, num_ubatches=1, num_active_loras=0)
        self.graph._capture_descs = {'FULL': [self.desc]}
        self.launch = Mock(return_value=0)
        self.capturing = True
        self.torch = NS(ops=NS(vllm=NS()), int8='i8', float16='fp16', float32='fp32', empty=Tensor,
                        npu=NS(current_stream=lambda: NS(npu_stream=555),
                               is_current_stream_capturing=lambda: self.capturing))
        self.npu = NS(get_npu_format=lambda x: x.fmt, npu_quant_matmul=Mock(return_value='stock'))

        def register(op_name, op_func, mutates_args, fake_impl):
            self.assertEqual(mutates_args, [])
            setattr(self.torch.ops.vllm, op_name, op_func)
            self.fake = fake_impl

        def install(name, fn):
            self.assertEqual(name, 'vllm_ascend._310p.worker.v2.aclgraph')
            fn(NS(ModelAclGraphManager310=Graph))

        self.enterContext(patch.dict(sys.modules, {
            'torch': self.torch, 'torch_npu': self.npu,
            'vllm.utils.torch_utils': NS(direct_register_custom_op=register)}))
        self.enterContext(patch.object(mm, '_load', return_value=self.launch))
        self.enterContext(patch.object(mm, 'torch', self.torch, create=True))
        self.enterContext(patch.multiple(dense, _on_module_imported=install, _TORCH=self.torch,
                                         _TORCH_NPU=self.npu, _QUANT_ACT_CLS=NS,
                                         _QWEN38_INT8_PERTOKEN_KEY='key', _PRIMED=True))
        self.enterContext(patch.object(mm.logger, 'warning'))
        self.q, self.w, self.ws, self.xs = data(5120, 4096)

    def install(self, flag='1'):
        class Scheme:
            def apply(self, layer, x, bias=None, tp_rank=0):
                return 'unquantized'
        with patch.dict(os.environ, QWEN38_V5_MM=flag):
            dense._patch_w8a8_dynamic_linear(NS(AscendW8A8DynamicLinearMethod310=Scheme))
        self.scheme = Scheme()

    def project(self, bias=None):
        act = NS(data=self.q, scale=self.xs, orig_dtype='fp16', orig_shape=self.q.shape, quant_key='key')
        return self.scheme.apply(NS(weight=self.w, weight_scale=self.ws), act, bias=bias)

    def test_off(self):
        for flag in ['', '0', 'true']:
            self.install(flag)
            self.assertEqual(self.graph.capture(self.project), 'stock')
        self.assertFalse(hasattr(self.torch.ops.vllm, 'qwen38_v5_mm'))
        self.launch.assert_not_called()

    def test_capture(self):
        self.install()
        self.assertEqual(self.project(), 'stock')
        self.capturing = False
        self.assertEqual(self.graph.capture(self.project), 'stock')
        self.capturing = True
        for k, n in mm._SHAPES:
            self.q, self.w, self.ws, self.xs = data(k, n)
            dummy = self.fake(self.q, self.w, self.ws, self.xs)
            self.assertEqual(dummy.shape, (8, n))
            out = self.graph.capture(self.project)
            self.assertEqual((out.shape, out.dtype), ((8, n), 'fp16'))
            self.launch.assert_called_with(555, self.q.ptr, self.w.ptr, self.ws.ptr,
                                           self.xs.ptr, out.ptr, k, n, 0)
            self.assertEqual(mm.logger.warning.call_args.args[-1], {mm._SHAPES[k, n]: 1})
        self.assertEqual(self.project(), 'stock')
        self.assertIsNone(mm._active.get())
        self.launch.return_value = -1
        with self.assertRaises(RuntimeError):
            self.graph.capture(self.project)
        self.assertIsNone(mm._active.get())

    def test_only_down_uses_streamed_mm(self):
        down = Mock(return_value=0)
        with patch.dict(os.environ, QWEN38_V6_DOWN_LIB='/tmp/libv6_mm.so'), \
                patch.object(mm, '_load', side_effect=[self.launch, down]):
            self.install()
        for k, n in mm._SHAPES:
            self.q, self.w, self.ws, self.xs = data(k, n)
            self.assertEqual(self.project(), 'stock')
            self.graph.capture(self.project)
            if (k, n) == (4352, 5120):
                self.assertEqual(mm.logger.warning.call_args.args[-1], {'v6_down': 1})
        self.assertEqual(self.launch.call_count, 3)
        down.assert_called_once()
        self.assertEqual(down.call_args.args[-3:], (4352, 5120, 0))

    def test_fallback(self):
        self.install()
        for obj, key, value in [
            (self.graph, 'tp_size', 1), (self.graph, 'dp_size', 2),
            (self.graph, 'varlen_decode', True), (self.graph, 'decode_query_len', 4),
            (self.graph.cudagraph_mode, 'name', 'FULL'), (self.desc, 'num_reqs', 2),
            (self.desc, 'num_ubatches', 2), (self.desc, 'num_active_loras', 1),
            (self.desc, 'uniform_token_count', 4), (self.desc, 'num_tokens', 16),
            (self.q, 'shape', (16, 5120)), (self.q, 'size', 8*5120), (self.q, 'fmt', 2),
            (self.w, 'strides', (4096, 1)), (self.w, 'fmt', 2), (self.w, 'offset', 128),
            (self.ws, 'dtype', 'fp16'), (self.ws, 'fmt', 29), (self.ws, 'shape', (4096, 1)),
            (self.xs, 'size', 57*4), (self.xs, 'strides', (1,)), (self.xs, 'ptr', 4),
            (self.xs, 'device', NS(type='cpu')),
        ]:
            with self.subTest(key=key, value=value), patch.object(obj, key, value):
                self.assertEqual(self.graph.capture(self.project), 'stock')
        self.assertEqual(self.graph.capture(lambda: self.project(bias=self.ws)), 'stock')
        self.assertEqual(self.scheme.apply(None, object()), 'unquantized')
        self.q, self.w, self.ws, self.xs = data(5120, 3584)
        self.assertEqual(self.graph.capture(self.project), 'stock')
        self.launch.assert_not_called()


class Binding(unittest.TestCase):
    def test_abi(self):
        with patch.dict(os.environ, QWEN38_V5_MM_LIB='relative.so'):
            with self.assertRaises(ValueError):
                mm._load()
        with patch.dict(os.environ, QWEN38_V5_MM_LIB='/tmp/test.so'), patch.object(ctypes, 'CDLL') as lib:
            func = mm._load()
            self.assertIs(func, lib.return_value.launch_dense_v5_mm)
            self.assertEqual(func.argtypes, [ctypes.c_void_p]*6 + [ctypes.c_uint32]*3)
            self.assertEqual(func.restype, ctypes.c_int)
        with patch.dict(os.environ, QWEN38_V6_DOWN_LIB='/tmp/libv6_mm.so'), patch.object(ctypes, 'CDLL') as lib:
            self.assertIs(mm._load(down=True), lib.return_value.launch_dense_v6_mm)
