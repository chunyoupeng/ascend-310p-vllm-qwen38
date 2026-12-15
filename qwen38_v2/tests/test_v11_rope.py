# SPDX-License-Identifier: Apache-2.0
"""CPU binding gates. Arithmetic and timing: bench_v11_rope.py."""
import ctypes
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from qwen38_v2.patches import dense_attn_ascendc_27b as dense


class TestRope(unittest.TestCase):
    def setUp(self):
        self.baseline = NS(launch_full_attn_qkv_rmsnorm_mrope_fp16=NS(argtypes=['v5']))
        enable = patch.object(dense, '_FUSE_QKV_MROPE', True)
        enable.start()
        self.addCleanup(enable.stop)

    def test_off_and_path(self):
        with patch.object(ctypes, 'CDLL') as load:
            with patch.dict(os.environ, QWEN38_V11_ROPE_LIB=''):
                self.assertIsNone(dense._load_v11_rope_lib(self.baseline))
            with patch.dict(os.environ, QWEN38_V11_ROPE_LIB='relative.so'):
                with self.assertRaises(ValueError):
                    dense._load_v11_rope_lib(self.baseline)
            with patch.dict(os.environ, QWEN38_V11_ROPE_LIB='/abs/rope.so'):
                self.assertIsNone(dense._load_v11_rope_lib(None))
                with patch.object(dense, '_FUSE_QKV_MROPE', False):
                    self.assertIsNone(dense._load_v11_rope_lib(self.baseline))
            load.assert_not_called()

    def test_gate_off_and_abi(self):
        baseline = NS(launch_full_attn_out_gate_quant_fp16=NS(argtypes=['gate']))
        with patch.dict(os.environ, QWEN38_V11_ATTN_GATE_LIB=''):
            self.assertIsNone(dense._load_v11_gate(baseline))
        with patch.dict(os.environ, QWEN38_V11_ATTN_GATE_LIB='gate.so'):
            with self.assertRaises(ValueError):
                dense._load_v11_gate(baseline)
        with patch.dict(os.environ, QWEN38_V11_ATTN_GATE_LIB='/abs/gate.so'):
            with patch.object(dense, '_FUSE_ATTN_OUT_GATE_QUANT', False):
                self.assertIsNone(dense._load_v11_gate(baseline))
            op = NS()
            with patch.object(ctypes, 'CDLL', return_value=NS(launch_full_attn_v11_gate=op)), self.assertLogs(dense.logger):
                self.assertIs(dense._load_v11_gate(baseline), op)
            self.assertEqual(op.argtypes, ['gate'])
            self.assertEqual(op.restype, ctypes.c_int)

    def test_version_and_abi(self):
        with patch.dict(os.environ, QWEN38_V11_ROPE_LIB='/abs/rope.so'):
            with patch.object(ctypes, 'CDLL', return_value=self.baseline):
                with self.assertRaisesRegex(RuntimeError, 'wrapper'):
                    dense._load_v11_rope_lib(self.baseline)
            op = NS()
            lib = NS(launch_full_attn_qkv_rmsnorm_mrope_fp16=op, launch_full_attn_qkv_rmsnorm_mrope_v5=NS())
            with patch.object(ctypes, 'CDLL', return_value=lib), self.assertLogs(dense.logger):
                self.assertIs(dense._load_v11_rope_lib(self.baseline), lib)
            self.assertEqual(op.argtypes, ['v5'])
            self.assertEqual(op.restype, ctypes.c_int)


if __name__ == '__main__':
    unittest.main()
