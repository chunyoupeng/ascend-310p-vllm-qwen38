# SPDX-License-Identifier: Apache-2.0
"""Comprehensive offline CPU tests for Track B (v12 incremental prefill + mid-chunk checkpoint)."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from qwen38_v2.patches import (
    v11_dense as dense,
    v11_gdn_nz as gdn_nz,
    v12_mid_chunk_ckpt as mid_ckpt,
    v8_pipeline_edges as edges,
    v9_halfstate as hs,
    v9_lookahead as ahead,
    v9_pipeline as v9,
)
from qwen38_v2.tests.test_bench_v8_pipeline_edges import EdgeSim
from qwen38_v2.tests.test_v8_pipeline import Stream, Tensor


class TestBucketingAndSplit(unittest.TestCase):
    def test_split_half_rows_exhaustive(self):
        self.assertEqual(dense.split_half_rows(4096), (2048, 2048))
        self.assertEqual(dense.split_half_rows(3584), (1792, 1792))
        self.assertEqual(dense.split_half_rows(3616), (1792, 1824))
        self.assertEqual(dense.split_half_rows(2387), (1152, 1235))
        for rows in range(256, 4097):
            lo, hi = dense.split_half_rows(rows)
            self.assertEqual(lo + hi, rows)
            self.assertEqual(lo % 128, 0)
            self.assertEqual(lo % 64, 0)
            self.assertTrue(128 <= lo <= 2048, (rows, lo, hi))
            self.assertTrue(128 <= hi <= 2048, (rows, lo, hi))
            if rows >= 1024:
                self.assertGreaterEqual(lo, 512, (rows, lo, hi))
                self.assertGreaterEqual(hi, 512, (rows, lo, hi))
        for bad in (0, 128, 255, 4097):
            with self.assertRaises(ValueError):
                dense.split_half_rows(bad)

    def test_bucket_rows_128_and_256(self):
        self.assertEqual(dense.bucket_rows(2048, 256), 2048)
        self.assertEqual(dense.bucket_rows(1792, 256), 1792)
        self.assertEqual(dense.bucket_rows(1824, 256), 2048)
        self.assertEqual(dense.bucket_rows(1824, 128), 1920)
        self.assertEqual(dense.bucket_rows(1235, 256), 1280)
        self.assertEqual(dense.bucket_rows(1235, 128), 1280)
        self.assertEqual(dense.bucket_rows(1152, 128), 1152)
        self.assertEqual(dense.bucket_rows(1152, 256), 1280)
        self.assertEqual(dense.bucket_rows(100, 256), 128)
        self.assertEqual(dense.bucket_rows(128, 256), 128)
        self.assertEqual(dense.bucket_sizes(2048, 256), [128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048])
        self.assertEqual(len(dense.bucket_sizes(2048, 128)), 16)
        with self.assertRaises(ValueError):
            dense.bucket_rows(0, 256)
        with self.assertRaises(ValueError):
            dense.bucket_rows(4097, 256)
        with self.assertRaises(ValueError):
            dense.bucket_rows(512, 64)

    def test_dense_padded_norm_and_ba_zero_pollution_and_fresh_stream(self):
        """Unaligned half-batch (e.g. 1824 -> 2048) zero-pads inputs, launches at m_pad, truncates dst."""
        npu = NS(get_npu_format=lambda t: getattr(t, 'fmt', 2),
                 empty_with_format=lambda shape, dtype, device, acl_format: FakeBuf(shape, dtype, fmt=acl_format))

        class FakeBuf:
            def __init__(self, shape, dtype, fmt=2, fill=0.0):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = NS(type='npu', index=0)
                self.fmt = fmt
                self.data = np.full(self.shape, fill, dtype=np.float32)

            def data_ptr(self):
                return 256

            def is_contiguous(self):
                return True

            def storage_offset(self):
                return 0

            def numel(self):
                return int(np.prod(self.shape))

            def element_size(self):
                return 2 if self.dtype == 'half' else (4 if self.dtype == 'f32' else 1)

            def untyped_storage(self):
                return NS(nbytes=lambda: self.numel() * self.element_size())

            def __getitem__(self, sl):
                sub = FakeBuf(self.data[sl].shape, self.dtype, self.fmt)
                sub.data = self.data[sl]
                return sub

            def copy_(self, other):
                self.data[...] = other.data
                return self

        stream_ids = iter([101, 202])
        launched_norm = []

        def fake_norm(stream, xp, rp, wp, rop, fp, qp, sp, m_pad, eps, nz):
            launched_norm.append((stream, m_pad, nz))
            return 0

        vec = NS(launch_dense_v11_norm=fake_norm, launch_dense_v11_norm_nz=Mock(return_value=0))
        fake_torch = NS(
            float16='half', int8='i8', float32='f32',
            zeros=lambda shape, dtype, device: FakeBuf(shape, dtype, fill=0.0),
            empty=lambda shape, dtype, device: FakeBuf((shape,) if isinstance(shape, int) else shape, dtype, fill=7.0),
            npu=NS(current_device=lambda: 0, is_current_stream_capturing=lambda: False,
                   current_stream=lambda: NS(npu_stream=next(stream_ids))),
        )
        m = 1824
        x = FakeBuf((m, 5120), 'half', fill=1.5)
        r = FakeBuf((m, 5120), 'half', fill=2.5)
        w = FakeBuf((5120,), 'half', fill=0.5)
        dst = FakeBuf((m, 5120), 'half', fill=-1.0)
        with (patch.dict(os.environ, QWEN38_V11_BUCKET_STEP='256'),
              patch.object(dense, '_load', return_value=(npu, vec, None))):
            q, s = dense.norm_into(fake_torch, x, r, w, dst, None, 1e-6)
        self.assertEqual(launched_norm, [(101, 2048, 1)])
        self.assertEqual(q.shape, (2048, 5120))
        self.assertEqual(s.shape, (2048,))
        self.assertEqual(dst.shape, (1824, 5120))
        np.testing.assert_array_equal(dst.data, np.full((1824, 5120), 7.0, dtype=np.float32))

    def test_warmup_qbm_buckets(self):
        called_shapes = []

        class StubTensor:
            def __init__(self, shape, dtype, fmt=2, transposed=False):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = NS(type='npu', index=0)
                self.fmt = fmt
                self._transposed = transposed

            def zero_(self):
                return self

            def t(self):
                return StubTensor((self.shape[1], self.shape[0]), self.dtype, self.fmt, transposed=True)

            def stride(self):
                return (1, self.shape[0]) if self._transposed else (self.shape[1], 1)

            def is_contiguous(self):
                return not self._transposed

            def storage_offset(self):
                return 0

            def numel(self):
                return int(np.prod(self.shape))

            def element_size(self):
                return 2 if self.dtype == 'half' else (4 if self.dtype == 'f32' else 1)

            def untyped_storage(self):
                return NS(nbytes=lambda: self.numel() * self.element_size())

            def data_ptr(self):
                return 512

        npu = NS(
            get_npu_format=lambda t: t.fmt,
            npu_format_cast=lambda t, fmt: StubTensor(t.shape, t.dtype, fmt=fmt),
            empty_with_format=lambda shape, dtype, device, acl_format: StubTensor(shape, dtype, fmt=acl_format),
        )
        mm_lib = NS(launch_v11_qbm=lambda stream, q, w, ws, xs, y, m, k, n: (called_shapes.append((m, k, n)) or 0))
        sync = Mock()
        fake_torch = NS(
            int8='i8', float16='half', float32='f32',
            inference_mode=lambda: unittest.mock.MagicMock(),
            zeros=lambda shape, dtype, device: StubTensor(shape, dtype),
            ones=lambda shape, dtype, device: StubTensor(shape, dtype),
            npu=NS(current_device=lambda: 0, is_current_stream_capturing=lambda: False,
                   current_stream=lambda: NS(npu_stream=77), synchronize=sync),
        )
        with patch.object(dense, '_load', return_value=(npu, None, mm_lib)), patch.object(dense, '_SEEN', set()):
            warmed = dense.warmup_qbm_buckets(fake_torch, NS(type='npu', index=0), max_rows=512, step=256)
        self.assertEqual(len(warmed), 3 * len(dense.QBM_PROJECTIONS))
        self.assertEqual(called_shapes, warmed)
        sync.assert_called_once()


class TestV11GdnNzGeneral(unittest.TestCase):
    def test_conv_true_rows_and_ckpt(self):
        npu = NS(get_npu_format=lambda t: t.fmt)
        ex_calls = []

        def fake_ex(*args):
            ex_calls.append(args)
            return 0

        dev = NS(type='npu', index=0)

        def mk(shape, dtype='half', fmt=2, ptr=128):
            numel = int(np.prod(shape))
            esz = 2 if dtype == 'half' else (4 if dtype == 'i32' else 1)
            return NS(
                shape=tuple(shape), ndim=len(shape), dtype=dtype, device=dev, fmt=fmt,
                data_ptr=lambda: ptr, is_contiguous=lambda: True, storage_offset=lambda: 0,
                numel=lambda: numel, element_size=lambda: esz,
                untyped_storage=lambda: NS(nbytes=lambda: numel * esz),
            )

        class FlatBuf:
            def __init__(self, n):
                self.n = n

            def data_ptr(self):
                return 1024

            def __getitem__(self, sl):
                start, stop, _ = sl.indices(self.n)
                return NS(view=lambda *shape: (stop - start, shape))

        fake_torch = NS(
            float16='half', int32='i32', bool='bool',
            empty=lambda n, device, dtype: FlatBuf(n),
            compiler=NS(is_compiling=lambda: False),
            npu=NS(current_device=lambda: 0, is_current_stream_capturing=lambda: False,
                   current_stream=lambda: NS(npu_stream=99)),
        )
        qkvz = mk((2048, 4096), 'half', fmt=29, ptr=256)
        w = mk((4, 2560), 'half', ptr=320)
        state = mk((64, 10, 2560), 'half', ptr=384)
        idx = mk((1,), 'i32', ptr=448)
        warm = mk((1,), 'bool', ptr=480)
        ckpt_slot = mk((1,), 'i32', ptr=512)

        with patch.object(gdn_nz, '_load', return_value=(npu, Mock(), fake_ex)):
            q, k, v = gdn_nz.conv(fake_torch, qkvz, w, state, idx, warm,
                                  true_rows=1824, ckpt_row=1792, ckpt_slot=ckpt_slot)
        self.assertEqual(q, (1824 * 512, (1, 1824, 4, 128)))
        self.assertEqual(k, (1824 * 512, (1, 1824, 4, 128)))
        self.assertEqual(v, (1824 * 1536, (1, 1824, 12, 128)))
        self.assertEqual(len(ex_calls), 1)
        # (stream, qkvz, w, state, idx, warm, out, rows, nzRows, pitch, slots, hist, ckptRow, ckptSlot)
        self.assertEqual(ex_calls[0], (99, 256, 320, 384, 448, 480, 1024, 1824, 2048, 4096, 64, 10, 1792, 512))


class TestMidChunkCheckpoint(unittest.TestCase):
    def tearDown(self):
        mid_ckpt.clear_step_plan()

    def test_compute_mid_chunk_merge_rules(self):
        # 20K cold chunk 5: 16384 -> 20000 (tail=32 <= 511, merges into 3616 with ckpt at 3584)
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(16384, 20000, 4096), (3616, 3584))
        # Upper tail=257..511 now merges by default (DEFAULT_MAX_TAIL=511), while explicit max_tail=256 caps at 256
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(16384, 20224, 4096, max_tail=256), (3840, 3584))
        self.assertIsNone(mid_ckpt.compute_mid_chunk_merge(16384, 20225, 4096, max_tail=256))
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(16384, 20225, 4096), (3841, 3584))
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(16384, 20479, 4096), (4095, 3584))
        # 30K Turn-0 last chunk (28672 -> 30000, aligned=29696, tail=304) merges into 1328
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(28672, 30000, 4096), (1328, 1024))
        # Exact 512-aligned prompt -> no tail to merge
        self.assertIsNone(mid_ckpt.compute_mid_chunk_merge(16384, 20480, 4096))
        # Multi-turn incremental 29696 -> 32550 (aligned 32256, tail=294) & 32252 (aligned 31744, tail=508)
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(29696, 32550, 4096), (2854, 2560))
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(29696, 32252, 4096), (2556, 2048))
        # ckpt_offset == lo boundary case: 0 -> 1012 (aligned=512, tail=500, lo=512, hi=500)
        self.assertEqual(mid_ckpt.compute_mid_chunk_merge(0, 1012, 4096), (1012, 512))
        # Exceeds 4096 budget (20480 -> 24608 = 4128 > 4096) -> do not merge
        self.assertIsNone(mid_ckpt.compute_mid_chunk_merge(20480, 24608, 4096))
        # Already past aligned boundary -> do not merge
        self.assertIsNone(mid_ckpt.compute_mid_chunk_merge(19968, 20000, 4096))

    def test_build_step_plan_from_mamba_state(self):
        bt = np.arange(100, 150, dtype=np.int32).reshape(1, 50)  # block_table[38]=138, [39]=139
        kv_cfg = NS(kv_cache_groups=[NS(layer_names=['gdn.0', 'gdn.1'])])
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            plan = mid_ckpt.build_step_plan_from_mamba_state(
                num_reqs=1, num_computed=16384, q_len=3616, mamba_block_size=512,
                mamba_group_ids=[0], block_tables_np=(bt,), kv_cache_config=kv_cfg, null_block_id=0,
            )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.total_rows, 3616)
        self.assertEqual(plan.ckpt_offset, 3584)
        self.assertEqual(plan.ckpt_slot_by_layer, {'gdn.0': 138, 'gdn.1': 138})
        self.assertEqual(plan.work_slot_by_layer, {'gdn.0': 139, 'gdn.1': 139})
        ckpt_off, slot_id, slot_t = plan.get_layer_ckpt('gdn.0', torch.device('cpu'), torch)
        self.assertEqual((ckpt_off, slot_id), (3584, 138))
        self.assertEqual(slot_t.tolist(), [138])

        # Normal aligned 3584 step does NOT trigger mid-chunk checkpoint
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            self.assertIsNone(mid_ckpt.build_step_plan_from_mamba_state(
                num_reqs=1, num_computed=16384, q_len=3584, mamba_block_size=512,
                mamba_group_ids=[0], block_tables_np=(bt,), kv_cache_config=kv_cfg, null_block_id=0,
            ))

    def test_v9_halfstate_mid_chunk_ckpt_dispatch_3616(self):
        """Verify 3616 = 1792 + 1824 saves conv+SSM checkpoint at local 1792 (chunk 28) in second()."""
        fake_torch = NS(
            float16='fp16', float32='fp32', int32='i32',
            ones_like=Mock(return_value='true'),
            tensor=lambda vals, dtype, device: f'slot_tensor({vals[0]})',
            compiler=NS(is_compiling=lambda: False),
            npu=NS(is_current_stream_capturing=lambda: False),
        )
        cv = NS(single_prefill=Mock(return_value=True), eligible=Mock(return_value=True),
                launch=Mock(return_value='y'))
        mid_ssm = MagicMock(dtype='fp32')
        final_ssm = MagicMock(dtype='fp32')
        ckpt_ssm = MagicMock(dtype='fp32')
        kernel = Mock(side_effect=[(MagicMock(), mid_ssm), (MagicMock(), final_ssm, ckpt_ssm)])

        x = MagicMock(shape=(3616, 2560), device=0)
        b, a = (MagicMock(shape=(3616, 12), device=0) for _ in range(2))
        meta = NS(non_spec_state_indices_tensor='work_idx', has_initial_state=MagicMock(),
                  non_spec_query_start_loc='cu')
        ssm_state = MagicMock(shape=(64, 12, 128, 128), dtype='fp16', device=0)
        layer = NS(prefix='gdn.0', tp_size=4, activation='silu', A_log='log', dt_bias='bias',
                   conv1d=NS(bias=None, weight=MagicMock(shape=(2560, 1, 4))),
                   kv_cache=(NS(shape=(64, 10, 2560)), ssm_state),
                   rearrange_mixed_qkv=lambda y: ('q', 'k', 'v'))
        mod = NS(fused_gdn_gating_pytorch=Mock(return_value=('g', 'beta')),
                 maybe_save_kv_layer_to_connector=Mock())

        plan = mid_ckpt.MidChunkCkptPlan(
            total_rows=3616, ckpt_offset=3584, ckpt_slot_by_layer={'gdn.0': 38}
        )
        mid_ckpt.set_step_plan(plan)

        with (patch.dict(os.environ, QWEN38_V8_CONV_LIB='/tmp/mock.so'),
              patch.dict(sys.modules, torch=fake_torch, torch_npu=NS()),
              patch.object(hs, '_load', return_value=(cv, 'fn', NS(chunk_gated_delta_rule_27b_fast=kernel)))):
            parts = hs.prepare(layer, meta, x, b, a, mod=mod)
            self.assertEqual((parts.half, parts.hi_rows), (1792, 1824))
            parts.first()
            # First half (0..1792) has NO checkpoint
            self.assertEqual(cv.launch.call_args_list[0].kwargs, {})
            self.assertNotIn('_ckpt_chunk', kernel.call_args_list[0].kwargs)

            parts.second()
            # Second half (1792..3616) checkpoints conv at local row 1792 and SSM at chunk 28
            self.assertEqual(cv.launch.call_args_list[1].kwargs,
                             {'ckpt_row': 1792, 'ckpt_slot': 'slot_tensor(38)'})
            self.assertEqual(kernel.call_args_list[1].kwargs['_ckpt_chunk'], 28)

            # Both working slot and checkpoint slot committed to SSM cache
            commit = ssm_state.view.return_value.index_copy_
            self.assertEqual(commit.call_count, 2)
            self.assertEqual(commit.call_args_list[0].args[:2], (0, 'work_idx'))
            self.assertEqual(commit.call_args_list[1].args[:2], (0, 'slot_tensor(38)'))

    def test_v9_halfstate_mid_chunk_ckpt_at_first_half_boundary_1012(self):
        """Verify rows=1012 (lo=512, hi=500, ckpt_offset=512 == lo) saves conv+SSM ckpt in first()."""
        fake_torch = NS(
            float16='fp16', float32='fp32', int32='i32',
            ones_like=Mock(return_value='true'),
            tensor=lambda vals, dtype, device: f'slot_tensor({vals[0]})',
            compiler=NS(is_compiling=lambda: False),
            npu=NS(is_current_stream_capturing=lambda: False),
        )
        cv = NS(single_prefill=Mock(return_value=True), eligible=Mock(return_value=True),
                launch=Mock(return_value='y'))
        mid_ssm = MagicMock(dtype='fp32')
        ckpt_ssm = MagicMock(dtype='fp32')
        final_ssm = MagicMock(dtype='fp32')
        kernel = Mock(side_effect=[(MagicMock(), mid_ssm, ckpt_ssm), (MagicMock(), final_ssm)])

        x = MagicMock(shape=(1012, 2560), device=0)
        b, a = (MagicMock(shape=(1012, 12), device=0) for _ in range(2))
        meta = NS(non_spec_state_indices_tensor='work_idx', has_initial_state=MagicMock(),
                  non_spec_query_start_loc='cu')
        ssm_state = MagicMock(shape=(64, 12, 128, 128), dtype='fp16', device=0)
        layer = NS(prefix='gdn.0', tp_size=4, activation='silu', A_log='log', dt_bias='bias',
                   conv1d=NS(bias=None, weight=MagicMock(shape=(2560, 1, 4))),
                   kv_cache=(NS(shape=(64, 10, 2560)), ssm_state),
                   rearrange_mixed_qkv=lambda y: ('q', 'k', 'v'))
        mod = NS(fused_gdn_gating_pytorch=Mock(return_value=('g', 'beta')),
                 maybe_save_kv_layer_to_connector=Mock())

        plan = mid_ckpt.MidChunkCkptPlan(
            total_rows=1012, ckpt_offset=512, ckpt_slot_by_layer={'gdn.0': 10}
        )
        mid_ckpt.set_step_plan(plan)

        with (patch.dict(os.environ, QWEN38_V8_CONV_LIB='/tmp/mock.so'),
              patch.dict(sys.modules, torch=fake_torch, torch_npu=NS()),
              patch.object(hs, '_load', return_value=(cv, 'fn', NS(chunk_gated_delta_rule_27b_fast=kernel)))):
            parts = hs.prepare(layer, meta, x, b, a, mod=mod)
            self.assertEqual((parts.half, parts.hi_rows), (512, 500))
            parts.first()
            # First half (0..512) checkpoints conv at row 512 and SSM at chunk 8
            self.assertEqual(cv.launch.call_args_list[0].kwargs,
                             {'ckpt_row': 512, 'ckpt_slot': 'slot_tensor(10)'})
            self.assertEqual(kernel.call_args_list[0].kwargs['_ckpt_chunk'], 8)

            parts.second()
            # Second half (512..1012) has no checkpoint
            self.assertEqual(cv.launch.call_args_list[1].kwargs, {})
            self.assertNotIn('_ckpt_chunk', kernel.call_args_list[1].kwargs)

            commit = ssm_state.view.return_value.index_copy_
            self.assertEqual(commit.call_count, 2)
            self.assertEqual(commit.call_args_list[0].args[:2], (0, 'work_idx'))
            self.assertEqual(commit.call_args_list[1].args[:2], (0, 'slot_tensor(10)'))

    def test_cpu_numerical_mid_chunk_checkpoint_exact_equivalence(self):
        """Pure-PyTorch CPU oracle: single-pass 3616 w/ mid-chunk ckpt == two-pass 3584 + 32."""
        torch.manual_seed(2712)
        T1, T2 = 128, 32  # exact scaled proxy for 3584 + 32 (2 full 64-chunks + 32 tail)
        T = T1 + T2
        C, Hk, Hv, D = 16, 1, 2, 8  # compact dims for fast exact CPU verification

        # 1. Conv1d (width 4, SiLU) single-pass with mid-chunk 3-row history save vs two-pass
        x_raw = torch.randn(T, C, dtype=torch.float16)
        w_conv = torch.randn(4, C, dtype=torch.float16)
        init_conv = torch.randn(3, C, dtype=torch.float16)

        def run_conv(x, state):
            padded = torch.cat([state, x], dim=0).float()
            w = w_conv.float()
            acc = (padded[0:len(x)] * w[0] + padded[1:len(x)+1] * w[1]
                   + padded[2:len(x)+2] * w[2] + padded[3:len(x)+3] * w[3])
            out = torch.nn.functional.silu(acc).half()
            new_state = x[-3:].clone()
            return out, new_state

        y_single, final_conv_single = run_conv(x_raw, init_conv)
        ckpt_conv_single = x_raw[T1 - 3:T1].clone()

        y_p1, state_after_t1 = run_conv(x_raw[:T1], init_conv)
        y_p2, final_conv_two = run_conv(x_raw[T1:], state_after_t1)

        self.assertTrue(torch.equal(ckpt_conv_single.view(torch.int16), state_after_t1.view(torch.int16)))
        self.assertTrue(torch.equal(final_conv_single.view(torch.int16), final_conv_two.view(torch.int16)))
        self.assertTrue(torch.equal(y_single.view(torch.int16), torch.cat([y_p1, y_p2], 0).view(torch.int16)))

        # 2. Chunked GDN SSM recurrence (chunk_size=64) single-pass w/ ckpt at chunk 2 vs two-pass
        q = torch.randn(T, Hv, D, dtype=torch.float32) * 0.1
        k = torch.randn(T, Hv, D, dtype=torch.float32) * 0.1
        v = torch.randn(T, Hv, D, dtype=torch.float32) * 0.1
        g = -torch.rand(T, Hv, dtype=torch.float32) * 0.2
        beta = torch.sigmoid(torch.randn(T, Hv, dtype=torch.float32))
        h0 = torch.randn(Hv, D, D, dtype=torch.float32) * 0.05

        def run_gdn(q_in, k_in, v_in, g_in, b_in, h_init, ckpt_chunk=0):
            h = h_init.clone()
            outs = []
            ckpt_h = None
            n_chunks = (len(q_in) + 63) // 64
            for c in range(n_chunks):
                sl = slice(c * 64, min((c + 1) * 64, len(q_in)))
                for t in range(sl.start, sl.stop):
                    h = h * g_in[t].exp()[:, None, None]
                    v_pred = torch.einsum('hd,hde->he', k_in[t], h)
                    delta = (v_in[t] - v_pred) * b_in[t][:, None]
                    h = h + torch.einsum('hd,he->hde', k_in[t], delta)
                    o = torch.einsum('hd,hde->he', q_in[t], h)
                    outs.append(o)
                if ckpt_chunk and (c + 1) == ckpt_chunk:
                    ckpt_h = h.clone()
            return torch.stack(outs, dim=0), h, ckpt_h

        o_single, h_final_single, h_ckpt_single = run_gdn(q, k, v, g, beta, h0, ckpt_chunk=2)
        o_p1, h_after_t1, _ = run_gdn(q[:T1], k[:T1], v[:T1], g[:T1], beta[:T1], h0)
        o_p2, h_final_two, _ = run_gdn(q[T1:], k[T1:], v[T1:], g[T1:], beta[T1:], h_after_t1)

        self.assertTrue(torch.equal(h_ckpt_single, h_after_t1))
        self.assertTrue(torch.equal(h_final_single, h_final_two))
        self.assertTrue(torch.equal(o_single, torch.cat([o_p1, o_p2], dim=0)))


class TestSchedulerTailMerge(unittest.TestCase):
    def test_v7_scheduler_merges_32_token_tail_and_handles_oom(self):
        import runpy
        from pathlib import Path

        patches_dir = Path(__file__).resolve().parents[1] / 'patches'

        class FakeBase:
            def __init__(self):
                self.max_num_scheduled_tokens = 4096
                self.max_num_active_reqs = 16
                self.num_waiting_for_streaming_input = 0
                self.running = []
                self.waiting = []
                self.cache_config = NS(mamba_block_size=512)
                self.kv_cache_manager = NS(allocate_slots=Mock(return_value=([312], [39])))

            def schedule(self, throttle_prefills=False):
                req = self.running[0]
                # Simulate upstream align-mode capping at 19968 (3584 tokens)
                sched = 3584
                req.num_computed_tokens += sched
                cached = NS(req_ids=[req.request_id], new_block_ids=[([300], [38])])
                return NS(
                    num_scheduled_tokens={req.request_id: sched},
                    total_num_scheduled_tokens=sched,
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=cached,
                )

        stub_sched_mod = NS(LongPrefillScheduler=FakeBase)
        stub_out_mod = NS(SchedulerOutput=object)
        with patch.dict(sys.modules, {
            'long_prefill_scheduler': stub_sched_mod,
            'vllm.v1.core.sched.output': stub_out_mod,
            'v12_mid_chunk_ckpt': mid_ckpt,
        }):
            ns = runpy.run_path(str(patches_dir / 'v7_long_prefill.py'))
            SchedCls = ns['LongPrefillScheduler']

        # 1. With QWEN38_V12_MID_CHUNK_CKPT=1, merges 32-token tail into 3616!
        sched = SchedCls()
        req = NS(request_id='r0', num_prompt_tokens=20000, num_computed_tokens=16384, num_output_placeholders=0)
        sched.running = [req]
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out = sched.schedule()
        self.assertEqual(out.num_scheduled_tokens['r0'], 3616)
        self.assertEqual(out.total_num_scheduled_tokens, 3616)
        self.assertEqual(out.scheduled_cached_reqs.new_block_ids[0], ([300, 312], [38, 39]))
        self.assertEqual(req.num_computed_tokens, 20000)
        self.assertEqual(req.num_output_placeholders, 1)
        sched.kv_cache_manager.allocate_slots.assert_called_once_with(req, 32)

        # 2. On OOM (allocate_slots -> None), cleanly leaves original 3584 output untouched!
        sched_oom = SchedCls()
        sched_oom.kv_cache_manager.allocate_slots = Mock(return_value=None)
        req2 = NS(request_id='r1', num_prompt_tokens=20000, num_computed_tokens=16384, num_output_placeholders=0)
        sched_oom.running = [req2]
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out2 = sched_oom.schedule()
        self.assertEqual(out2.num_scheduled_tokens['r1'], 3584)
        self.assertEqual(out2.total_num_scheduled_tokens, 3584)
        self.assertEqual(req2.num_computed_tokens, 19968)
        self.assertEqual(req2.num_output_placeholders, 0)

        # 3. With QWEN38_V12_MID_CHUNK_CKPT=0, unchanged v5/v7 behavior (3584)
        sched_off = SchedCls()
        req3 = NS(request_id='r2', num_prompt_tokens=20000, num_computed_tokens=16384, num_output_placeholders=0)
        sched_off.running = [req3]
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='0'):
            out3 = sched_off.schedule()
        self.assertEqual(out3.num_scheduled_tokens['r2'], 3584)
        sched_off.kv_cache_manager.allocate_slots.assert_not_called()

    def test_v7_scheduler_async_invariants_after_merge(self):
        """AsyncScheduler-faithful test covering num_in_flight_tokens, is_prefill_chunk,
        _inflight_prefills, has_structured_output_requests, num_output_placeholders,
        spec_token_ids ([-1]*7 for DFlash2 async step 1), and next_decode_eligible_step.
        """
        import runpy
        from pathlib import Path

        patches_dir = Path(__file__).resolve().parents[1] / 'patches'

        class AsyncReq:
            def __init__(self, req_id, prompt_len, computed, *, structured=False):
                self.request_id = req_id
                self.num_prompt_tokens = prompt_len
                self.num_computed_tokens = computed
                self.num_in_flight_tokens = 0
                self.is_prefill_chunk = False
                self.use_structured_output = structured
                self.num_output_placeholders = 0
                self.spec_token_ids = []
                self.next_decode_eligible_step = 0

        class FakeAsyncBase:
            def __init__(self):
                self.max_num_scheduled_tokens = 4096
                self.max_num_active_reqs = 16
                self.num_waiting_for_streaming_input = 0
                self.running = []
                self.waiting = []
                self.cache_config = NS(mamba_block_size=512)
                self.kv_cache_manager = NS(allocate_slots=Mock(return_value=([312], [39])))
                self._inflight_prefills = set()
                self.current_step = 42
                self.decode_stagger = 2

            def schedule(self, throttle_prefills=False):
                req = self.running[0]
                sched = 3584
                req.num_computed_tokens += sched
                req.num_in_flight_tokens += sched
                # Pre-merge: 19968 < 20000 -> treated as intermediate prefill chunk
                req.is_prefill_chunk = True
                self._inflight_prefills.add(req)
                cached = NS(req_ids=[req.request_id], new_block_ids=[([300], [38])])
                return NS(
                    num_scheduled_tokens={req.request_id: sched},
                    total_num_scheduled_tokens=sched,
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=cached,
                    has_structured_output_requests=False,
                    num_spec_tokens_to_schedule=7,
                )

            def update_from_output(self, req, output):
                req.num_in_flight_tokens -= output.num_scheduled_tokens[req.request_id]

        with patch.dict(sys.modules, {
            'long_prefill_scheduler': NS(LongPrefillScheduler=FakeAsyncBase),
            'vllm.v1.core.sched.output': NS(SchedulerOutput=object),
            'v12_mid_chunk_ckpt': mid_ckpt,
        }):
            ns = runpy.run_path(str(patches_dir / 'v7_long_prefill.py'))
            SchedCls = ns['LongPrefillScheduler']

        # Case 1: successful merge of 32-token tail on 20K request
        sched = SchedCls()
        req = AsyncReq('r_async', 20000, 16384, structured=True)
        sched.running = [req]
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out = sched.schedule()
        self.assertEqual(out.num_scheduled_tokens['r_async'], 3616)
        self.assertEqual(out.total_num_scheduled_tokens, 3616)
        self.assertEqual(req.num_computed_tokens, 20000)
        self.assertEqual(req.num_in_flight_tokens, 3616)
        self.assertFalse(req.is_prefill_chunk)
        self.assertEqual(sched._inflight_prefills, set())
        self.assertTrue(out.has_structured_output_requests)
        self.assertEqual(req.num_output_placeholders, 1)
        self.assertEqual(req.spec_token_ids, [-1] * 7)
        self.assertEqual(req.next_decode_eligible_step, 44)
        # Simulated update_from_output must yield exact 0 (never underflow to -32!)
        sched.update_from_output(req, out)
        self.assertEqual(req.num_in_flight_tokens, 0)

        # Case 2: OOM rollback preserves all pre-merge AsyncScheduler invariants intact
        sched_oom = SchedCls()
        sched_oom.kv_cache_manager.allocate_slots = Mock(return_value=None)
        req_oom = AsyncReq('r_oom', 20000, 16384, structured=True)
        sched_oom.running = [req_oom]
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out_oom = sched_oom.schedule()
        self.assertEqual(out_oom.num_scheduled_tokens['r_oom'], 3584)
        self.assertEqual(req_oom.num_computed_tokens, 19968)
        self.assertEqual(req_oom.num_in_flight_tokens, 3584)
        self.assertTrue(req_oom.is_prefill_chunk)
        self.assertIn(req_oom, sched_oom._inflight_prefills)
        self.assertFalse(out_oom.has_structured_output_requests)
        self.assertEqual(req_oom.num_output_placeholders, 0)
        self.assertEqual(req_oom.spec_token_ids, [])
        sched_oom.update_from_output(req_oom, out_oom)
        self.assertEqual(req_oom.num_in_flight_tokens, 0)

    def test_v7_scheduler_waiting_prefix_hit_and_paused_decode_synergy(self):
        """Post-super().schedule() evaluation merges prefix-cached waiting turns (0 -> 29696)
        with tails 294/508 AND works when Track A pauses a pure-Decode request in self.running.
        """
        import runpy
        from pathlib import Path

        patches_dir = Path(__file__).resolve().parents[1] / 'patches'

        class WarmWaitingReq:
            def __init__(self, req_id, prompt_len, computed=0):
                self.request_id = req_id
                self.num_prompt_tokens = prompt_len
                self.num_computed_tokens = computed
                self.num_in_flight_tokens = 0
                self.is_prefill_chunk = False
                self.use_structured_output = False
                self.num_output_placeholders = 0
                self.spec_token_ids = []
                self.next_decode_eligible_step = 0

        class FakePrefixBase:
            def __init__(self, prefix_hit, sched_tokens, *, capacity=8192):
                self.max_num_scheduled_tokens = capacity
                self.num_waiting_for_streaming_input = 0
                self.running = []
                self.waiting = []
                self.requests = {}
                self.cache_config = NS(mamba_block_size=512)
                self.kv_cache_manager = NS(allocate_slots=Mock(return_value=([405], [63])))
                self._inflight_prefills = set()
                self.current_step = 100
                self.decode_stagger = 1
                self._prefix_hit = prefix_hit
                self._sched_tokens = sched_tokens
                self.seen_capacities = []

            def schedule(self, throttle_prefills=False):
                self.seen_capacities.append(self.max_num_scheduled_tokens)
                req = self.waiting.pop(0)
                self.running.append(req)
                # Prefix cache hit occurs INSIDE super().schedule()!
                pre = self._prefix_hit
                sched = self._sched_tokens
                req.num_computed_tokens = pre + sched
                req.num_in_flight_tokens += sched
                req.is_prefill_chunk = True
                self._inflight_prefills.add(req)
                new_req_data = NS(
                    req_id=req.request_id,
                    num_computed_tokens=pre,
                    block_ids=([400, 401], [61, 62]),
                )
                return NS(
                    num_scheduled_tokens={req.request_id: sched},
                    total_num_scheduled_tokens=sched,
                    scheduled_new_reqs=[new_req_data],
                    scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
                    scheduled_spec_decode_tokens={},
                    has_structured_output_requests=False,
                    num_spec_tokens_to_schedule=7,
                )

            def update_from_output(self, req, output):
                req.num_in_flight_tokens -= output.num_scheduled_tokens[req.request_id]

        with patch.dict(sys.modules, {
            'long_prefill_scheduler': NS(LongPrefillScheduler=FakePrefixBase),
            'vllm.v1.core.sched.output': NS(SchedulerOutput=object),
            'v12_mid_chunk_ckpt': mid_ckpt,
        }):
            ns = runpy.run_path(str(patches_dir / 'v7_long_prefill.py'))
            SchedCls = ns['LongPrefillScheduler']

        # Case 1: waiting request starts at computed=0, hits 29696 prefix, schedules 2560, tail=294 -> 2854
        sched1 = SchedCls(prefix_hit=29696, sched_tokens=2560, capacity=4096)
        req1 = WarmWaitingReq('turn_294', prompt_len=32550, computed=0)
        sched1.waiting = [req1]
        sched1.requests = {req1.request_id: req1}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out1 = sched1.schedule()
        self.assertEqual(out1.num_scheduled_tokens['turn_294'], 2854)
        self.assertEqual(out1.total_num_scheduled_tokens, 2854)
        self.assertEqual(out1.scheduled_new_reqs[0].block_ids, ([400, 401, 405], [61, 62, 63]))
        self.assertEqual(req1.num_computed_tokens, 32550)
        self.assertEqual(req1.num_in_flight_tokens, 2854)
        self.assertFalse(req1.is_prefill_chunk)
        self.assertEqual(sched1._inflight_prefills, set())
        self.assertEqual(req1.spec_token_ids, [-1] * 7)
        sched1.kv_cache_manager.allocate_slots.assert_called_once_with(req1, 294)
        sched1.update_from_output(req1, out1)
        self.assertEqual(req1.num_in_flight_tokens, 0)

        # Case 2: waiting request with tail=508 (29696 + 2048 + 508 = 32252) -> single merged 2556 chunk
        sched2 = SchedCls(prefix_hit=29696, sched_tokens=2048, capacity=4096)
        req2 = WarmWaitingReq('turn_508', prompt_len=32252, computed=0)
        sched2.waiting = [req2]
        sched2.requests = {req2.request_id: req2}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out2 = sched2.schedule()
        self.assertEqual(out2.num_scheduled_tokens['turn_508'], 2556)
        self.assertEqual(out2.total_num_scheduled_tokens, 2556)
        self.assertEqual(req2.num_computed_tokens, 32252)
        self.assertFalse(req2.is_prefill_chunk)
        sched2.kv_cache_manager.allocate_slots.assert_called_once_with(req2, 508)

        # Case 3: Track A x Track B synergy — paused pure-Decode req in self.running must NOT lift
        # capacity > 4096 AND must NOT block waiting warm prefill from merging its tail in 1 step!
        sched3 = SchedCls(prefix_hit=29696, sched_tokens=2560, capacity=8192)
        dec_req = WarmWaitingReq('dec_active', prompt_len=20000, computed=20000)
        pref_req = WarmWaitingReq('warm_prefill', prompt_len=32550, computed=0)
        sched3.running = [dec_req]
        sched3.waiting = [pref_req]
        sched3.requests = {dec_req.request_id: dec_req, pref_req.request_id: pref_req}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out3 = sched3.schedule()
        # Pure-decode head did NOT trigger use_full_capacity (stayed capped at 4096)
        self.assertEqual(sched3.seen_capacities, [4096])
        self.assertEqual(out3.num_scheduled_tokens, {'warm_prefill': 2854})
        self.assertEqual(pref_req.num_computed_tokens, 32550)
        self.assertFalse(pref_req.is_prefill_chunk)
        sched3.update_from_output(pref_req, out3)
        self.assertEqual(pref_req.num_in_flight_tokens, 0)

    def test_v7_scheduler_skips_tail_merge_when_mm_encoder_input_overlaps_tail(self):
        """Prevent Encoder cache miss when multimodal image tokens fall inside merged <=511 tail."""
        import runpy
        from pathlib import Path

        patches_dir = Path(__file__).resolve().parents[1] / 'patches'

        class FakeMMBase:
            def __init__(self, pre_computed, scheduled):
                self.max_num_scheduled_tokens = 4096
                self.max_num_active_reqs = 16
                self.num_waiting_for_streaming_input = 0
                self.running = []
                self.waiting = []
                self.requests = {}
                self.cache_config = NS(mamba_block_size=512)
                self.kv_cache_manager = NS(allocate_slots=Mock(return_value=([501], [70])))
                self._pre = pre_computed
                self._sched = scheduled

            def schedule(self, throttle_prefills=False):
                req = self.running[0]
                req.num_computed_tokens = self._pre + self._sched
                cached = NS(
                    req_ids=[req.request_id],
                    new_block_ids=[([500], [69])],
                    num_computed_tokens=[self._pre],
                )
                return NS(
                    num_scheduled_tokens={req.request_id: self._sched},
                    total_num_scheduled_tokens=self._sched,
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=cached,
                )

        with patch.dict(sys.modules, {
            'long_prefill_scheduler': NS(LongPrefillScheduler=FakeMMBase),
            'vllm.v1.core.sched.output': NS(SchedulerOutput=object),
            'v12_mid_chunk_ckpt': mid_ckpt,
        }):
            ns = runpy.run_path(str(patches_dir / 'v7_long_prefill.py'))
            SchedCls = ns['LongPrefillScheduler']

        # Repro of 2026-12-18 crash: pre=34816, scheduled=512 (aligned=35328), prompt=35742 (tail=414).
        # Case 1: new image starts inside tail [35328, 35742) -> MUST NOT merge!
        s1 = SchedCls(pre_computed=34816, scheduled=512)
        r1 = NS(
            request_id='mm_in_tail',
            num_prompt_tokens=35742,
            num_computed_tokens=34816,
            num_output_placeholders=0,
            has_encoder_inputs=True,
            mm_features=[
                NS(mm_position=NS(offset=12000, length=256)),
                NS(mm_position=NS(offset=35350, length=200)),
            ],
        )
        s1.running = [r1]
        s1.requests = {r1.request_id: r1}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out1 = s1.schedule()
        self.assertEqual(out1.num_scheduled_tokens['mm_in_tail'], 512)
        self.assertEqual(r1.num_computed_tokens, 35328)
        s1.kv_cache_manager.allocate_slots.assert_not_called()

        # Case 2: image straddles aligned boundary 35328 -> MUST NOT merge!
        s2 = SchedCls(pre_computed=34816, scheduled=512)
        r2 = NS(
            request_id='mm_straddle',
            num_prompt_tokens=35742,
            num_computed_tokens=34816,
            num_output_placeholders=0,
            has_encoder_inputs=True,
            mm_features=[NS(mm_position=NS(offset=35200, length=256))],
        )
        s2.running = [r2]
        s2.requests = {r2.request_id: r2}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out2 = s2.schedule()
        self.assertEqual(out2.num_scheduled_tokens['mm_straddle'], 512)
        s2.kv_cache_manager.allocate_slots.assert_not_called()

        # Case 3: all images strictly before tail_start=35328 -> safe to merge tail=414 -> 926!
        s3 = SchedCls(pre_computed=34816, scheduled=512)
        r3 = NS(
            request_id='mm_before_tail',
            num_prompt_tokens=35742,
            num_computed_tokens=34816,
            num_output_placeholders=0,
            has_encoder_inputs=True,
            mm_features=[
                NS(mm_position=NS(offset=12000, length=256)),
                NS(mm_position=NS(offset=35072, length=256)),  # ends at exact 35328
            ],
        )
        s3.running = [r3]
        s3.requests = {r3.request_id: r3}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out3 = s3.schedule()
        self.assertEqual(out3.num_scheduled_tokens['mm_before_tail'], 926)
        self.assertEqual(r3.num_computed_tokens, 35742)
        s3.kv_cache_manager.allocate_slots.assert_called_once_with(r3, 414)

        # Case 4: has_encoder_inputs=True but mm_features missing -> fail-safe skip merge!
        s4 = SchedCls(pre_computed=34816, scheduled=512)
        r4 = NS(
            request_id='mm_unknown',
            num_prompt_tokens=35742,
            num_computed_tokens=34816,
            num_output_placeholders=0,
            has_encoder_inputs=True,
            mm_features=None,
        )
        s4.running = [r4]
        s4.requests = {r4.request_id: r4}
        with patch.dict(os.environ, QWEN38_V12_MID_CHUNK_CKPT='1'):
            out4 = s4.schedule()
        self.assertEqual(out4.num_scheduled_tokens['mm_unknown'], 512)
        s4.kv_cache_manager.allocate_slots.assert_not_called()


class TestGeneralizedEdgesSchedule(unittest.TestCase):
    def test_asymmetric_incremental_rows_schedule(self):
        """Verify edges.schedule works for 512, 1024, 2387, and 3616 across modes A/B/C/D."""
        for rows in (512, 1024, 2387, 3616):
            lo_n, hi_n = dense.split_half_rows(rows)
            for mode in ('B', 'C', 'D'):
                with self.subTest(rows=rows, mode=mode):
                    sim, side = EdgeSim(), Stream()
                    residual = Tensor([1] * rows)
                    rr, x = Tensor([None] * rows), Tensor([None] * rows)
                    proj_spans, inp_spans = [], []

                    def project(span):
                        proj_spans.append(span)
                        y = Tensor([None] * (span.stop - span.start))
                        sim.active.commands.append(lambda: y.write(range(span.start, span.stop)))
                        return y

                    def next_input(out, r, span):
                        inp_spans.append(span)
                        qkvz = Tensor([None] * (span.stop - span.start))

                        def compute():
                            rr[span].write([a + b for a, b in zip(out[span].read(), r[span].read())])
                            x[span].write([v * 2 for v in rr[span].read()])
                            qkvz.write([v + 5 for v in x[span].read()])

                        sim.active.commands.append(compute)
                        return qkvz

                    with patch.object(edges.pipe, 'mlp', sim.mlp):
                        z, r, qkvz = edges.schedule(sim, edges.pipe, sim, 1, side, None, mode,
                                                    residual, None, project, next_input)
                    sim.main.drain()
                    self.assertEqual(r.read(), [4 * v + 1 for v in range(rows)])
                    self.assertEqual(z.read(), [12 * v for v in r.read()])
                    self.assertEqual(qkvz.read(), [26 * v + 5 for v in r.read()])
                    halves = [slice(0, lo_n), slice(lo_n, rows)]
                    self.assertEqual(proj_spans, halves if mode in 'BD' else [slice(0, rows)])
                    self.assertEqual(inp_spans, halves if mode in 'CD' else [slice(0, rows)])


if __name__ == '__main__':
    unittest.main()
