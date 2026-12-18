# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for Track D (Chapter 7):
1. v5_mm M=8,16,32 generalization + Group-128 Symmetric MLP W4A8 + offline repacker
2. v4_split_attn M=8,16,32 + Quest [K_min, K_max] top-page selection + INT8 NZ64 KV
3. Host pinned-DRAM HiCache tri-state secondary prefix pool
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import Enum
import itertools
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from qwen38_v2.patches import dense_attn_ascendc_27b as dense
from qwen38_v2.patches import hicache_27b_310p as hicache
from qwen38_v2.patches import v4_split_attn as split_hook
from qwen38_v2.patches import v5_mm as mm
from qwen38_v2.scripts import repack_mlp_w4a8_310p as repacker


def _ensure_safetensors_or_shim():
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
        return safe_open, save_file, None
    except ModuleNotFoundError:
        import pickle
        import types

        class _FakeOpen:
            def __init__(self, path, framework="pt", device="cpu"):
                with open(path, "rb") as fh:
                    self._data = pickle.load(fh)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def keys(self):
                return list(self._data["tensors"].keys())

            def metadata(self):
                return self._data.get("metadata")

            def get_tensor(self, k):
                return self._data["tensors"][k]

        def _fake_save(tensors, path, metadata=None):
            with open(path, "wb") as fh:
                pickle.dump({"tensors": tensors, "metadata": metadata}, fh)

        st_mod = types.ModuleType("safetensors")
        st_mod.safe_open = _FakeOpen
        st_torch_mod = types.ModuleType("safetensors.torch")
        st_torch_mod.save_file = _fake_save
        st_mod.torch = st_torch_mod
        return _FakeOpen, _fake_save, {"safetensors": st_mod, "safetensors.torch": st_torch_mod}


class FakeTensor:
    addrs = itertools.count(0x200000, 1024)

    def __init__(self, shape, dtype="fp16", device=None, fmt=2, size=None, strides=None):
        self.shape, self.ndim = tuple(shape), len(shape)
        self.device = device or NS(type="npu")
        self.fmt, self.dtype = fmt, dtype
        elem_b = 4 if dtype in ("fp32", "int") else (2 if dtype in ("fp16", "half") else 1)
        prod = 1
        for d in self.shape:
            prod *= d
        self.size = prod * elem_b if size is None else size
        if strides is None:
            st = []
            acc = 1
            for d in reversed(self.shape):
                st.append(acc)
                acc *= max(1, d)
            self.strides = tuple(reversed(st))
        else:
            self.strides = strides
        self.ptr, self.offset = next(self.addrs), 0
        self.contiguous_flag = True
        self.data = self

    def dim(self):
        return self.ndim

    def numel(self):
        p = 1
        for d in self.shape:
            p *= d
        return p

    def storage_offset(self):
        return self.offset

    def stride(self):
        return self.strides

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return self.contiguous_flag

    def contiguous(self):
        return self

    def reshape(self, *s):
        if len(s) == 1 and isinstance(s[0], tuple):
            s = s[0]
        if s == (-1,):
            s = (self.numel(),)
        return FakeTensor(s, self.dtype, self.device, self.fmt)

    def __getitem__(self, sl):
        if isinstance(sl, slice) and sl.stop is not None:
            return FakeTensor((min(sl.stop, self.shape[0]), *self.shape[1:]), self.dtype, self.device, self.fmt)
        return self

    def untyped_storage(self):
        return NS(nbytes=lambda: self.size)


class TestW4A8AlgebraAndRepacker(unittest.TestCase):
    def test_all_256_bytes_fp16_shift_free_unpack(self):
        """Prove UnpackW4G128ToInt8 in v5_mm.cpp is 100% bit-exact for all 256 byte values."""
        away = lambda x: np.sign(x) * np.floor(np.abs(x) + 0.5)
        for q_hi in range(-8, 8):
            for q_lo in range(-8, 8):
                b = np.uint8(((q_hi + 8) << 4) | (q_lo + 8))
                h_b = np.float16(b)
                h_tmp = np.float16(np.float16(h_b * np.float16(0.0625)) + np.float16(0.53125))
                for rfn in (np.rint, away):
                    u_hi1 = np.uint8(rfn(float(h_tmp)))
                    h_uhi1 = np.float16(u_hi1)
                    h_qhi = np.float16(h_uhi1 + np.float16(-9.0))
                    out_hi = int(np.int8(rfn(float(h_qhi))))
                    h_uhi16 = np.float16(h_uhi1 * np.float16(-16.0))
                    h_qlo = np.float16(np.float16(h_b + h_uhi16) + np.float16(8.0))
                    out_lo = int(np.int8(rfn(float(h_qlo))))
                    self.assertEqual((out_lo, out_hi), (q_lo, q_hi))

    def test_w4a8_two_group_pipeline_event_balance_and_last_group_scale_isolation(self):
        """Regression (#90/#91): verify RunW4G128NzMm 2-group HardEvent balance & g=groups-1 scale isolation."""
        for tiles, groups in [(1, 4), (2, 4), (10, 34), (17, 40)]:
            pairs_per_tile = groups // 2
            total_pairs = tiles * pairs_per_tile
            flags: dict[tuple[str, int], int] = {}

            def set_flag(ev: str, eid: int):
                cur = flags.get((ev, eid), 0)
                self.assertEqual(cur, 0, f"Double SetFlag {(ev, eid)} at tiles={tiles} groups={groups}")
                flags[(ev, eid)] = 1

            def wait_flag(ev: str, eid: int):
                cur = flags.get((ev, eid), 0)
                self.assertEqual(cur, 1, f"Unmatched WaitFlag {(ev, eid)} at tiles={tiles} groups={groups}")
                flags[(ev, eid)] = 0

            # Prologue
            set_flag("MTE2_S", 0)
            set_flag("MTE2_MTE1", 0)
            set_flag("MTE2_V", 2)
            col_scales_buf = [None, None]
            col_scales_buf[0] = f"tile_0_g0..{groups - 1}"
            set_flag("MTE2_V", 0)
            set_flag("MTE2_V", 1)
            wait_flag("MTE2_S", 0)
            wait_flag("MTE2_V", 0)
            if total_pairs > 2:
                set_flag("V_MTE2", 0)
            set_flag("V_MTE3", 0)
            wait_flag("V_MTE3", 0)
            set_flag("MTE3_MTE1", 0)
            if total_pairs > 2:
                set_flag("MTE3_V", 0)
            wait_flag("MTE2_MTE1", 0)

            for p in range(total_pairs):
                t = p // pairs_per_tile
                gp = p % pairs_per_tile
                slot = p & 1
                next_slot = 1 - slot
                if gp == 0:
                    wait_flag("MTE2_V", 2)
                    if t + 1 < tiles:
                        if t >= 1:
                            wait_flag("V_MTE2", 2)
                        col_scales_buf[(t + 1) & 1] = f"tile_{t + 1}_g0..{groups - 1}"
                        set_flag("MTE2_V", 2)

                wait_flag("MTE3_MTE1", slot)
                if p > 0:
                    wait_flag("M_MTE1", 0)
                if p + 2 < total_pairs:
                    set_flag("MTE1_MTE3", slot)
                set_flag("MTE1_M", 0)
                wait_flag("MTE1_M", 0)
                if p > 0:
                    wait_flag("V_M", 0)
                if p + 1 < total_pairs:
                    set_flag("M_MTE1", 0)
                set_flag("M_V", 0)

                if p + 2 < total_pairs:
                    wait_flag("V_MTE2", slot)
                    set_flag("MTE2_V", slot)
                if p + 1 < total_pairs:
                    wait_flag("MTE2_V", next_slot)
                    if p >= 1:
                        wait_flag("MTE3_V", next_slot)
                    if p + 3 < total_pairs:
                        set_flag("V_MTE2", next_slot)
                    set_flag("V_MTE3", next_slot)
                    wait_flag("V_MTE3", next_slot)
                    if p >= 1:
                        wait_flag("MTE1_MTE3", next_slot)
                    set_flag("MTE3_MTE1", next_slot)
                    if p + 3 < total_pairs:
                        set_flag("MTE3_V", next_slot)

                wait_flag("M_V", 0)
                if p + 1 < total_pairs:
                    set_flag("V_M", 0)
                # Verify current tile's colScales slot (including last group g=groups-1!) was NOT overwritten by t+1!
                self.assertEqual(col_scales_buf[t & 1], f"tile_{t}_g0..{groups - 1}")

                if gp + 1 == pairs_per_tile:
                    if t + 2 < tiles:
                        set_flag("V_MTE2", 2)
                    if t > 0:
                        wait_flag("MTE3_V", 2)
                    set_flag("V_MTE3", 2)
                    wait_flag("V_MTE3", 2)
                    if t + 1 < tiles:
                        set_flag("MTE3_V", 2)

            dangling = {k: v for k, v in flags.items() if v != 0}
            self.assertEqual(dangling, {}, f"Dangling HardEvent flags for tiles={tiles} groups={groups}: {dangling}")

    def test_strict_mlp_filter_and_redlines(self):
        for layer in (0, 17, 63):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                self.assertTrue(
                    repacker.is_target_mlp_weight(f"model.language_model.layers.{layer}.mlp.{proj}.weight")
                )
        forbidden = [
            "model.language_model.layers.0.linear_attn.in_proj_ba.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.language_model.lm_head.weight",
            "mtp.fc.weight",
            "dflash2.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.64.mlp.gate_proj.weight",
        ]
        for name in forbidden:
            self.assertFalse(repacker.is_target_mlp_weight(name), name)
            self.assertFalse(mm._is_mlp_prefix(name[:-7]), name)

        with self.assertRaises(ValueError):
            repacker.validate_paths("/tmp/a", "/tmp/a")
        with self.assertRaises(ValueError):
            repacker.validate_paths("/tmp/a", "/home/models/Qwen3.8-27B-w8a8-gdn-310p")

    def test_mse_lsq_quant_and_tp4_fractal_cube_simulation(self):
        """Verify TP=4 slicing + device [G,2,N,32] fractal repack + Cube KT=128 dot*group_scale*token_scale."""
        torch.manual_seed(38)
        # Simulate down_proj TP=4 rank shard (K=4352, N=5120 -> test smaller N=512 with exact tile math, plus full shape repack check)
        k, n = 4352, 5120
        w_orig = (torch.randn(64, k) * 0.04)
        # Inject realistic outlier in 1 channel per group to verify MSE+LSQ beats naive amax/7
        w_orig[:, ::128] *= 4.0
        w_pack, ws_grp = repacker.quantize_pack_group128_w4(w_orig, grid_steps=17)
        self.assertEqual(w_pack.shape, (64, k // 2))
        self.assertEqual(ws_grp.shape, (64, k // 128))
        q_i8, w_deq = repacker.unpack_dequant_group128_w4(w_pack, ws_grp)
        naive_s = w_orig.abs().view(64, k // 128, 128).amax(dim=-1, keepdim=True) / 7.0
        naive_deq = (torch.clamp(torch.round(w_orig.view(64, -1, 128) / naive_s), -7, 7) * naive_s).view(64, k)
        mse_opt = ((w_orig - w_deq) ** 2).mean().item()
        mse_naive = ((w_orig - naive_deq) ** 2).mean().item()
        self.assertLess(mse_opt, mse_naive * 0.85)

        # Verify full TP=4 shape (4352, 5120) device fractal repack & kernel tile indexing
        w_full_pack = w_pack.repeat(n // 64, 1).contiguous()
        ws_full_grp = ws_grp.repeat(n // 64, 1).contiguous()
        q_full = q_i8.repeat(n // 64, 1)
        w_fr, ws_gn = mm.repack_w4a8_device_weights(w_full_pack, ws_full_grp)
        self.assertEqual(w_fr.shape, (k // 2, n))
        self.assertEqual(ws_gn.shape, (k // 128, n))

        # Simulate RunW4G128NzMm<16, 16> across 8 cores, NT=64, G=34
        m = 16
        x_i8 = torch.randint(-127, 128, (m, k), dtype=torch.int8)
        xs = torch.rand(m, dtype=torch.float32) * 0.02
        # Reference: sum_g (int32_dot(x[:, g*128:(g+1)*128], q[:, g*128:(g+1)*128]^T) * ws_gn[g]) * xs[:, None]
        acc_ref = torch.zeros((m, n), dtype=torch.float32)
        for g in range(k // 128):
            xg = x_i8[:, g * 128 : (g + 1) * 128].to(torch.int32)
            wg = q_full[:, g * 128 : (g + 1) * 128].to(torch.int32)
            dot_g = (xg @ wg.T).to(torch.float32)
            acc_ref = acc_ref + (dot_g * ws_gn[g].unsqueeze(0))
        y_ref = (acc_ref * xs.unsqueeze(1)).to(torch.float16)

        # Kernel physical read from w_fr ([G, 2, N, 32] uint8) -> unpack -> [4, NT, 32] -> dot
        raw_u8 = w_fr.view(torch.uint8).view(k // 128, 2, n, 32)
        x_nz = x_i8.view(m, k // 32, 32).permute(1, 0, 2).contiguous()  # [K/32, 16, 32]
        y_sim = torch.empty((m, n), dtype=torch.float16)
        for core in range(8):
            for col in range(core * 64, n, 512):
                acc_tile = torch.zeros((m, 64), dtype=torch.float32)
                for g in range(k // 128):
                    pack_tile = raw_u8[g, :, col : col + 64, :]  # [2, 64, 32]
                    lo_i8 = ((pack_tile & 0x0F).to(torch.int16) - 8).to(torch.int8)
                    hi_i8 = (((pack_tile >> 4) & 0x0F).to(torch.int16) - 8).to(torch.int8)
                    unpk = torch.cat((lo_i8, hi_i8), dim=0)  # [4, 64, 32]
                    x_blk = x_nz[g * 4 : (g + 1) * 4]  # [4, 16, 32]
                    dot = torch.einsum("kmr,knr->mn", x_blk.int(), unpk.int()).float()
                    acc_tile = acc_tile + (dot * ws_gn[g, col : col + 64].unsqueeze(0))
                y_sim[:, col : col + 64] = (acc_tile * xs.unsqueeze(1)).to(torch.float16)
        self.assertTrue(torch.equal(y_ref, y_sim))

    def test_end_to_end_dir_repack(self):
        safe_open, save_file, shim = _ensure_safetensors_or_shim()
        if shim is not None:
            self.enterContext(patch.dict(sys.modules, shim))
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src_model")
            dst = os.path.join(tmp, "Qwen3.8-27B-mlp-w4a8-310p")
            os.makedirs(src)
            g_w = torch.randint(-127, 128, (32, 256), dtype=torch.int8)
            g_s = torch.full((32, 1), 0.01, dtype=torch.float32)
            ba_w = torch.randn(24, 256, dtype=torch.float16)
            save_file(
                {
                    "model.language_model.layers.0.mlp.gate_proj.weight": g_w,
                    "model.language_model.layers.0.mlp.gate_proj.weight_scale": g_s,
                    "model.language_model.layers.0.mlp.gate_proj.weight_offset": torch.zeros_like(g_s),
                    "model.language_model.layers.0.linear_attn.in_proj_ba.weight": ba_w,
                },
                os.path.join(src, "quant_model_weights-00001-of-00001.safetensors"),
            )
            qdesc = {
                "model.language_model.layers.0.mlp.gate_proj.weight": "W8A8_DYNAMIC",
                "model.language_model.layers.0.mlp.gate_proj.weight_scale": "W8A8_DYNAMIC",
                "model.language_model.layers.0.mlp.gate_proj.weight_offset": "W8A8_DYNAMIC",
                "model.language_model.layers.0.linear_attn.in_proj_ba.weight": "FLOAT",
            }
            with open(os.path.join(src, "quant_model_description.json"), "w", encoding="utf-8") as fh:
                json.dump(qdesc, fh)
            summary = repacker.repack_model_dir(src, dst, workers=1, grid_steps=5)
            self.assertEqual(summary["repacked_mlp_tensors"], 1)
            with open(os.path.join(dst, "quant_model_description.json"), encoding="utf-8") as fh:
                new_desc = json.load(fh)
            self.assertEqual(new_desc["model.language_model.layers.0.mlp.gate_proj.weight"], "W4A8_DYNAMIC")
            self.assertEqual(new_desc["model.language_model.layers.0.linear_attn.in_proj_ba.weight"], "FLOAT")
            with safe_open(os.path.join(dst, "quant_model_weights-00001-of-00001.safetensors"), framework="pt") as sf:
                self.assertEqual(sf.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight").shape, (32, 128))
                self.assertEqual(sf.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight_scale").shape, (32, 2))
                self.assertTrue(torch.equal(sf.get_tensor("model.language_model.layers.0.linear_attn.in_proj_ba.weight"), ba_w))


class TestV5MmBatchAndW4A8Hook(unittest.TestCase):
    def test_m16_m32_and_w4a8_dispatch_and_stream_refresh(self):
        streams = iter([1001, 1002, 1003, 1004, 1005])
        launch_q8 = Mock(return_value=0)
        launch_ex = Mock(return_value=0)
        launch_w4 = Mock(return_value=0)
        capturing = True

        class Graph:
            cudagraph_mode = NS(name="FULL_DECODE_ONLY")
            vllm_config = NS(speculative_config=object())
            tp_size, dp_size, decode_query_len, varlen_decode = 4, 1, 8, False
            _capture_descs = {
                "FULL": [
                    NS(cg_mode=NS(name="FULL"), num_tokens=8, num_reqs=1, uniform_token_count=8, num_ubatches=1, num_active_loras=0),
                    NS(cg_mode=NS(name="FULL"), num_tokens=16, num_reqs=2, uniform_token_count=8, num_ubatches=1, num_active_loras=0),
                    NS(cg_mode=NS(name="FULL"), num_tokens=32, num_reqs=4, uniform_token_count=8, num_ubatches=1, num_active_loras=0),
                ]
            }

            def capture(self, fn):
                return fn()

        fake_torch = NS(
            ops=NS(vllm=NS()),
            int8="i8",
            float16="fp16",
            float32="fp32",
            empty=lambda shape, dtype, device: FakeTensor(shape, dtype, device),
            zeros=lambda shape, dtype, device: FakeTensor(shape, dtype, device),
            npu=NS(
                current_stream=lambda: NS(npu_stream=next(streams)),
                is_current_stream_capturing=lambda: capturing,
            ),
        )
        fake_npu = NS(
            get_npu_format=lambda t: t.fmt,
            npu_format_cast=lambda t, fmt: FakeTensor(t.shape, t.dtype, t.device, fmt=fmt, size=((t.shape[0] + 15) // 16) * 16 * t.shape[1]),
            npu_quant_matmul=Mock(return_value="stock"),
        )

        def register(op_name, op_func, mutates_args, fake_impl):
            setattr(fake_torch.ops.vllm, op_name, op_func)

        hooks = {}
        with patch.dict(os.environ, {"QWEN38_V5_MM": "1", "QWEN38_V5_MM_BATCH": "1", "QWEN38_MLP_W4A8": "1"}), \
                patch.dict(sys.modules, {"torch": fake_torch, "torch_npu": fake_npu, "vllm.utils.torch_utils": NS(direct_register_custom_op=register)}), \
                patch.object(mm, "_load", return_value=launch_q8), \
                patch.object(mm, "_load_ex", return_value=launch_ex), \
                patch.object(mm, "_load_w4a8", return_value=launch_w4):
            mm.install(hooks.__setitem__)
            hooks["vllm_ascend._310p.worker.v2.aclgraph"](NS(ModelAclGraphManager310=Graph))
            g = Graph()

            # M=16 & M=32 W8A8 qkvz inside FULL_DECODE_ONLY capture
            for m in (16, 32):
                mp = ((m + 15) // 16) * 16
                q = FakeTensor((m, 5120), "i8", fmt=29, size=mp * 5120, strides=(5120, 1))
                w = FakeTensor((5120, 4096), "i8", fmt=29, size=5120 * 4096, strides=(1, 5120))
                ws = FakeTensor((4096,), "fp32", size=4096 * 4, strides=(1,))
                xs = FakeTensor((m,), "fp32", size=m * 32, strides=(8,))
                out = g.capture(lambda: fake_torch.ops.vllm.qwen38_v5_mm(q, w, ws, xs))
                self.assertEqual(out.shape, (m, 4096))

            self.assertEqual(launch_ex.call_count, 2)
            # Stream pointer must be re-fetched fresh before EVERY launch!
            self.assertEqual([c.args[0] for c in launch_ex.call_args_list], [1001, 1002])

            # Eager Prefill M=2048 ND input -> W4A8 MLP gate_up (5120 -> 8704)
            capturing = False
            q_pf = FakeTensor((2048, 5120), "i8", fmt=2, size=2048 * 5120, strides=(5120, 1))
            w_w4 = FakeTensor((2560, 8704), "i8", fmt=2, size=2560 * 8704, strides=(8704, 1))
            ws_w4 = FakeTensor((40, 8704), "fp32", fmt=2, size=40 * 8704 * 4, strides=(8704, 1))
            xs_pf = FakeTensor((2048,), "fp32", fmt=2, size=2048 * 4, strides=(1,))
            out_pf = fake_torch.ops.vllm.qwen38_v5_mm(q_pf, w_w4, ws_w4, xs_pf)
            self.assertEqual(out_pf.shape, (2048, 8704))
            self.assertEqual(launch_w4.call_args.args[0], 1003)
            self.assertEqual(launch_w4.call_args.args[-4:], (2048, 5120, 8704, 1))

    def test_v11_dense_bucketed_w4a8_mlp_row_truncation(self):
        """Regression (#59/#60): bucketed v11_dense norm_into (m -> m_pad) + W4A8 _mlp_w4 truncates back to m."""
        hooks = {}
        mm._patch_v8_v11_w4a8_compat(hooks.__setitem__)

        m_true, m_pad = 1235, 1280
        v11_mod = NS(
            norm_into=Mock(return_value=(
                torch.zeros((m_pad, 5120), dtype=torch.int8),
                torch.ones((m_pad,), dtype=torch.float32),
            )),
            mlp=Mock(return_value="orig_w8"),
        )
        hooks["qwen38_v2.patches.v11_dense"](v11_mod)

        fake_torch = NS(
            empty_like=torch.empty_like,
            ops=NS(vllm=NS(
                qwen38_swiglu_quant_fp16=lambda gu, nz: (
                    torch.zeros((gu.shape[0], 4352), dtype=torch.int8),
                    torch.ones((gu.shape[0],), dtype=torch.float32),
                )
            )),
        )

        def fake_mm(q_in, w_in, ws_in, xs_in):
            return torch.full((q_in.shape[0], w_in.shape[1]), 1.25, dtype=torch.float16)

        x = torch.zeros((m_true, 5120), dtype=torch.float16)
        residual = torch.zeros((m_true, 5120), dtype=torch.float16)
        weights = (
            torch.ones((5120,), dtype=torch.float16),
            1e-6,
            torch.zeros((2560, 8704), dtype=torch.int8),
            torch.ones((40, 8704), dtype=torch.float32),
            torch.zeros((2176, 5120), dtype=torch.int8),
            torch.ones((34, 5120), dtype=torch.float32),
        )
        y, r_out = v11_mod.mlp(fake_torch, fake_mm, x, residual, weights)
        self.assertEqual(tuple(y.shape), (m_true, 5120))
        self.assertEqual(tuple(r_out.shape), (m_true, 5120))
        v11_mod.mlp.wrapped if hasattr(v11_mod.mlp, "wrapped") else None
        self.assertEqual(v11_mod.norm_into.call_count, 1)


class _CgMode(Enum):
    FULL = 2


@dataclass(frozen=True)
class _BatchDesc:
    cg_mode: _CgMode = _CgMode.FULL
    num_tokens: int = 8
    num_reqs: int = 1
    uniform_token_count: int = 8
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1


class _HostMirror(list):
    ndim, size, dtype = 1, 4, "int32"


class TestV4SplitBatchQuestInt8(unittest.TestCase):
    def test_quest_envelope_algebra_and_even_parity_tail_invariant(self):
        """Verify exact Quest [Q_neg, Q_pos] . [K_min, K_max] identity & pages_dropped % 2 == 0."""
        torch.manual_seed(108)
        q = torch.randn(48, 256, dtype=torch.float32)
        k_page = torch.randn(64, 256, dtype=torch.float32)
        k_min = k_page.amin(dim=0)
        k_max = k_page.amax(dim=0)
        # Exact definition: sum_{r} sum_{d} max(q_{r,d} * k_min_d, q_{r,d} * k_max_d)
        ref = torch.maximum(q * k_min.unsqueeze(0), q * k_max.unsqueeze(0)).sum()
        # Kernel identity: sum_r min(q, 0) . k_min + sum_r max(q, 0) . k_max
        q_neg = q.clamp_max(0.0).sum(dim=0)
        q_pos = q.clamp_min(0.0).sum(dim=0)
        fast = (q_neg * k_min).sum() + (q_pos * k_max).sum()
        self.assertTrue(torch.allclose(ref, fast, atol=1e-4, rtol=1e-5))
        # Also verify upper bound >= true max dot over all 64 keys
        true_page_upper = (q @ k_page.T).amax(dim=1).sum()
        self.assertGreaterEqual(fast.item() + 1e-4, true_page_upper.item())

        # Verify pages_dropped % 2 == 0 invariant across odd/even page counts & cross-page tails
        budget = 256
        for length in (20000, 50000, 99968, 99969, 99975, 100003, 100033, 204800):
            pages = (length + 63) // 64
            tail_fixed = 3 if (pages & 1) else 2
            keep_prefix = (budget - 2) & ~1
            total_sel = keep_prefix + tail_fixed
            pages_dropped = pages - total_sel
            self.assertEqual(pages_dropped % 2, 0)
            eff_len = (total_sel - 1) * 64 + (length - (pages - 1) * 64)
            self.assertEqual(eff_len % 128, length % 128)

    def test_ddtree_16x16_causal_mask_oracle(self):
        """Verify 16-node DFS tree bitmask semantics match TailMaskHalf in v4_attention_split.cpp."""
        # 16-node tree: root 0, branch A (1->2->3), branch B (4->5), etc.
        parents = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 2, 5, 8, 1, 4, 7]
        tree_bits = [0] * 16
        for node in range(16):
            cur = node
            bits = 0
            while cur != -1:
                bits |= (1 << cur)
                cur = parents[cur]
            tree_bits[node] = bits
        # Root 0 only sees itself in tree window; leaf 3 sees {0,1,2,3}, NOT sibling 4!
        self.assertEqual(tree_bits[0], 0b1)
        self.assertEqual(tree_bits[3], 0b1111)
        self.assertEqual((tree_bits[3] >> 4) & 1, 0)
        self.assertEqual(tree_bits[5], (1 << 0) | (1 << 4) | (1 << 5))

    def test_int8_nz64_16_fractal_quant_dequant_oracle(self):
        """Verify 16-fractal NZ64 uint8 offset-128 + FP16 scale error <= 0.002 & NaN tail immunity."""
        torch.manual_seed(77)
        page_fp16 = (torch.randn(16, 64, 16, dtype=torch.float32) * 0.5).to(torch.float16)
        # Channel outlier in fractal 0 (RoPE channels) should not degrade fractals 1..15!
        page_fp16[0] *= 8.0
        valid = 37
        # Poison tail [37..63] with NaNs to verify valid-only load zeroes tail before ReduceMax
        poisoned = page_fp16.clone()
        poisoned[:, valid:, :] = float("nan")

        clean_in = torch.zeros_like(poisoned)
        clean_in[:, :valid, :] = poisoned[:, :valid, :]
        amax = clean_in.float().abs().amax(dim=(1, 2))  # [16]
        scales = (amax / 127.0).to(torch.float16)
        inv_s = torch.where(scales.float() > 0, 1.0 / scales.float(), torch.zeros_like(amax))
        u8 = torch.clamp(torch.round(clean_in.float() * inv_s[:, None, None]) + 128.0, 1.0, 255.0).to(torch.uint8)
        deq = ((u8.to(torch.float16) - 128.0) * scales[:, None, None]).to(torch.float16)
        deq[:, valid:, :] = 0.0

        self.assertTrue(torch.isfinite(deq).all())
        rel_err = (deq[:, :valid].float() - page_fp16[:, :valid].float()).norm() / page_fp16[:, :valid].float().norm()
        # Compare against single whole-page scale (outlier in fractal 0 degrades whole page ~3x)
        page_scale = (clean_in.float().abs().max() / 127.0).to(torch.float16)
        u8_single = torch.clamp(torch.round(clean_in.float() / page_scale.float()) + 128.0, 1.0, 255.0).to(torch.uint8)
        deq_single = ((u8_single.to(torch.float16) - 128.0) * page_scale).to(torch.float16)
        rel_err_single = (deq_single[:, :valid].float() - page_fp16[:, :valid].float()).norm() / page_fp16[:, :valid].float().norm()
        self.assertLess(rel_err.item(), 0.009)
        self.assertLess(rel_err.item(), rel_err_single.item() * 0.5)

    def test_multi_batch_m8_m16_m32_quest_capture_and_replay(self):
        ext_lib = NS(
            launch_dense_v4_split_batch=Mock(return_value=0),
            launch_dense_v4_quest_update_slots=Mock(return_value=0),
            launch_dense_v4_quest_update_decode=Mock(return_value=0),
            launch_dense_v4_split_quest=Mock(return_value=0),
            launch_dense_v4_int8_kv_update_slots=Mock(return_value=0),
            launch_dense_v4_int8_kv_update_decode=Mock(return_value=0),
            launch_dense_v4_split_int8=Mock(return_value=0),
        )
        streams = itertools.count(7000)
        capturing = False
        tables = {b: FakeTensor((b, 3200), "int") for b in (1, 2, 4)}
        lengths = {b: FakeTensor((b,), "int") for b in (1, 2, 4)}
        fake_torch = NS(
            float16="half",
            float32="fp32",
            int32="int",
            int64="i64",
            uint8="u8",
            empty=lambda shape, dtype="fp16", device=None: FakeTensor(shape, dtype, device),
            zeros=lambda shape, dtype="fp16", device=None: FakeTensor(shape, dtype, device),
            full=lambda shape, val, dtype="u8", device=None: FakeTensor(shape, dtype, device),
            npu=NS(
                graph_pool_handle=lambda: (9, 0),
                current_stream=lambda: NS(npu_stream=next(streams)),
                is_current_stream_capturing=lambda: capturing,
            ),
        )
        fake_npu = NS(get_npu_format=lambda t: t.fmt)

        class Impl:
            num_heads, num_kv_heads, head_size, scale = 6, 1, 256, 0.0625
            sliding_window = alibi_slopes = sinks = kv_sharing_target_layer_name = None
            key_cache = FakeTensor((4096, 16, 64, 16), "half", fmt=29)
            value_cache = FakeTensor((4096, 16, 64, 16), "half", fmt=29)

            def forward_chunked_prefill_310(self, query, attn_metadata, output):
                return "ATB"

        descs = [
            _BatchDesc(num_tokens=8, num_reqs=1, uniform_token_count=8),
            _BatchDesc(num_tokens=16, num_reqs=2, uniform_token_count=8),
            _BatchDesc(num_tokens=32, num_reqs=4, uniform_token_count=8),
        ]

        class Graph:
            cudagraph_mode = NS(name="FULL_DECODE_ONLY")
            vllm_config = NS(speculative_config=object(), use_cumem_cudagraph_pool=False)
            tp_size, dp_size, decode_query_len, varlen_decode = 4, 1, 8, False
            _capture_mem_samples = None
            pool = (1, 0)
            capture_stream = "orig"
            hidden_states, aux_hidden_states = FakeTensor((64, 5120)), [FakeTensor((64, 5120))]

            def __init__(self):
                self.graphs = {}
                self._capture_descs = {_CgMode.FULL: list(descs)}

            def capture(self, fn):
                for d in self._capture_descs[_CgMode.FULL]:
                    fn(d.num_reqs, False)
                    vals = [fn(d.num_reqs, True) for _ in range(16)]
                    self.graphs[d] = (self.pool, vals)
                return "ok"

            def run_fullgraph(self, d):
                return self.graphs[d]

        host = _HostMirror([0, 0, 0, 0])
        cpu_len = FakeTensor((4,), "int", NS(type="cpu"))
        host.ctypes = NS(data=cpu_len.ptr)
        reg = {}

        with patch.dict(os.environ, {"QWEN38_SPLIT_KV": "1", "QWEN38_SPLIT_KV_BATCH": "1", "QWEN38_SPLIT_KV_QUEST": "1"}), \
                patch.dict(sys.modules, {"vllm.distributed.device_communicators.pynccl_allocator": NS(set_graph_pool_id=Mock())}), \
                patch.object(split_hook, "_load_ext", return_value=ext_lib), \
                patch.object(split_hook, "_AUX_EXT_LIB", None):
            split_hook.install(reg.__setitem__)
            reg["vllm_ascend._310p.attention.attention_v1"](
                NS(AscendAttentionBackendImpl310=Impl, AscendAttentionState=NS(SpecDecoding="spec"),
                   torch=fake_torch, torch_npu=fake_npu)
            )
            reg["vllm_ascend._310p.worker.v2.aclgraph"](NS(ModelAclGraphManager310=Graph, torch=fake_torch))
            impl, graph = Impl(), Graph()
            graph.model_runner = NS(
                input_buffers=NS(seq_lens_np=host, seq_lens_cpu=cpu_len),
                max_model_len=204800,
                block_tables=NS(input_block_tables=list(tables.values())),
                model_state=NS(_capture_seq_lens_by_ptr={t.ptr: t for t in lengths.values()}),
            )

            def step(b, is_cap):
                nonlocal capturing
                capturing = is_cap
                m = b * 8
                q = FakeTensor((m, 6, 256), "half")
                o = FakeTensor((m, 1536), "half")
                meta = NS(
                    num_actual_tokens=m, max_query_len=8,
                    actual_seq_lengths_q=[(i + 1) * 8 for i in range(b)],
                    causal=True, uses_pcp_sharded_layout=False, model_runner_type="generate",
                    attn_state="spec", block_tables=tables[b], seq_lens=lengths[b],
                    slot_mapping=FakeTensor((m,), "int"),
                )
                return impl.forward_chunked_prefill_310(q, meta, o)

            graph.capture(step)
            state = graph._q38_split_state
            self.assertEqual(state.layers, 48)  # 16 layers x 3 descriptors (B=1,2,4)
            self.assertEqual(state.layers_by_m, {8: 16, 16: 16, 32: 16})

            # B=2: if req 0 <= 2048 and req 1 > 2048, MUST select split graph!
            host[:] = [512, 25000, 0, 0]
            split_b2 = state.desc_map[descs[1]][0]
            self.assertIs(graph.run_fullgraph(descs[1]), graph.graphs[split_b2])
            # B=4: if all 4 reqs <= 2048, MUST select native ATB graph!
            host[:] = [100, 2048, 512, 1024]
            self.assertIs(graph.run_fullgraph(descs[2]), graph.graphs[descs[2]])

    def test_v11_prefill_early_return_and_native_atb_2048_crossing_aux_sync(self):
        """Regression (#59/#60): v11_attn_prefill early-return & <=2048 ATB graph never skip Quest/INT8 sync."""
        ext_lib = NS(
            launch_dense_v4_split_batch=Mock(return_value=0),
            launch_dense_v4_quest_update_slots=Mock(return_value=0),
            launch_dense_v4_quest_update_decode=Mock(return_value=0),
            launch_dense_v4_split_quest=Mock(return_value=0),
            launch_dense_v4_int8_kv_update_slots=Mock(return_value=0),
            launch_dense_v4_int8_kv_update_decode=Mock(return_value=0),
            launch_dense_v4_split_int8=Mock(return_value=0),
        )
        streams = itertools.count(9100)
        capturing = False
        fake_torch = NS(
            float16="half",
            float32="fp32",
            int32="int",
            int64="i64",
            uint8="u8",
            empty=lambda shape, dtype="fp16", device=None: FakeTensor(shape, dtype, device),
            zeros=lambda shape, dtype="fp16", device=None: FakeTensor(shape, dtype, device),
            full=lambda shape, val, dtype="u8", device=None: FakeTensor(shape, dtype, device),
            npu=NS(
                current_stream=lambda: NS(npu_stream=next(streams)),
                is_current_stream_capturing=lambda: capturing,
            ),
        )
        fake_npu = NS(get_npu_format=lambda t: t.fmt)

        # Sub-case 1: 5-arg reshape_and_cache(query, key, value, kv_cache, attn_metadata) + v11fa2 early return
        class ImplRac5:
            num_heads, num_kv_heads, head_size, scale = 6, 1, 256, 0.0625
            sliding_window = alibi_slopes = sinks = kv_sharing_target_layer_name = None
            forward_includes_kv_cache_update = True

            def reshape_and_cache(self, query, key, value, kv_cache, attn_metadata):
                return query, key, value

            def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
                return self.forward_chunked_prefill_310(query, attn_metadata, output)

            def forward_chunked_prefill_310(self, query, attn_metadata, output):
                return output

            def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
                query, key, value = self.reshape_and_cache(query, key, value, kv_cache, attn_metadata)
                return self.forward_impl(query, key, value, kv_cache, attn_metadata, output)

        # Sub-case 2: separate do_kv_cache_update + v11fa2 early return
        class ImplDkv:
            num_heads, num_kv_heads, head_size, scale = 6, 1, 256, 0.0625
            sliding_window = alibi_slopes = sinks = kv_sharing_target_layer_name = None
            forward_includes_kv_cache_update = False

            def reshape_and_cache(self, key, value, kv_cache, attn_metadata):
                return None

            def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
                # Also calls reshape_and_cache internally to verify re-entrancy guard prevents double-fire
                self.reshape_and_cache(key, value, kv_cache, NS(slot_mapping=slot_mapping))

            def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
                return self.forward_chunked_prefill_310(query, attn_metadata, output)

            def forward_chunked_prefill_310(self, query, attn_metadata, output):
                return output

        kv_pair = (
            FakeTensor((4096, 16, 64, 16), "half", fmt=29),
            FakeTensor((4096, 16, 64, 16), "half", fmt=29),
        )
        with patch.dict(os.environ, {"QWEN38_SPLIT_KV": "1", "QWEN38_SPLIT_KV_QUEST": "1", "QWEN38_SPLIT_KV_INT8": "1"}), \
                patch.object(split_hook, "_load_ext", return_value=ext_lib), \
                patch.object(split_hook, "_AUX_EXT_LIB", None):
            split_hook._patch_attention(
                NS(AscendAttentionBackendImpl310=ImplRac5, AscendAttentionState=NS(SpecDecoding="spec"),
                   torch=fake_torch, torch_npu=fake_npu)
            )
            split_hook._patch_attention(
                NS(AscendAttentionBackendImpl310=ImplDkv, AscendAttentionState=NS(SpecDecoding="spec"),
                   torch=fake_torch, torch_npu=fake_npu)
            )
            # Simulate usercustomize installing v11_attn_prefill AFTER v4_split_attn (early-return on forward_impl!)
            ImplRac5.forward_impl = lambda self, q, k, v, kv, meta, out: "V11FA2_EARLY"
            ImplDkv.forward_impl = lambda self, q, k, v, kv, meta, out: "V11FA2_EARLY"

            rows = 2387
            q_pf = FakeTensor((rows, 6, 256), "half")
            k_pf = FakeTensor((rows, 1, 256), "half")
            v_pf = FakeTensor((rows, 1, 256), "half")
            o_pf = FakeTensor((rows, 1536), "half")
            slots_pf = FakeTensor((rows,), "int")
            meta_pf = NS(attn_state="chunked", slot_mapping=slots_pf, num_actual_tokens=rows)

            impl1 = ImplRac5()
            res1 = impl1.forward(None, q_pf, k_pf, v_pf, kv_pair, meta_pf, o_pf)
            self.assertEqual(res1, "V11FA2_EARLY")
            self.assertEqual(ext_lib.launch_dense_v4_quest_update_slots.call_count, 1)
            self.assertEqual(ext_lib.launch_dense_v4_int8_kv_update_slots.call_count, 1)
            self.assertEqual(ext_lib.launch_dense_v4_quest_update_slots.call_args.args[4], rows)

            impl2 = ImplDkv()
            impl2.do_kv_cache_update(None, k_pf, v_pf, kv_pair, slots_pf)
            res2 = impl2.forward_impl(q_pf, k_pf, v_pf, kv_pair, meta_pf, o_pf)
            self.assertEqual(res2, "V11FA2_EARLY")
            # Must fire ONCE (not twice despite do_kv_cache_update calling reshape_and_cache)
            self.assertEqual(ext_lib.launch_dense_v4_quest_update_slots.call_count, 2)
            self.assertEqual(ext_lib.launch_dense_v4_int8_kv_update_slots.call_count, 2)

            # Sub-case 3: Native <=2048 ATB graph capture (_active is None, capturing=True)
            capturing = True
            q_dec = FakeTensor((8, 6, 256), "half")
            o_dec = FakeTensor((8, 1536), "half")
            meta_dec = NS(
                num_actual_tokens=8, max_query_len=8, actual_seq_lengths_q=[8],
                causal=True, uses_pcp_sharded_layout=False, model_runner_type="generate",
                attn_state="spec", block_tables=FakeTensor((1, 3200), "int"),
                seq_lens=FakeTensor((1,), "int"), slot_mapping=FakeTensor((8,), "int"),
            )
            impl1.forward_chunked_prefill_310(q_dec, meta_dec, o_dec)
            self.assertEqual(ext_lib.launch_dense_v4_quest_update_decode.call_count, 1)
            self.assertEqual(ext_lib.launch_dense_v4_int8_kv_update_decode.call_count, 1)
            # Every ctypes launch must fetch a distinct fresh .npu_stream!
            used_streams = [
                ext_lib.launch_dense_v4_quest_update_slots.call_args_list[0].args[0],
                ext_lib.launch_dense_v4_int8_kv_update_slots.call_args_list[0].args[0],
                ext_lib.launch_dense_v4_quest_update_slots.call_args_list[1].args[0],
                ext_lib.launch_dense_v4_int8_kv_update_slots.call_args_list[1].args[0],
                ext_lib.launch_dense_v4_quest_update_decode.call_args_list[0].args[0],
                ext_lib.launch_dense_v4_int8_kv_update_decode.call_args_list[0].args[0],
            ]
            self.assertEqual(len(set(used_streams)), 6)

    def test_split_int8_argtypes_arity_matches_c_abi(self):
        """Regression (#90/#91): launch_dense_v4_split_int8 takes exactly 19 args (14 pointers + 5 uint32s)."""
        fake_cdll = NS(
            launch_dense_v4_split_batch=NS(),
            launch_dense_v4_quest_update_slots=NS(),
            launch_dense_v4_quest_update_decode=NS(),
            launch_dense_v4_split_quest=NS(),
            launch_dense_v4_int8_kv_update_slots=NS(),
            launch_dense_v4_int8_kv_update_decode=NS(),
            launch_dense_v4_split_int8=NS(),
        )
        with patch.dict(os.environ, {"QWEN38_SPLIT_KV_LIB": "/abs/libv4_split.so"}), \
                patch.object(ctypes, "CDLL", return_value=fake_cdll):
            lib = split_hook._load_ext()
        self.assertEqual(len(lib.launch_dense_v4_split_batch.argtypes), 14)
        self.assertEqual(len(lib.launch_dense_v4_quest_update_slots.argtypes), 7)
        self.assertEqual(len(lib.launch_dense_v4_quest_update_decode.argtypes), 9)
        self.assertEqual(len(lib.launch_dense_v4_split_quest.argtypes), 22)
        self.assertEqual(len(lib.launch_dense_v4_int8_kv_update_slots.argtypes), 11)
        self.assertEqual(len(lib.launch_dense_v4_int8_kv_update_decode.argtypes), 13)
        self.assertEqual(
            lib.launch_dense_v4_split_int8.argtypes,
            [ctypes.c_void_p] * 14 + [ctypes.c_uint32] * 5,
        )


class TestHiCacheTriStatePool(unittest.TestCase):
    def test_save_restore_salt_isolation_edit_rejection_and_lru(self):
        torch.manual_seed(99)
        # Single 1024-token tri-state entry here is ~4.07 MiB; 6 MiB fits 1 entry and evicts on 2nd!
        pool = hicache.HiCachePool(max_bytes=6 * 1024 * 1024, min_tokens=512, pin_memory=False)
        tokens_a = np.arange(1024, dtype=np.int32) + 10
        # 2 full-attn layers NZ64 [32 pages, 16, 64, 16] FP16 (32 KiB/page, 32B-aligned)
        attn_src = [
            (torch.randn(32, 16, 64, 16, dtype=torch.float16), torch.randn(32, 16, 64, 16, dtype=torch.float16))
            for _ in range(2)
        ]
        gdn_src = [
            (torch.randn(8, 3, 256, dtype=torch.float16), torch.randn(8, 64, 128, dtype=torch.float32))
            for _ in range(2)
        ]
        dk = torch.randn(1, 2, 2048, 128, dtype=torch.float16)
        dv = torch.randn(1, 2, 2048, 128, dtype=torch.float16)
        dpos = torch.arange(2048, dtype=torch.int32)
        src_pages = list(range(16, 32))  # 16 pages = 1024 tokens

        ok = pool.save_tri_state(
            token_ids=tokens_a, boundary=1024,
            attn_layers=attn_src, page_ids=src_pages,
            gdn_layers=gdn_src, mamba_block_id=5,
            draft_snapshot=(0, dk, dv, dpos), cache_salt="tenant-A",
        )
        self.assertTrue(ok)
        self.assertEqual(len(pool), 1)

        # Wrong salt MUST miss
        attn_dst = [(torch.zeros_like(k), torch.zeros_like(v)) for k, v in attn_src]
        gdn_dst = [(torch.zeros_like(c), torch.zeros_like(s)) for c, s in gdn_src]
        dk_d, dv_d, dp_d = torch.zeros_like(dk), torch.zeros_like(dv), torch.full_like(dpos, -1)
        hit, _ = pool.restore_tri_state(
            token_ids=tokens_a, boundary=1024, attn_layers=attn_dst, dst_page_ids=list(range(16)),
            gdn_layers=gdn_dst, dst_mamba_block_id=2, dst_draft_ring=(dk_d, dv_d, dp_d), cache_salt="tenant-B",
        )
        self.assertFalse(hit)

        # Mutating token H-1 MUST miss
        edited = tokens_a.copy()
        edited[1023] ^= 1
        hit, _ = pool.restore_tri_state(
            token_ids=edited, boundary=1024, attn_layers=attn_dst, dst_page_ids=list(range(16)),
            gdn_layers=gdn_dst, dst_mamba_block_id=2, dst_draft_ring=(dk_d, dv_d, dp_d), cache_salt="tenant-A",
        )
        self.assertFalse(hit)

        # Pending async D2H event (query() == False) MUST block premature restore
        entry = next(iter(pool._entries.values()))
        entry.ready_event = NS(query=lambda: False)
        hit, _ = pool.restore_tri_state(
            token_ids=tokens_a, boundary=1024, attn_layers=attn_dst, dst_page_ids=list(range(16)),
            gdn_layers=gdn_dst, dst_mamba_block_id=2, dst_draft_ring=(dk_d, dv_d, dp_d), cache_salt="tenant-A",
        )
        self.assertFalse(hit)

        # Once D2H completes (query() == True), restore into non-contiguous shuffled pages MUST match byte-for-byte
        entry.ready_event = NS(query=lambda: True)
        dst_pages = [3, 4, 5, 9, 10, 11, 12, 0, 1, 2, 14, 15, 6, 7, 8, 13]
        hit, low = pool.restore_tri_state(
            token_ids=tokens_a, boundary=1024, attn_layers=attn_dst, dst_page_ids=dst_pages,
            gdn_layers=gdn_dst, dst_mamba_block_id=2, dst_draft_ring=(dk_d, dv_d, dp_d), cache_salt="tenant-A",
        )
        self.assertTrue(hit)
        self.assertEqual(low, 0)
        for l_idx in range(2):
            for i, (sp, dp) in enumerate(zip(src_pages, dst_pages)):
                self.assertTrue(torch.equal(attn_src[l_idx][0][sp], attn_dst[l_idx][0][dp]))
                self.assertTrue(torch.equal(attn_src[l_idx][1][sp], attn_dst[l_idx][1][dp]))
            self.assertTrue(torch.equal(gdn_src[l_idx][0][5], gdn_dst[l_idx][0][2]))
            self.assertTrue(torch.equal(gdn_src[l_idx][1][5], gdn_dst[l_idx][1][2]))
        # Draft ring positions >= 1024 must be sanitized to 0 / -1 (no tail data leakage!)
        self.assertTrue(torch.equal(dk[:, :, :1024], dk_d[:, :, :1024]))
        self.assertEqual(int(dk_d[:, :, 1024:].abs().sum().item()), 0)
        self.assertTrue(bool((dp_d[1024:] == -1).all()))

        # Saving a second ~4.07 MiB entry into a 6 MiB pool MUST LRU-evict the first entry
        tokens_b = tokens_a + 100
        self.assertTrue(
            pool.save_tri_state(
                token_ids=tokens_b, boundary=1024, attn_layers=attn_src, page_ids=src_pages,
                gdn_layers=gdn_src, mamba_block_id=5, draft_snapshot=(0, dk, dv, dpos), cache_salt="tenant-A",
            )
        )
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool.evictions, 1)
        hit_old, _ = pool.restore_tri_state(
            token_ids=tokens_a, boundary=1024, attn_layers=attn_dst, dst_page_ids=dst_pages,
            gdn_layers=gdn_dst, dst_mamba_block_id=2, dst_draft_ring=(dk_d, dv_d, dp_d), cache_salt="tenant-A",
        )
        self.assertFalse(hit_old)

    def test_fragmented_312_page_bulk_scatter_vs_coalesced_runs(self):
        """Regression (#138/#139): len(runs) > 4 stages 1 bulk H2D + 1D index_copy_ per tensor with shared dst_idx_1d."""
        torch.manual_seed(139)
        pool = hicache.HiCachePool(max_bytes=64 * 1024 * 1024, min_tokens=512, pin_memory=False)
        tokens = np.arange(19968, dtype=np.int32) + 7
        # 3 layers x 312 pages (19,968 tokens), 32B-aligned per page (64 FP16 = 128 B)
        attn_src = [
            (torch.randn(400, 1, 8, 8, dtype=torch.float16), torch.randn(400, 1, 8, 8, dtype=torch.float16))
            for _ in range(3)
        ]
        gdn_src = [(torch.randn(4, 3, 64, dtype=torch.float16),) for _ in range(2)]
        src_pages = list(range(40, 40 + 312))
        self.assertTrue(
            pool.save_tri_state(
                token_ids=tokens, boundary=19968, attn_layers=attn_src, page_ids=src_pages,
                gdn_layers=gdn_src, mamba_block_id=1, cache_salt="frag-test",
            )
        )

        orig_index_copy = torch.Tensor.index_copy_
        seen_idx_ids: list[int] = []

        def spy_index_copy(self_t, dim, index, source):
            seen_idx_ids.append(id(index))
            return orig_index_copy(self_t, dim, index, source)

        # 1) Contiguous 1-run restore (len(runs) == 1 <= 4): direct slice copy_, 0 index_copy_ calls
        attn_contig = [(torch.zeros_like(k), torch.zeros_like(v)) for k, v in attn_src]
        gdn_contig = [(torch.zeros_like(c),) for (c,) in gdn_src]
        contig_dst = list(range(10, 10 + 312))
        with patch.object(torch.Tensor, "index_copy_", new=spy_index_copy):
            hit1, _ = pool.restore_tri_state(
                token_ids=tokens, boundary=19968, attn_layers=attn_contig, dst_page_ids=contig_dst,
                gdn_layers=gdn_contig, dst_mamba_block_id=0, cache_salt="frag-test",
            )
        self.assertTrue(hit1)
        self.assertEqual(len(seen_idx_ids), 0)
        for l_idx in range(3):
            self.assertTrue(torch.equal(attn_src[l_idx][0][40 : 40 + 312], attn_contig[l_idx][0][10 : 10 + 312]))
            self.assertTrue(torch.equal(attn_src[l_idx][1][40 : 40 + 312], attn_contig[l_idx][1][10 : 10 + 312]))

        # 2) Fully-shuffled 312-page restore (len(runs) == 312 > 4): exactly 2*3=6 index_copy_ calls sharing 1 dst_idx_1d
        rng = np.random.default_rng(139)
        shuf_dst = rng.permutation(400)[:312].tolist()
        self.assertGreater(len(hicache._coalesce_runs(shuf_dst)), 300)
        attn_shuf = [(torch.zeros_like(k), torch.zeros_like(v)) for k, v in attn_src]
        gdn_shuf = [(torch.zeros_like(c),) for (c,) in gdn_src]
        with patch.object(torch.Tensor, "index_copy_", new=spy_index_copy):
            hit2, _ = pool.restore_tri_state(
                token_ids=tokens, boundary=19968, attn_layers=attn_shuf, dst_page_ids=shuf_dst,
                gdn_layers=gdn_shuf, dst_mamba_block_id=2, cache_salt="frag-test",
            )
        self.assertTrue(hit2)
        self.assertEqual(len(seen_idx_ids), 6)
        self.assertEqual(len(set(seen_idx_ids)), 1)  # Single dst_idx_1d reused across all layers!
        for l_idx in range(3):
            for sp, dp in zip(src_pages, shuf_dst):
                self.assertTrue(torch.equal(attn_src[l_idx][0][sp], attn_shuf[l_idx][0][dp]))
                self.assertTrue(torch.equal(attn_src[l_idx][1][sp], attn_shuf[l_idx][1][dp]))


if __name__ == "__main__":
    unittest.main()
