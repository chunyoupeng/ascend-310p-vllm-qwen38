# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the optional MRV2/310P text MRoPE admission path."""

import os
import sys
import unittest
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from qwen38_v2.patches import dense_attn_ascendc_27b as dense


class _Staged:
    uva_instead_of_gpu = True

    def __init__(self, capacity):
        self.cpu = torch.full((9, capacity), -1, dtype=torch.int32)
        self.np = self.cpu.numpy()
        self._dirty_indices = {1}
        self.calls = 0

    def stage_write(self, index, start, values):
        self.calls += 1
        if values:
            self.np[index, start:start + len(values)] = list(values)
            self._dirty_indices.add(index)


class _State:
    num_dims = 3

    def __init__(self, capacity=20481):
        self.prefill_positions = _Staged(capacity)
        self.prefill_delta = SimpleNamespace(np=np.zeros(3, dtype=np.int32))

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features):
        pos, delta = model.get_mrope_input_positions(prefill_token_ids, mm_features)
        self.prefill_delta.np[req_idx] = delta
        for dim in range(self.num_dims):
            self.prefill_positions.stage_write(self.num_dims * req_idx + dim, 0, pos[dim].tolist())


class MRoPEStageTest(unittest.TestCase):
    def setUp(self):
        class State(_State):
            pass

        mod = SimpleNamespace(Ascend310PRopeState=State)
        dense._patch_mrope_bulk_stage(mod)
        wrapped = State.init_prefill_positions
        dense._patch_mrope_bulk_stage(mod)
        self.assertIs(wrapped, State.init_prefill_positions)
        self.fast, self.ref = State(), _State()

    def check_stage(self, pos, *, features=(), uses_bulk=True):
        tokens = [1] * pos.shape[1]
        model = Mock()
        model.get_mrope_input_positions.return_value = pos, -7
        self.ref.init_prefill_positions(1, model, tokens, features)
        model.reset_mock()
        staged = self.fast.prefill_positions
        calls = staged.calls
        self.fast.init_prefill_positions(1, model, tokens, features)
        model.get_mrope_input_positions.assert_called_once_with(tokens, features)
        self.assertEqual(staged.calls - calls, 0 if uses_bulk else 3)
        self.assertEqual(staged._dirty_indices, self.ref.prefill_positions._dirty_indices)
        np.testing.assert_array_equal(staged.np, self.ref.prefill_positions.np)
        np.testing.assert_array_equal(self.fast.prefill_delta.np, self.ref.prefill_delta.np)

    def test_expanded_text_and_shorter_slot_reuse(self):
        self.check_stage(torch.arange(20480).expand(3, -1))
        self.check_stage(torch.arange(51, dtype=torch.int32).reshape(17, 3).T)

    def test_fallbacks(self):
        self.check_stage(torch.arange(6).reshape(3, 2), features=[object()], uses_bulk=False)
        self.check_stage(torch.zeros(3, 0), uses_bulk=False)
        self.check_stage(torch.ones(3, 7), uses_bulk=False)
        self.fast.prefill_positions.uva_instead_of_gpu = False
        self.check_stage(torch.arange(30).reshape(3, 10), uses_bulk=False)

    def test_opt_in_lazy_hook(self):
        flags = {"QWEN38_DENSE_ATTN_ASCENDC": "1", "QWEN38_SHM_HCCL_27B_AUTO_ENV": "0"}
        with (
            patch.object(dense, "_INSTALLED_HOOKS", False),
            patch.object(dense, "_on_module_imported") as hook,
            patch.dict(os.environ, flags),
        ):
            os.environ.pop("QWEN38_MROPE_BULK_STAGE", None)
            dense.install_dense_attn_ascendc_27b_patches()
            self.assertFalse(any(call.args[1] is dense._patch_mrope_bulk_stage for call in hook.call_args_list))
            dense._INSTALLED_HOOKS = False
            os.environ["QWEN38_MROPE_BULK_STAGE"] = "1"
            dense.install_dense_attn_ascendc_27b_patches()
            hook.assert_any_call("vllm_ascend._310p.worker.v2.rope", dense._patch_mrope_bulk_stage)


def _bench():
    """Synthetic CPU-only staging cost, excluding model position generation and H2D."""
    torch.set_num_threads(1)

    class State(_State):
        pass

    dense._patch_mrope_bulk_stage(SimpleNamespace(Ascend310PRopeState=State))
    ref, fast = _State(204800), State(204800)
    for length in (2048, 20480, 102400, 204800):
        tokens = [1] * length
        positions = torch.arange(length).repeat(3, 1)
        model = SimpleNamespace(get_mrope_input_positions=lambda ids, mm: (positions, 0))
        elapsed = {ref: [], fast: []}
        for i in range(10):
            for state in ((ref, fast) if i % 2 else (fast, ref)):
                start = perf_counter_ns()
                state.init_prefill_positions(1, model, tokens, [])
                elapsed[state].append((perf_counter_ns() - start) / 1e6)
        np.testing.assert_array_equal(ref.prefill_positions.np, fast.prefill_positions.np)
        print(f"tokens={length} CPU stage p50 (ms): {median(elapsed[ref][1:]):.3f} -> {median(elapsed[fast][1:]):.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        _bench()
    else:
        unittest.main()
