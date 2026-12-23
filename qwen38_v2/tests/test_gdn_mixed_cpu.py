# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the mixed-batch 310P recurrent dispatch; no NPU required."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from qwen38_v2.patches import gdn_ascendc_27b as gdn


@pytest.fixture
def mixed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gdn, "torch", torch)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    attention = ModuleType("attention")
    original = Mock()
    attention.npu_recurrent_gated_delta_rule_310 = original
    stock = SimpleNamespace(
        npu_recurrent_gated_delta_rule_310=original,
        l2norm_310p=Mock(side_effect=lambda x: x),
        _EXTRA_CTX=SimpleNamespace(capturing=False),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend._310p.ops.fla", SimpleNamespace(gdn_310=stock))
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", SimpleNamespace(enable_sp=lambda: False))
    gdn._patch_ragged_spec_recurrent(attention)
    wrapped = attention.npu_recurrent_gated_delta_rule_310
    gdn._patch_ragged_spec_recurrent(attention)
    assert attention.npu_recurrent_gated_delta_rule_310 is wrapped
    assert stock.npu_recurrent_gated_delta_rule_310 is original
    return wrapped, stock


def inputs():
    # Width 8 with a larger physical stride; the second request is padded.
    return dict(
        q=torch.empty(1, 8, 4, 128, dtype=torch.float16),
        k=torch.empty(1, 8, 4, 128, dtype=torch.float16),
        v=torch.empty(1, 8, 12, 128, dtype=torch.float16),
        g=torch.zeros(1, 8, 12), beta=torch.zeros(1, 8, 12),
        state=torch.empty(30, 12, 128, 128, dtype=torch.float16),
        cu_seqlens=torch.tensor([0, 3, 3, 8]),
        ssm_state_indices=torch.arange(30).reshape(3, 10)[:, :8],
        num_accepted_tokens=torch.tensor([6, 0, 2]),
    )


def test_previous_acceptance_can_exceed_next_query(mixed, monkeypatch: pytest.MonkeyPatch) -> None:
    wrapped, stock = mixed
    args = inputs()

    def verify(q, k, v, g, beta, state, cu, slots, *, num_accepted_tokens):
        assert state is args['state']
        assert q.shape == k.shape == (8, 4, 128)
        assert v.shape == (8, 12, 128)
        assert g.dtype == torch.float32 and beta.dtype == torch.float16
        assert cu.tolist() == [0, 3, 3, 8]
        assert slots.shape == (3, 8)
        assert num_accepted_tokens.tolist() == [6, 0, 2]
        assert slots[0, 5].item() == 5 and slots[2, 1].item() == 21
        return v

    monkeypatch.setattr(gdn, 'gdn_recurrent_decode_ascendc', verify)
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.Tensor, 'device', SimpleNamespace(type='npu', index=0))
        out = wrapped(**args)
    assert out.shape == args['v'].shape and out.data_ptr() == args['v'].data_ptr()
    assert stock.l2norm_310p.call_count == 2
    stock.npu_recurrent_gated_delta_rule_310.assert_not_called()


@pytest.mark.parametrize('case', ['decode', 'uniform', 'capture', 'noncontiguous', 'cpu', 'wrong_device', 'short_acc', 'bad_offsets'])
def test_preserve_stock_paths(mixed, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    wrapped, stock = mixed
    args = inputs()
    if case == 'decode':
        args['num_accepted_tokens'] = None
    elif case == 'uniform':
        args['cu_seqlens'] = torch.tensor([0, 8])
        args['ssm_state_indices'] = args['ssm_state_indices'][:1]
        args['num_accepted_tokens'] = args['num_accepted_tokens'][:1]
    elif case == 'capture':
        stock._EXTRA_CTX.capturing = True
    elif case == 'noncontiguous':
        args['state'] = args['state'].transpose(-1, -2)
    elif case == 'short_acc':
        args['num_accepted_tokens'] = args['num_accepted_tokens'][:2]
    elif case == 'bad_offsets':
        args['cu_seqlens'] = args['cu_seqlens'].unsqueeze(1)
    if case != 'cpu':
        device = SimpleNamespace(type='npu', index=1 if case == 'wrong_device' else 0)
        monkeypatch.setattr(torch.Tensor, 'device', device)
    result = wrapped(**args)
    assert result is stock.npu_recurrent_gated_delta_rule_310.return_value
    stock.npu_recurrent_gated_delta_rule_310.assert_called_once()
    stock.l2norm_310p.assert_not_called()
