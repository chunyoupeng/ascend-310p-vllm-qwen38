"""Optimized Ascend 310P LayerNorm / GemmaRMSNorm / RMSNormGated ops.

Eliminates 161 redundant NPU scalar-add kernel launches per Qwen3.5/Qwen3.8 decode step:
- Precomputes `1.0 + self.weight` once after weight loading into `_weight_plus_one`
  (removing 161 per-step scalar-add kernels across 64 layers + final norm + q/k norms).
- Keeps `x + residual` + `npu_rms_norm` separate on AscendGemmaRMSNorm310 because
  `torch_npu.npu_add_rms_norm` silently zeros outputs on `[8, 5120]` FP16 on 310P.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torch_npu
from vllm.model_executor.layers.layernorm import RMSNormGated

from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, AscendRMSNorm


def prepare_gemma_rmsnorm_weights_310p(model: torch.nn.Module) -> int:
    """Precompute `1.0 + weight` buffers on all AscendGemmaRMSNorm310 modules after weight load."""
    count = 0
    for module in model.modules():
        if isinstance(module, AscendGemmaRMSNorm310):
            w = module.weight.data
            w1 = (w.to(torch.float32) + 1.0).to(w.dtype).contiguous()
            module.register_buffer("_weight_plus_one", w1, persistent=False)
            count += 1
    return count


class AscendRMSNorm310(AscendRMSNorm):
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            x, _, residual = torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            if self.bias is not None:
                x.add_(self.bias)
            return x, residual

        x, _ = torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
        if self.bias is not None:
            x.add_(self.bias)
        return x


class AscendGemmaRMSNorm310(AscendGemmaRMSNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("_weight_plus_one", None, persistent=False)

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        w1 = self._weight_plus_one
        if w1 is None:
            w1 = 1.0 + self.weight
        if residual is not None:
            orig_dtype = residual.dtype
            x = x + residual.to(x.dtype)
            residual = x.to(orig_dtype)
            x, _ = torch_npu.npu_rms_norm(x, w1, self.variance_epsilon)
            return x, residual

        x, _ = torch_npu.npu_rms_norm(x, w1, self.variance_epsilon)
        return x


class AscendRMSNormGated310(RMSNormGated):
    def _apply_activation(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "sigmoid":
            return torch.sigmoid(z)
        if self.activation in ("silu", "swish"):
            return F.silu(z)
        raise AssertionError(f"Unsupported activation: {self.activation}")

    def forward_oot(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.group_size is not None:
            return super().forward_native(x, z)

        if z is not None and not self.norm_before_gate:
            x = torch.mul(x, self._apply_activation(z))

        x, _ = torch_npu.npu_rms_norm(x, self.weight, self.eps)

        if z is not None and self.norm_before_gate:
            x = torch.mul(x, self._apply_activation(z))

        return x
