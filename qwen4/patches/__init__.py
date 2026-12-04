"""Ascend 310P3 bring-up patches for Qwen4-35B-A3B on vllm-ascend v0.34.0rc1-310p."""

from __future__ import annotations

__all__ = [
    "install_qwen4_310p_patches",
]


def install_qwen4_310p_patches(*, strict_ops: bool = False) -> dict[str, str]:
    from .register_qwen4_310p import install_all

    return install_all(strict_ops=strict_ops)
