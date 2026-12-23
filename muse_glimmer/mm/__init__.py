# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer 1.5 30B multimodal (ViT-G/14) 310P3 compatibility package.

Keep this package import-light: never import ``torch`` or ``torch_npu`` at
package import time so ``MUSE_GLIMMER_PLUGINS=muse_glimmer.mm.vit_310p``
preserves lazy worker spawn semantics.
"""

__all__ = ["install"]


def install() -> None:
    """Entry point for ``MUSE_GLIMMER_PLUGINS=muse_glimmer.mm``."""
    from .vit_310p import install as _install

    _install()
