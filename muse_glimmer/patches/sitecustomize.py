# SPDX-License-Identifier: Apache-2.0
"""Opt-in, spawn-safe startup. Don't initialize torch/torch_npu here."""

import os

if os.getenv("MUSE_GLIMMER_310P_PATCHES") == "1":
    try:
        from register_muse_glimmer_310p import install

        install()
    except Exception as exc:
        # Python ignores ordinary sitecustomize exceptions; serving an unpatched
        # variant (or silently dropping a user-requested plugin) isn't safe.
        raise SystemExit(f"Muse Glimmer 310P startup failed: {exc!r}") from exc
