# SPDX-License-Identifier: Apache-2.0
"""Auto-load Ascend 310P3 Qwen3.8-27B patches in main and spawned worker processes.

Place ``qwen38_v2/patches`` on ``PYTHONPATH`` and set ``QWEN38_310P_PATCHES=1``.
Zero premature ``torch`` / ``torch_npu`` imports happen here; all worker-only
hooks fire lazily via ``sys.meta_path`` when each worker imports target modules.
"""

from __future__ import annotations

import logging
import os

if os.getenv("QWEN38_310P_PATCHES", "0") == "1":
    try:
        try:
            from qwen38_v2.patches import register_qwen38_27b_310p
        except ImportError:
            import register_qwen38_27b_310p  # type: ignore[import-not-found,no-redef]

        register_qwen38_27b_310p.install_all(
            strict_ops=os.getenv("QWEN38_310P_STRICT_OPS", "0") == "1",
            eager=False,
        )
    except Exception:
        logging.getLogger(__name__).exception(
            "Failed to auto-install Qwen3.8-27B 310P patches from sitecustomize.py"
        )
        if os.getenv("QWEN38_310P_STRICT_STARTUP", "1") == "1":
            raise
