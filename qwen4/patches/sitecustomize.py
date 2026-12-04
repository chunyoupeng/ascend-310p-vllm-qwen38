# SPDX-License-Identifier: Apache-2.0
"""Auto-load Ascend 310P3 Qwen4 patches in main and spawned worker processes.

Place this directory on ``PYTHONPATH`` and set ``QWEN4_310P_PATCHES=1``.
"""

from __future__ import annotations

import logging
import os

if os.getenv("QWEN4_310P_PATCHES", "0") == "1":
    try:
        import register_qwen4_310p  # type: ignore[import-not-found]

        register_qwen4_310p.install_all(strict_ops=os.getenv("QWEN4_310P_STRICT_OPS", "0") == "1")
        if os.getenv("QWEN4_MTP_310P_PATCH", "1") == "1":
            import mtp_qwen4_310p  # type: ignore[import-not-found]

            mtp_qwen4_310p.install_mtp_qwen4_310p_patches(eager=False)
    except Exception:
        logging.getLogger(__name__).exception("Failed to auto-install Qwen4 310P patches from sitecustomize.py")
        if os.getenv("QWEN4_310P_STRICT_STARTUP", "1") == "1":
            raise
