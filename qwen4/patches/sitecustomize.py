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
        if os.getenv("QWEN4_RUNTIME_OPT_310P", "1") == "1":
            import runtime_opt_310p  # type: ignore[import-not-found]

            runtime_opt_310p.install_runtime_opt_310p_patches(eager=False)
        if os.getenv("QWEN4_SHARDED_SAMPLING", "1") == "1":
            import sharded_sampling_310p  # type: ignore[import-not-found]

            sharded_sampling_310p.install_sharded_sampling_310p_patches(eager=False)
        if os.getenv("QWEN4_PREFILL_OPT_310P", "1") == "1":
            import prefill_opt_310p  # type: ignore[import-not-found]

            prefill_opt_310p.install_prefill_opt_310p_patches(eager=False)
        if os.getenv("QWEN4_PREFIX_CACHE_310P", "1") == "1":
            import prefix_cache_310p  # type: ignore[import-not-found]

            prefix_cache_310p.install_prefix_cache_310p_patches(eager=False)
    except Exception:
        logging.getLogger(__name__).exception("Failed to auto-install Qwen4 310P patches from sitecustomize.py")
        if os.getenv("QWEN4_310P_STRICT_STARTUP", "1") == "1":
            raise
