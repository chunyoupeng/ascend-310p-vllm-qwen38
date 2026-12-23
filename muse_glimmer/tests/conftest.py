# SPDX-License-Identifier: Apache-2.0
"""Pytest bootstrap for CPU-only runs inside the vllm-ascend container.

When running offline CPU tests (``TORCH_DEVICE_BACKEND_AUTOLOAD=0``) without
mounting host ``/usr/local/Ascend/driver/lib64``, ``transformers`` probes
``import torch_npu`` which raises ``ImportError: libascend_hal.so``. Masking
unusable ``torch_npu`` to ``None`` converts it to ``ModuleNotFoundError`` so
``is_torch_npu_available()`` cleanly returns ``False`` while leaving real NPU
environments completely untouched.
"""

from __future__ import annotations

import os
import sys

if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0" and "torch_npu" not in sys.modules:
    import ctypes.util

    if ctypes.util.find_library("ascend_hal") is None:
        sys.modules["torch_npu"] = None  # type: ignore[assignment]
