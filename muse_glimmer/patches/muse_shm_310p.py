# SPDX-License-Identifier: Apache-2.0
"""MUSE_GLIMMER_PLUGINS=muse_shm_310p: reuse only v12's transport hooks."""

import os
from pathlib import Path

from register_muse_glimmer_310p import on_module_imported


def _hook(module):
    from qwen38_v2.patches.runtime_27b_310p import install_shm_hccl_27b_310p

    if not install_shm_hccl_27b_310p(module):
        raise RuntimeError("Required Muse SHM transport failed to initialize")
    cls = getattr(module, "NPUCommunicator", None)
    if cls is not None and not getattr(cls, "_shm_hccl_v034_patched", False):
        raise RuntimeError("SHM transport did not patch NPUCommunicator")


def install():
    candidates = [
        Path(__file__).resolve().parents[1] / "csrc" / "build" / "libcomm_muse.so",
        Path("/home/models/q38-v12-prod/lab/libcomm_v12.so"),
    ]
    if not os.getenv("SHM_HCCL_LIB_PATH"):
        for path in candidates:
            if path.is_file():
                os.environ["SHM_HCCL_LIB_PATH"] = str(path)
                break
    if not Path(os.getenv("SHM_HCCL_LIB_PATH", "")).is_file():
        raise FileNotFoundError(
            "Set SHM_HCCL_LIB_PATH to libcomm_muse.so or libcomm_v12.so"
        )
    os.environ.setdefault("SHM_HCCL_ASYNC_EAGER", "0")
    os.environ.setdefault("SHM_HCCL_FP16_REDUCE", "0")
    on_module_imported(
        "vllm_ascend.distributed.device_communicators.npu_communicator", _hook
    )
    on_module_imported("vllm_ascend.patch.worker.patch_distributed", _hook)
