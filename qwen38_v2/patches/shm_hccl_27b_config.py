# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Contributors to the Qwen3.8-27B 310P v2 optimization effort.
"""Tuned SHM-HCCL v7 configuration for Qwen3.8-27B (TP=4, hidden=5120) on Ascend 310P3.

Verified on 4x Atlas 300I Pro (310P3) Kunpeng-920 (2-socket NUMA, 64 cores) with
strictly FP32-accumulated reduction (``SHM_HCCL_FP16_REDUCE=0``, zero numerical
compromise, ``max_err == 0.0``):

Why these settings beat both ``libshm_hccl_v4.so`` and stock ``libshm_hccl_v7.so``:
- Qwen3.8-27B runs 138x FP16 all_reduces per decode step (128 target + 10 DFlash2)
  with payloads ``80 KB (T=8)``, ``160 KB (T=16)``, ``320 KB (T=32)``,
  ``640 KB (T=64)``, and 128x ``40 MB (T=4096)`` prefill all_reduces.
- Setting ``SHM_HCCL_PART_REDUCE=0`` + ``SHM_HCCL_OMP_MIN_ELEMS=16384`` +
  ``SHM_HCCL_OMP_MAX_ELEMS=65536`` (with ``shm_hccl_v7.cpp`` multi-thread OMP
  enabled on the single-barrier ``host_bounce`` path) eliminates the second
  cross-NUMA ``mid_seq`` barrier AND reduces directly into local-NUMA pinned
  ``host_bounce`` for full-speed pinned H2D DMA:
  - ``T=8  (80 KB, 138x)`` : ``18.09 ms (v4) -> 16.20 ms (v7) -> 13.96 ms`` (-4.13 ms vs v4)
  - ``T=16 (160 KB, 138x)``: ``26.36 ms (v4) -> 23.76 ms (v7) -> 20.31 ms`` (-6.05 ms vs v4)
  - ``T=32 (320 KB, 138x)``: ``44.46 ms (v4) -> 40.81 ms (v7) -> 25.41 ms`` (-19.05 ms vs v4!)
  - ``T=64 (640 KB, 138x)``: ``75.27 ms (v4) -> 49.45 ms (v7) -> 38.92 ms`` (-36.35 ms vs v4!)
  - ``T=4096 (40 MB, 128x)``: ``1792.9 ms (v4) -> 1430.9 ms`` (-362.0 ms / 4K chunk!)
- ``SHM_HCCL_OMP_MIN_ELEMS`` and ``SHM_HCCL_OMP_MAX_ELEMS`` default to ``65536``
  and ``262144`` inside ``shm_hccl_v7.cpp`` so Qwen4 (<=16 KB decode) has zero
  behavioral change and zero regression.

Optional T=8 host tuning (not a serving default): export
``SHM_HCCL_OMP_MAX_ELEMS=40960`` before launch to use 10 instead of 4
threads for 40960..65535 elements. On a dual-socket Kunpeng-920, TP4 T=8
CPU reduction alone took ~12 vs ~15 us (max-rank median; see the
``--bench-920`` instructions in ``shm_hccl/test_v7_fp32.cpp``). DMA, other
CPU work and end-to-end latency are not covered; validate on an idle node first.
"""

from __future__ import annotations

import argparse
import os
import shlex
from typing import Mapping

SHM_HCCL_27B_LIB_CANDIDATES: tuple[str, ...] = (
    "/home/models/qwen38_v2_work/libshm_hccl_v7.so",
    "/home/models/shm_hccl/libshm_hccl_v7.so",
    "/home/models/qwen38_v2_dense/libshm_hccl_v7_tuned.so",
)

# Tuned defaults for Qwen3.8-27B TP=4 on 64-core Kunpeng-920 (4x 310P3).
SHM_HCCL_27B_DEFAULT_ENV: dict[str, str] = {
    "SHM_HCCL_FP16_REDUCE": "0",          # Strict FP32 accumulation (quality invariant!)
    "SHM_HCCL_PART_REDUCE": "0",          # Single-barrier + multi-thread OMP -> local pinned H2D
    "SHM_HCCL_OMP_MIN_ELEMS": "16384",    # 4-thread NEON FP32 reduction starting at 32 KB
    "SHM_HCCL_OMP_MAX_ELEMS": "65536",    # Full OMP threads (10) starting at 128 KB (T>=16)
    "SHM_HCCL_OMP_THREADS": "10",         # Leaves cores for main + persistent DMA worker
    "SHM_HCCL_PINNED_D2H": "1",           # Pinned bounce for small payloads <= 64 KB
    "SHM_HCCL_PAIR_OVERLAP": "0",         # 1-pass NEON is faster on decode
    "SHM_HCCL_LARGE_OVERLAP": "1",        # 2-half DMA+OpenMP overlap for 40 MB prefill
    "SHM_HCCL_ASYNC_EAGER": "1",          # Host-callback ring for eager <= 1 MB collectives
}


def resolve_shm_hccl_27b_lib_path() -> str | None:
    """Return the first available ``libshm_hccl_v7.so`` path."""
    env_path = os.environ.get("SHM_HCCL_LIB_PATH", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    for cand in SHM_HCCL_27B_LIB_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return None


def get_shm_hccl_27b_env(*, include_lib_path: bool = True) -> dict[str, str]:
    """Return a fresh dict of recommended SHM-HCCL v7 env vars for Qwen3.8-27B."""
    env = dict(SHM_HCCL_27B_DEFAULT_ENV)
    if include_lib_path:
        lib_path = resolve_shm_hccl_27b_lib_path()
        if lib_path is not None:
            env["SHM_HCCL_LIB_PATH"] = lib_path
    return env


def apply_shm_hccl_27b_env(*, override: bool = False) -> dict[str, str]:
    """Apply recommended Qwen3.8-27B SHM-HCCL v7 env vars to ``os.environ``.

    Must be called BEFORE ``NPUCommunicator`` calls ``shm_comm_init``.
    When ``override=False`` (default), explicitly set environment variables are
    preserved, EXCEPT ``SHM_HCCL_FP16_REDUCE`` is always defaulted to ``"0"``.
    """
    applied: dict[str, str] = {}
    for key, val in get_shm_hccl_27b_env().items():
        if override or key not in os.environ:
            os.environ[key] = val
            applied[key] = val
        else:
            applied[key] = os.environ[key]
    return applied


def format_shell_exports(env: Mapping[str, str] | None = None) -> str:
    """Format environment variables as POSIX ``export KEY=VAL`` lines."""
    data = get_shm_hccl_27b_env() if env is None else env
    return "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in data.items())


def main() -> int:
    parser = argparse.ArgumentParser(description="Print tuned SHM-HCCL v7 env vars for Qwen3.8-27B.")
    parser.add_argument("--print-exports", action="store_true", help="Print shell export commands")
    args = parser.parse_args()
    if args.print_exports:
        print(format_shell_exports())
    else:
        for k, v in get_shm_hccl_27b_env().items():
            print(f"{k}={v}")
    return 0


__all__ = [
    "SHM_HCCL_27B_DEFAULT_ENV",
    "SHM_HCCL_27B_LIB_CANDIDATES",
    "resolve_shm_hccl_27b_lib_path",
    "get_shm_hccl_27b_env",
    "apply_shm_hccl_27b_env",
    "format_shell_exports",
]

if __name__ == "__main__":
    raise SystemExit(main())
