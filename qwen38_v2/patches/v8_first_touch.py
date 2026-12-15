"""Place SHM pages on the worker's NUMA node before vLLM's late binding.

Opt-in for the 64-core Kunpeng 920, TP4 mapping (2-13,18-29,34-45,50-61).
Import install() from the isolated launcher's usercustomize after v5 sitecustomize.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def _wrap_init(init):
    def first_touch(name: bytes, world: int, rank: int, fresh: int):
        if world != 4 or rank not in range(4):
            return init(name, world, rank, fresh)
        old = os.sched_getaffinity(0)
        mask = set(range(16 * rank + 2, 16 * rank + 14))
        if not mask.issubset(old):
            raise RuntimeError(f'first touch would exceed worker affinity: {old}')
        os.sched_setaffinity(0, mask)
        try:
            log.warning('[V8-NUMA] SHM first touch rank=%d cpus=%d-%d', rank, min(mask), max(mask))
            return init(name, world, rank, fresh)
        finally:
            os.sched_setaffinity(0, old)

    return first_touch


def install() -> None:
    if os.getenv('QWEN38_V8_FIRST_TOUCH') != '1':
        return
    nodes = Path('/sys/devices/system/node')
    if [(nodes / f'node{i}/cpulist').read_text().strip() for i in range(2)] != ['0-31', '32-63']:
        raise RuntimeError('unexpected NUMA node mapping')
    runtime = (sys.modules.get('qwen38_v2.patches.runtime_27b_310p')
               or sys.modules.get('runtime_27b_310p'))
    if runtime is None:
        raise RuntimeError('Install the v5 runtime before v8 first touch')

    load = runtime._load_shm_lib

    def load_local():
        lib = load()
        if not getattr(lib, '_v8_local_init', False):
            lib.shm_comm_init = _wrap_init(lib.shm_comm_init)
            lib._v8_local_init = True
        return lib

    runtime._load_shm_lib = load_local
    if runtime._SHM_LIB is not None:
        load_local()
