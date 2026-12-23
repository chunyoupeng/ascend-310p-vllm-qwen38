# SPDX-License-Identifier: Apache-2.0
"""Opt-in pre-SHM worker pinning for dedicated dual-NUMA Kunpeng 920 TP4.

Only changes the calling worker thread, which subsequently creates the DMA
workers and performs SHM first-touch. No host IRQ or service settings change.
"""

import functools
import logging
import os
from pathlib import Path


def _cpus(rank, allowed, nodes):
    if rank not in range(4) or tuple(nodes) != ("0-31", "32-63"):
        return None
    wanted = set(range(rank * 16 + 2, rank * 16 + 14))
    return wanted if wanted <= allowed else None


def _patch(module):
    cls = module.NPUWorker310
    original = cls.init_device

    @functools.wraps(original)
    def init_device(self):
        pc = self.vllm_config.parallel_config
        if (
            pc.tensor_parallel_size == 4
            and pc.pipeline_parallel_size == 1
            and pc.data_parallel_size == 1
        ):
            nodes = [
                p.read_text().strip()
                for p in sorted(
                    Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")
                )
            ]
            cpus = _cpus(self.local_rank, os.sched_getaffinity(0), nodes)
            if cpus:
                os.sched_setaffinity(0, cpus)
                logging.getLogger(__name__).warning(
                    "Muse pre-SHM TP%d CPUs=%s", self.local_rank, sorted(cpus)
                )
            else:
                logging.getLogger(__name__).warning(
                    "Muse CPU topology or cpuset mismatch; skipping early pinning"
                )
        return original(self)

    cls.init_device = init_device


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported("vllm_ascend._310p.worker_310p", _patch)
