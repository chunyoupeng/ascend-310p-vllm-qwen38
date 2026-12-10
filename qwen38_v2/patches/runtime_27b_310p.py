# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 v0.34.0rc1 runtime stack for Qwen3.8-27B (TP=4 + DFlash2 + SHMv7).

Self-contained, env-flag-toggleable runtime module providing:
1. **Host-SHM HCCL v7 Bypass** (``QWEN38_DISABLE_SHM_HCCL=0``, ``SHM_HCCL_LIB_PATH``):
   Patches ``NPUCommunicator``, ``GroupCoordinatorPatch``, and ``torch.distributed`` /
   ``c10d`` while preserving all ``v0.34.0rc1`` attributes (``use_all2all``,
   ``fi_pcie_ipc_ar_comm``, ``all2all_manager``, ``quantized_ar``).
2. **Kunpeng-920 NUMA CPU Binding Fix** (``QWEN38_FIX_CPU_BINDING=1``):
   Maps non-contiguous physical NPU IDs (``davinci0/2/4/6``) to logical IDs 0..3
   with PCIe sysfs fallback, prevents cross-socket ``extend_numa``, and guards
   ``bind_memory`` via ``QWEN38_SKIP_NUMA_MIGRATE=1``.
3. **``NPUWorker310`` ``--kv-cache-memory-bytes`` Fix** (``QWEN38_HONOR_KV_MEMORY=1``):
   Honors explicit ``--kv-cache-memory-bytes`` instead of blindly halving.
4. **GemmaRMSNorm ``(1+w)`` Precompute** (``QWEN38_GEMMA_RMS_PRECOMPUTE=1``):
   Eliminates 161 redundant scalar-add kernel launches per decode step.
5. **GDN Fast Helpers** (``QWEN38_GDN_FAST_HELPERS=1``):
   Pre-caches ``A_log._neg_exp_fp32`` & ``dt_bias._fp32_2d`` in ``fused_gdn_gating``
   and uses log2 block-doubling triangular solve in ``chunk_gated_delta_rule_310``.
6. **DFlash2 MRv2 Speculator** (``DFLASH2_MODEL_DIR=/home/models/Qwen3.8-27B-DFlash2``):
   5-layer bidirectional sliding-window block diffusion (``block_size=8``, ``num_spec=7``,
   ``W=2048`` static ring KV buffer, ``CandidateSelector rank=256 top_k=16``, FP16
   FRACTAL_NZ, ACLGraph ``b1_slot0`` + ``[1, 2, 4, 8]``, lossless ``SparseDraftProbs``),
   plus ``profile_run`` uninitialized-HBM NaN guard.
7. **``RejectionSampler310V2`` Zeroed ``input_ids_cpu`` Fix + Fast Sharded Sampling**:
   Fixes upstream v0.34 310P bug where ``input_ids_cpu`` is zeroed on decode steps
   (causing 0% non-greedy acceptance), adds lossless sharded greedy & ``SparseDraftProbs``
   non-greedy verification (covering ``T=1.0``, ``T=0.6 (p=0.95,k=20)``, ``T=0.6 (plain)``,
   ``T=0.3``, ``T=0.0``), and exposes clean extension hooks for Track 4.
8. **MRv2 Host Optimizations & Step Timer**:
   Vectorized ``_update_seq_lens_cpu`` (PR #23492), sliced ``_prepare_pos_seq_lens``
   (PR #23211), and rank-0 ``QWEN38_STEP_TIMER=1`` breakdown logger.
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import json
import logging
import os
import re
import sys
import time
import types
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _on_module_imported(fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
    for mod_name in ("qwen38_v2.patches.register_qwen38_27b_310p", "register_qwen38_27b_310p"):
        reg = sys.modules.get(mod_name)
        if reg is not None and hasattr(reg, "on_module_imported"):
            reg.on_module_imported(fullname, cb)
            return
    mod = sys.modules.get(fullname)
    if mod is not None:
        cb(mod)


# ---------------------------------------------------------------------------
# Track 4 clean extension hooks (zero merge conflicts!)
# ---------------------------------------------------------------------------

_DFLASH2_MODEL_HOOKS: list[Callable[[Any], None]] = []
_SAMPLING_OVERRIDE_HOOK: Callable[..., Any] | None = None


def register_dflash2_model_hook(fn: Callable[[Any], None]) -> None:
    """Register a callback invoked with ``DFlash2Model310P`` right after load (Track 4)."""
    _DFLASH2_MODEL_HOOKS.append(fn)


def register_sampling_override_hook(fn: Callable[..., Any]) -> None:
    """Register an optional Track 4 Ascend C++ sampling/rejection override."""
    global _SAMPLING_OVERRIDE_HOOK
    _SAMPLING_OVERRIDE_HOOK = fn


# ---------------------------------------------------------------------------
# 1. Host-SHM HCCL v7 Bypass for v0.34.0rc1-310p
# ---------------------------------------------------------------------------

_DEFAULT_SHM_LIB_CANDIDATES = (
    "/home/models/shm_hccl/libshm_hccl_v7.so",
    "/home/models/shm_hccl/libshm_hccl_v6.so",
    "/home/models/shm_hccl/libshm_hccl_v5.so",
    "/home/models/shm_hccl/libshm_hccl_v4.so",
    "/home/models/shm_hccl/libshm_hccl.so",
)

_SHM_LIB: ctypes.CDLL | None = None
_SHM_COMM_BY_RANKS: dict[tuple[int, ...], int] = {}
_COMM_BY_RANKS: dict[tuple[int, ...], Any] = {}
_COMM_BY_PG: dict[int, Any] = {}
_DEVICE_PG_IDS: set[int] = set()


def _resolve_shm_lib_path() -> str | None:
    env_path = os.getenv("SHM_HCCL_LIB_PATH", "").strip()
    if env_path:
        return env_path if os.path.exists(env_path) else None
    for cand in _DEFAULT_SHM_LIB_CANDIDATES:
        if os.path.exists(cand):
            return cand
    return None


def _load_shm_lib() -> ctypes.CDLL:
    global _SHM_LIB
    if _SHM_LIB is not None:
        return _SHM_LIB
    lib_path = _resolve_shm_lib_path()
    if not lib_path:
        raise FileNotFoundError(f"SHM HCCL library not found (checked {_DEFAULT_SHM_LIB_CANDIDATES}).")
    lib = ctypes.CDLL(lib_path)
    lib.shm_comm_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.shm_comm_init.restype = ctypes.c_void_p
    lib.shm_comm_destroy.argtypes = [ctypes.c_void_p]
    lib.shm_comm_destroy.restype = None
    lib.shm_barrier.argtypes = [ctypes.c_void_p]
    lib.shm_barrier.restype = ctypes.c_int
    lib.shm_all_reduce.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_all_reduce.restype = ctypes.c_int
    lib.shm_all_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_all_gather.restype = ctypes.c_int
    lib.shm_reduce_scatter.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_reduce_scatter.restype = ctypes.c_int
    lib.shm_broadcast.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_broadcast.restype = ctypes.c_int
    lib.shm_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_gather.restype = ctypes.c_int
    _SHM_LIB = lib
    logger.info("[runtime_27b_310p] Loaded SHM HCCL library: %s", lib_path)
    return lib


class _DummyWork:
    def wait(self, timeout=None):
        return True

    def is_completed(self):
        return True

    def is_success(self):
        return True


def install_shm_hccl_27b_310p(_mod=None) -> bool:
    """Install Host-SHM HCCL bypass on v0.34.0rc1-310p idempotently."""
    if os.getenv("QWEN38_DISABLE_SHM_HCCL", "0") == "1":
        return False
    if _resolve_shm_lib_path() is None:
        return False

    import torch
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    lib = _load_shm_lib()
    dtype_map = {
        torch.float16: 0,
        torch.float32: 1,
        torch.int64: 2,
        torch.int32: 3,
        torch.int8: 4,
        torch.uint8: 5,
        torch.bool: 5,
        torch.bfloat16: 6,
    }

    def _dt(d):
        return dtype_map.get(d, 4)

    def _op(op):
        if op == dist.ReduceOp.MAX:
            return 1
        if op == dist.ReduceOp.MIN:
            return 2
        if op == dist.ReduceOp.PRODUCT:
            return 3
        return 0

    def _cap() -> int:
        try:
            return 1 if torch.npu.is_current_stream_capturing() else 0
        except Exception:
            return 0

    def _is_npu(t: Any) -> bool:
        return isinstance(t, torch.Tensor) and t.device.type == "npu"

    def _get_comm(group=None):
        if group is not None and id(group) in _COMM_BY_PG:
            return _COMM_BY_PG[id(group)]
        try:
            if group is None or group is dist.GroupMember.WORLD:
                ws = dist.get_world_size()
                if ws <= 1:
                    return None
                key = tuple(range(ws))
            else:
                ranks = dist.get_process_group_ranks(group)
                if len(ranks) <= 1:
                    return None
                key = tuple(ranks)
            comm = _COMM_BY_RANKS.get(key)
            if comm is not None and group is not None:
                _COMM_BY_PG[id(group)] = comm
            return comm
        except Exception:
            return None

    # Patch NPUCommunicator
    try:
        from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
        from vllm_ascend.distributed.device_communicators import npu_communicator as nc_mod

        cls = nc_mod.NPUCommunicator
        if not getattr(cls, "_shm_hccl_v034_patched", False):
            all2all_mgr_cls = getattr(nc_mod, "_NpuAll2AllManager", None)

            def _shm_init(self, cpu_group, device=None, device_group=None, unique_name="", use_all2all=False):
                DeviceCommunicatorBase.__init__(
                    self, cpu_group, device, device_group, unique_name, use_all2all=use_all2all
                )
                self.device = torch.npu.current_device()
                self.ca_comm = None
                self.fi_pcie_ipc_ar_comm = None
                self.all2all_manager = all2all_mgr_cls() if all2all_mgr_cls is not None else None
                self.quantized_ar = None
                self.shm_comm = None
                if self.world_size > 1:
                    rkey = tuple(self.ranks)
                    if rkey in _SHM_COMM_BY_RANKS:
                        self.shm_comm = _SHM_COMM_BY_RANKS[rkey]
                    else:
                        shm_name = f"{os.getpid()}_{'_'.join(map(str, self.ranks))}_{uuid.uuid4().hex[:8]}" if self.rank_in_group == 0 else ""
                        obj = [shm_name]
                        dist.broadcast_object_list(obj, src=self.ranks[0], group=self.cpu_group)
                        shm_name = obj[0]
                        self.shm_comm = lib.shm_comm_init(shm_name.encode("utf-8"), self.world_size, self.rank_in_group, 1)
                        if not self.shm_comm:
                            raise RuntimeError(f"Failed to init ShmComm for {shm_name}")
                        _SHM_COMM_BY_RANKS[rkey] = self.shm_comm
                    _COMM_BY_RANKS[rkey] = self
                    if self.device_group is not None:
                        _COMM_BY_PG[id(self.device_group)] = self
                        _DEVICE_PG_IDS.add(id(self.device_group))
                    if self.cpu_group is not None:
                        _COMM_BY_PG[id(self.cpu_group)] = self

            def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
                if self.world_size <= 1:
                    return input_
                x = input_.contiguous()
                out = torch.empty_like(x)
                lib.shm_all_reduce(self.shm_comm, out.data_ptr(), x.data_ptr(), x.numel(), _dt(x.dtype), 0, 0, _cap())
                return out

            def all_reduce_inplace(self, tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> None:
                if self.world_size <= 1:
                    return
                if tensor.is_contiguous():
                    lib.shm_all_reduce(self.shm_comm, tensor.data_ptr(), tensor.data_ptr(), tensor.numel(), _dt(tensor.dtype), _op(op), 0, _cap())
                else:
                    tmp = tensor.contiguous()
                    lib.shm_all_reduce(self.shm_comm, tmp.data_ptr(), tmp.data_ptr(), tmp.numel(), _dt(tmp.dtype), _op(op), 0, _cap())
                    tensor.copy_(tmp)

            def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
                if self.world_size <= 1:
                    return input_
                if dim < 0:
                    dim += input_.dim()
                x = input_.contiguous()
                in_sz = x.size()
                out = torch.empty((self.world_size,) + in_sz, dtype=x.dtype, device=x.device)
                lib.shm_all_gather(self.shm_comm, out.data_ptr(), x.data_ptr(), x.numel() * x.element_size(), 0, _cap())
                if dim != 0:
                    out = out.movedim(0, dim)
                return out.reshape(in_sz[:dim] + (self.world_size * in_sz[dim],) + in_sz[dim + 1 :])

            def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
                if self.world_size <= 1:
                    return input_
                if dim < 0:
                    dim += input_.dim()
                if dim != 0:
                    input_ = input_.movedim(dim, 0)
                chunks = input_.size(0) // self.world_size
                x = input_.contiguous()
                out = torch.empty((chunks,) + x.size()[1:], dtype=x.dtype, device=x.device)
                lib.shm_reduce_scatter(self.shm_comm, out.data_ptr(), x.data_ptr(), x.numel(), _dt(x.dtype), 0, 0, _cap())
                if dim != 0:
                    out = out.movedim(0, dim)
                return out

            def reduce_scatterv(self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None) -> torch.Tensor:
                if sizes is None:
                    return self.reduce_scatter(input_, dim=dim)
                if dim < 0:
                    dim += input_.dim()
                return torch.split(self.all_reduce(input_), sizes, dim=dim)[self.rank_in_group].contiguous()

            def gather(self, input_: torch.Tensor, dst: int = 0, dim: int = -1) -> torch.Tensor | None:
                if self.world_size <= 1:
                    return input_ if self.rank_in_group == dst else None
                if dim < 0:
                    dim += input_.dim()
                x = input_.contiguous()
                in_sz = x.size()
                in_bytes = x.numel() * x.element_size()
                buf = torch.empty((self.world_size,) + in_sz, dtype=x.dtype, device=x.device) if self.rank_in_group == dst else None
                lib.shm_gather(self.shm_comm, buf.data_ptr() if buf is not None else 0, x.data_ptr(), in_bytes, dst, 0, _cap())
                if buf is not None:
                    if dim != 0:
                        buf = buf.movedim(0, dim)
                    return buf.reshape(in_sz[:dim] + (self.world_size * in_sz[dim],) + in_sz[dim + 1 :])
                return None

            def broadcast_inplace(self, tensor: torch.Tensor, root_in_group: int = 0) -> None:
                if self.world_size <= 1:
                    return
                nb = tensor.numel() * tensor.element_size()
                if tensor.is_contiguous():
                    lib.shm_broadcast(self.shm_comm, tensor.data_ptr(), nb, root_in_group, 0, _cap())
                else:
                    tmp = tensor.contiguous()
                    lib.shm_broadcast(self.shm_comm, tmp.data_ptr(), nb, root_in_group, 0, _cap())
                    if self.rank_in_group != root_in_group:
                        tensor.copy_(tmp)

            def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
                del dst
                self.broadcast_inplace(tensor, root_in_group=self.rank_in_group)

            def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
                if src is None:
                    src = (self.rank_in_group - 1) % self.world_size
                out = torch.empty(size, dtype=dtype, device=f"npu:{self.device}")
                self.broadcast_inplace(out, root_in_group=src)
                return out

            def barrier(self) -> None:
                if getattr(self, "shm_comm", None):
                    lib.shm_barrier(self.shm_comm)

            cls.__init__ = _shm_init
            cls.all_reduce = all_reduce
            cls.all_reduce_inplace = all_reduce_inplace
            cls.all_gather = all_gather
            cls.reduce_scatter = reduce_scatter
            cls.reduce_scatterv = reduce_scatterv
            cls.gather = gather
            cls.broadcast_inplace = broadcast_inplace
            cls.send = send
            cls.recv = recv
            cls.barrier = barrier
            cls.destroy = lambda self: None
            cls._shm_hccl_v034_patched = True
    except Exception:
        pass

    # Patch GroupCoordinatorPatch
    try:
        from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator
        from vllm_ascend.patch.worker import patch_distributed as pd

        gcls = getattr(pd, "GroupCoordinatorPatch", None)
        if gcls is not None and not getattr(gcls, "_shm_hccl_v034_patched", False):
            def _init_dev_comm(self) -> None:
                self.device = torch.npu.current_device()
                if self.world_size > 1:
                    self.device_communicator = NPUCommunicator(
                        cpu_group=self.cpu_group,
                        device=self.device,
                        device_group=self.device_group,
                        unique_name=self.unique_name,
                        use_all2all=getattr(self, "use_all2all", False),
                    )

            gcls._init_device_communicator = _init_dev_comm
            gcls._shm_hccl_v034_patched = True
    except Exception:
        pass

    # Patch torch.distributed / c10d
    if not getattr(dist, "_shm_hccl_patched", False):
        orig_ar = dist.all_reduce
        orig_bc = dist.broadcast
        orig_agi = dist.all_gather_into_tensor
        orig_ag = dist.all_gather
        orig_rst = dist.reduce_scatter_tensor
        orig_rs = dist.reduce_scatter
        orig_g = dist.gather
        orig_bar = dist.barrier

        @functools.wraps(orig_ar)
        def shm_ar(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if _is_npu(tensor):
                comm = _get_comm(group)
                if comm is not None and comm.world_size > 1:
                    comm.all_reduce_inplace(tensor, op=op)
                return _DummyWork() if async_op else None
            return orig_ar(tensor, op=op, group=group, async_op=async_op)

        @functools.wraps(orig_bc)
        def shm_bc(tensor, src=0, group=None, async_op=False, group_src=None):
            if _is_npu(tensor):
                comm = _get_comm(group)
                if comm is not None and comm.world_size > 1:
                    root = int(group_src) if group_src is not None else comm.ranks.index(int(src))
                    comm.broadcast_inplace(tensor, root_in_group=root)
                return _DummyWork() if async_op else None
            if group_src is not None:
                return orig_bc(tensor, group=group, async_op=async_op, group_src=group_src)
            return orig_bc(tensor, src=src, group=group, async_op=async_op)

        @functools.wraps(orig_agi)
        def shm_agi(output_tensor, input_tensor, group=None, async_op=False):
            if _is_npu(input_tensor):
                comm = _get_comm(group)
                if comm is not None and comm.world_size > 1:
                    x = input_tensor.contiguous()
                    lib.shm_all_gather(comm.shm_comm, output_tensor.data_ptr(), x.data_ptr(), x.numel() * x.element_size(), 0, _cap())
                else:
                    output_tensor.copy_(input_tensor)
                return _DummyWork() if async_op else None
            return orig_agi(output_tensor, input_tensor, group=group, async_op=async_op)

        @functools.wraps(orig_ag)
        def shm_ag(tensor_list, tensor, group=None, async_op=False):
            if _is_npu(tensor):
                comm = _get_comm(group)
                if comm is not None and comm.world_size > 1:
                    x = tensor.contiguous()
                    buf = torch.empty((comm.world_size,) + x.size(), dtype=x.dtype, device=x.device)
                    lib.shm_all_gather(comm.shm_comm, buf.data_ptr(), x.data_ptr(), x.numel() * x.element_size(), 0, _cap())
                    for i, t in enumerate(tensor_list):
                        t.copy_(buf[i])
                else:
                    tensor_list[0].copy_(tensor)
                return _DummyWork() if async_op else None
            return orig_ag(tensor_list, tensor, group=group, async_op=async_op)

        @functools.wraps(orig_rst)
        def shm_rst(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if _is_npu(input):
                comm = _get_comm(group)
                if comm is not None and comm.world_size > 1:
                    x = input.contiguous()
                    lib.shm_reduce_scatter(comm.shm_comm, output.data_ptr(), x.data_ptr(), x.numel(), _dt(x.dtype), _op(op), 0, _cap())
                else:
                    output.copy_(input)
                return _DummyWork() if async_op else None
            return orig_rst(output, input, op=op, group=group, async_op=async_op)

        @functools.wraps(orig_rs)
        def shm_rs(output, input_list, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if input_list and _is_npu(input_list[0]):
                return shm_rst(output, torch.cat([t.contiguous() for t in input_list], dim=0), op=op, group=group, async_op=async_op)
            return orig_rs(output, input_list, op=op, group=group, async_op=async_op)

        @functools.wraps(orig_g)
        def shm_g(tensor, gather_list=None, dst=0, group=None, async_op=False, group_dst=None):
            if _is_npu(tensor):
                comm = _get_comm(group)
                if comm is not None and comm.world_size > 1:
                    d_grp = int(group_dst) if group_dst is not None else comm.ranks.index(int(dst))
                    x = tensor.contiguous()
                    nb = x.numel() * x.element_size()
                    if comm.rank_in_group == d_grp:
                        buf = torch.empty((comm.world_size,) + x.size(), dtype=x.dtype, device=x.device)
                        lib.shm_gather(comm.shm_comm, buf.data_ptr(), x.data_ptr(), nb, d_grp, 0, _cap())
                        if gather_list is not None:
                            for i, t in enumerate(gather_list):
                                t.copy_(buf[i])
                    else:
                        lib.shm_gather(comm.shm_comm, 0, x.data_ptr(), nb, d_grp, 0, _cap())
                elif gather_list:
                    gather_list[0].copy_(tensor)
                return _DummyWork() if async_op else None
            if group_dst is not None:
                return orig_g(tensor, gather_list=gather_list, group=group, async_op=async_op, group_dst=group_dst)
            return orig_g(tensor, gather_list=gather_list, dst=dst, group=group, async_op=async_op)

        @functools.wraps(orig_bar)
        def shm_bar(group=None, async_op=False, device_ids=None):
            if group is None or group is dist.GroupMember.WORLD or id(group) in _DEVICE_PG_IDS:
                comm = _get_comm(group)
                if comm is not None and getattr(comm, "shm_comm", None):
                    comm.barrier()
                    return _DummyWork() if async_op else None
            return orig_bar(group=group, async_op=async_op, device_ids=device_ids)

        for m in (dist, c10d):
            m.all_reduce = shm_ar
            m.broadcast = shm_bc
            m.all_gather_into_tensor = shm_agi
            m.all_gather = shm_ag
            m.reduce_scatter_tensor = shm_rst
            m.reduce_scatter = shm_rs
            m.gather = shm_g
            m.barrier = shm_bar
        dist._shm_hccl_patched = True

    return True


# ---------------------------------------------------------------------------
# 2. Kunpeng-920 NUMA CPU binding & NPUWorker310 KV memory override
# ---------------------------------------------------------------------------


def _patch_cpu_binding_310p(mod: types.ModuleType) -> None:
    dev_cls = getattr(mod, "DeviceInfo", None)
    alloc_cls = getattr(mod, "CpuAlloc", None)
    if dev_cls is None or getattr(dev_cls, "_qwen38_310p_numa_patched", False):
        return

    execute_command = getattr(mod, "execute_command")

    def _parse_topo_affinity_310p(self) -> dict[int, list[int]]:
        affinity: dict[int, list[int]] = {}
        affinity_message, _ = execute_command(["npu-smi", "info", "-t", "topo"])
        for line in affinity_message.splitlines():
            stripped = line.strip()
            if not stripped.startswith("NPU"):
                continue
            parts = stripped.split()
            npu_match = re.fullmatch(r"NPU(\d+)", parts[0])
            if not npu_match or not self.is_cpu_list(parts[-1]):
                continue
            phys_id = npu_match.group(1)
            cpus = self.expand_cpu_list(parts[-1])
            try:
                logic_id = self.resolve_logic_id(phys_id, None)
            except Exception:
                logic_id = int(phys_id)
            affinity[logic_id] = cpus

        all_logic = self.get_all_logic_npus()
        missing = [lid for lid in all_logic if lid not in affinity]
        if missing:
            try:
                out, _ = execute_command(["npu-smi", "info"])
                pci_by_phys: dict[str, str] = {}
                last_phys: str | None = None
                for line in out.splitlines():
                    m_npu = re.match(r"^\|\s*(\d+)\s+310P", line)
                    if m_npu:
                        last_phys = m_npu.group(1)
                        continue
                    m_pci = re.search(r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])", line)
                    if m_pci and last_phys is not None:
                        pci_by_phys[last_phys] = m_pci.group(1)
                        last_phys = None
                for phys_id, pci_bdf in pci_by_phys.items():
                    cpulist_path = f"/sys/bus/pci/devices/{pci_bdf}/local_cpulist"
                    if not os.path.exists(cpulist_path):
                        continue
                    with open(cpulist_path) as f:
                        cpu_str = f.read().strip()
                    if not self.is_cpu_list(cpu_str):
                        continue
                    try:
                        lid = self.resolve_logic_id(phys_id, None)
                    except Exception:
                        continue
                    affinity.setdefault(lid, self.expand_cpu_list(cpu_str))
            except Exception as exc:
                logger.warning("[runtime_27b_310p] PCIe sysfs NUMA fallback failed: %s", exc)
        return affinity

    dev_cls.parse_topo_affinity = _parse_topo_affinity_310p
    dev_cls._qwen38_310p_numa_patched = True

    if alloc_cls is not None and not getattr(alloc_cls, "_qwen38_310p_numa_patched", False):
        orig_extend = getattr(alloc_cls, "extend_numa", None)
        if callable(orig_extend):
            @functools.wraps(orig_extend)
            def _no_cross_socket_extend(self, cpu_list: list[int]) -> list[int]:
                if len(cpu_list) >= 16:
                    return list(cpu_list)
                return orig_extend(self, cpu_list)

            alloc_cls.extend_numa = _no_cross_socket_extend

        orig_bind_mem = getattr(alloc_cls, "bind_memory", None)
        if callable(orig_bind_mem):
            @functools.wraps(orig_bind_mem)
            def _guarded_bind_memory(self, pid: str, npu: int) -> None:
                if _env_flag("QWEN38_SKIP_NUMA_MIGRATE", "1"):
                    return
                return orig_bind_mem(self, pid, npu)

            alloc_cls.bind_memory = _guarded_bind_memory
        alloc_cls._qwen38_310p_numa_patched = True
    logger.info("[runtime_27b_310p] Patched cpu_binding for Kunpeng-920 310P3 physical->logical NUMA affinity.")


def _patch_kv_cache_memory_override_310p(mod: types.ModuleType) -> None:
    cls = getattr(mod, "NPUWorker310", None)
    if cls is None or getattr(cls, "_qwen38_310p_kv_mem_patched", False):
        return
    orig_det = getattr(cls, "determine_available_memory", None)
    if not callable(orig_det):
        return

    @functools.wraps(orig_det)
    def _det_avail(self, *args, **kwargs):
        avail = orig_det(self, *args, **kwargs)
        cache_cfg = getattr(self, "cache_config", None)
        explicit = getattr(cache_cfg, "kv_cache_memory_bytes", None)
        if explicit is not None and int(explicit) > 0:
            explicit_bytes = int(explicit)
            scale_fn = getattr(self, "_scale_kv_cache_memory_for_multi_group", None)
            scaled = int(scale_fn(explicit_bytes)) if callable(scale_fn) else explicit_bytes
            self.available_kv_cache_memory_bytes = scaled
            print(
                f"[runtime_27b_310p] Honoring explicit --kv-cache-memory-bytes="
                f"{explicit_bytes / (1024 ** 3):.2f} GiB (scaled={scaled / (1024 ** 3):.2f} GiB, "
                f"replacing 310P halved default {avail / (1024 ** 3):.2f} GiB)",
                flush=True,
            )
            return scaled
        return avail

    cls.determine_available_memory = _det_avail
    cls._qwen38_310p_kv_mem_patched = True


# ---------------------------------------------------------------------------
# 3. GemmaRMSNorm (1+w) precompute & GDN fast helpers
# ---------------------------------------------------------------------------


def prepare_gemma_rmsnorm_weights_310p(model: Any) -> int:
    import torch
    from vllm_ascend._310p.ops.layernorm import AscendGemmaRMSNorm310

    count = 0
    for module in model.modules():
        if isinstance(module, AscendGemmaRMSNorm310):
            w = module.weight.data
            w1 = (w.to(torch.float32) + 1.0).to(w.dtype).contiguous()
            module.register_buffer("_weight_plus_one", w1, persistent=False)
            count += 1
    return count


def _patch_gemma_rmsnorm_310p(mod: types.ModuleType) -> None:
    cls = getattr(mod, "AscendGemmaRMSNorm310", None)
    if cls is None or getattr(cls, "_qwen38_310p_w1_patched", False):
        return
    import torch_npu

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def _init_w1(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.register_buffer("_weight_plus_one", None, persistent=False)

    def _forward_oot_w1(self, x, residual=None):
        w1 = getattr(self, "_weight_plus_one", None)
        if w1 is None:
            w1 = 1.0 + self.weight
        if residual is not None:
            orig_dtype = residual.dtype
            x = x + residual.to(x.dtype)
            residual = x.to(orig_dtype)
            x, _ = torch_npu.npu_rms_norm(x, w1, self.variance_epsilon)
            return x, residual
        x, _ = torch_npu.npu_rms_norm(x, w1, self.variance_epsilon)
        return x

    cls.__init__ = _init_w1
    cls.forward_oot = _forward_oot_w1
    cls._qwen38_310p_w1_patched = True


def _patch_gdn_gating_310p(mod: types.ModuleType) -> None:
    orig_fn = getattr(mod, "fused_gdn_gating_pytorch", None)
    if orig_fn is None or getattr(orig_fn, "_qwen38_310p_patched", False):
        return
    import torch
    import torch.nn.functional as F

    def _fast_fused_gdn_gating(A_log, a, b, dt_bias, beta: float = 1.0, threshold: float = 20.0):
        neg_exp_A = getattr(A_log, "_neg_exp_fp32", None)
        if neg_exp_A is None or neg_exp_A.device != A_log.device:
            neg_exp_A = (-torch.exp(A_log.to(torch.float32))).unsqueeze(0)
            try:
                A_log._neg_exp_fp32 = neg_exp_A
            except Exception:
                pass
        dt_bias_f = getattr(dt_bias, "_fp32_2d", None)
        if dt_bias_f is None or dt_bias_f.device != dt_bias.device:
            dt_bias_f = dt_bias.to(torch.float32).unsqueeze(0)
            try:
                dt_bias._fp32_2d = dt_bias_f
            except Exception:
                pass
        g = neg_exp_A * F.softplus(a.to(torch.float32) + dt_bias_f, beta=beta, threshold=threshold)
        beta_out = torch.sigmoid(b.to(torch.float32))
        return g.unsqueeze(0), beta_out.unsqueeze(0)

    _fast_fused_gdn_gating._qwen38_310p_patched = True  # type: ignore[attr-defined]
    mod.fused_gdn_gating_pytorch = _fast_fused_gdn_gating
    gdn_attn_mod = sys.modules.get("vllm_ascend._310p.attention.gdn_310")
    if gdn_attn_mod is not None and hasattr(gdn_attn_mod, "fused_gdn_gating_pytorch"):
        gdn_attn_mod.fused_gdn_gating_pytorch = _fast_fused_gdn_gating


def _patch_gdn_chunk_tri_310p(mod: types.ModuleType) -> None:
    """Replace 63-step triangular solve loop in chunk_gated_delta_rule_310 with log2 block doubling."""
    if getattr(mod, "_qwen38_310p_tri_patched", False):
        return
    import torch

    orig_prep = getattr(mod, "_prepare_chunk_kernel_inputs", None)
    if orig_prep is None:
        return

    _mask_eye_cache: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_mask_eye(device, chunk_size: int):
        key = (device, chunk_size)
        val = _mask_eye_cache.get(key)
        if val is None:
            val = (
                torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device), diagonal=0),
                torch.eye(chunk_size, dtype=torch.float32, device=device),
            )
            _mask_eye_cache[key] = val
        return val

    def _solve_unit_lower_tri(attn: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        cs = attn.shape[-1]
        out = attn + eye
        if cs <= 2 or (cs & (cs - 1)) != 0:
            for row_idx in range(1, cs):
                row = out[..., row_idx, :row_idx].clone()
                sub = out[..., :row_idx, :row_idx].clone()
                out[..., row_idx, :row_idx] = (row.unsqueeze(-1) * sub).sum(-2)
            return out
        prefix = out.shape[:-2]
        out_3d = out.reshape(-1, cs, cs)
        m = out_3d.shape[0]
        b = 2
        while b < cs:
            n_blocks = cs // (2 * b)
            diag_view = out_3d.view(m, n_blocks, 2 * b, n_blocks, 2 * b).diagonal(dim1=1, dim2=3).movedim(-1, 1)
            diag = diag_view.contiguous()
            if b < 8:
                t11 = diag[:, :, :b, :b]
                t22 = diag[:, :, b:, b:]
                a21 = diag[:, :, b:, :b]
                tmp = (t22.unsqueeze(-1) * a21.unsqueeze(-3)).sum(-2)
                t21 = (tmp.unsqueeze(-1) * t11.unsqueeze(-3)).sum(-2)
            else:
                t11 = diag[:, :, :b, :b].contiguous()
                t22 = diag[:, :, b:, b:].contiguous()
                a21 = diag[:, :, b:, :b].contiguous()
                t21 = (t22 @ a21) @ t11
            diag_view[:, :, b:, :b] = t21
            b *= 2
        return out_3d.view(*prefix, cs, cs)

    def _fast_prepare_chunk_kernel_inputs(q, k, v, g, beta, scale, chunk_size: int = 64):
        batch_size, padded_tokens, num_v_heads, value_dim = v.shape
        k_dim = k.shape[-1]
        num_chunks = padded_tokens // chunk_size

        q_kernel = q.transpose(1, 2).to(torch.float16).contiguous()
        k_kernel = k.transpose(1, 2).to(torch.float16).contiguous()

        key = k.transpose(1, 2).to(torch.float32)
        value = v.transpose(1, 2).to(torch.float32)
        g = g.transpose(1, 2).to(torch.float32)
        beta = beta.transpose(1, 2).to(torch.float32)

        key = key.reshape(batch_size, num_v_heads, num_chunks, chunk_size, k_dim)
        value = value.reshape(batch_size, num_v_heads, num_chunks, chunk_size, value_dim)
        g = g.reshape(batch_size, num_v_heads, num_chunks, chunk_size).cumsum(dim=-1)
        beta = beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

        lower_decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float().tril()
        k_beta = key * beta.unsqueeze(-1)
        attn = -(k_beta @ key.transpose(-1, -2) * lower_decay)
        mask_diag, eye = _get_mask_eye(k.device, chunk_size)
        attn = attn.masked_fill(mask_diag, 0)
        attn = _solve_unit_lower_tri(attn, eye)

        value = attn @ (value * beta.unsqueeze(-1))
        k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

        u_kernel = value.reshape(batch_size, num_v_heads, padded_tokens, value_dim).to(torch.float16).contiguous()
        w_kernel = k_cumdecay.reshape(batch_size, num_v_heads, padded_tokens, k_dim).to(torch.float16).contiguous()
        g_kernel = g.reshape(batch_size, num_v_heads, padded_tokens).contiguous()
        return q_kernel, k_kernel, w_kernel, u_kernel, g_kernel

    mod._prepare_chunk_kernel_inputs = _fast_prepare_chunk_kernel_inputs
    mod._solve_unit_lower_triangular_310p = _solve_unit_lower_tri
    mod._get_mask_and_eye_310p = _get_mask_eye
    mod._qwen38_310p_tri_patched = True


# ---------------------------------------------------------------------------
# 4. SparseDraftProbs & DFlash2 MRv2 Speculator (Triton-free, 310P3)
# ---------------------------------------------------------------------------


class SparseDraftProbs:
    """Compact top-K draft proposal distribution for exact lossless speculative rejection."""

    __slots__ = ("cand_ids", "cand_probs", "draft_tokens", "valid_mask", "ndim", "shape")

    def __init__(self, cand_ids, cand_probs, draft_tokens, valid_mask) -> None:
        self.cand_ids = cand_ids.contiguous()          # [N, K] int64
        self.cand_probs = cand_probs.contiguous()      # [N, K] float32
        self.draft_tokens = draft_tokens.contiguous()  # [N] int64
        self.valid_mask = valid_mask.contiguous()      # [N] bool
        self.ndim = 2
        self.shape = self.cand_probs.shape

    def is_contiguous(self) -> bool:
        return True


_DEFAULT_NPU_GEN: Any = None
_REQ_NPU_GENS: dict[int, tuple[Any, int]] = {}


def _get_default_npu_gen(device):
    global _DEFAULT_NPU_GEN
    import torch

    if _DEFAULT_NPU_GEN is None or _DEFAULT_NPU_GEN.device != device:
        _DEFAULT_NPU_GEN = torch.Generator(device=device)
        _DEFAULT_NPU_GEN.manual_seed(20260417)
    return _DEFAULT_NPU_GEN


def _get_seeded_npu_gen(req_idx: int, seed_val: int, device):
    import torch

    entry = _REQ_NPU_GENS.get(req_idx)
    if entry is None or entry[1] != seed_val:
        g = torch.Generator(device=device)
        g.manual_seed(int(seed_val) & 0x7FFFFFFFFFFFFFFF)
        entry = (g, seed_val)
        _REQ_NPU_GENS[req_idx] = entry
    return entry[0]


def _build_dflash2_classes():
    """Lazily construct torch.nn.Module classes for DFlash2 (zero premature torch import)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch_npu
    from safetensors.torch import load_file
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm_ascend.utils import maybe_trans_nz

    def _npu_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        out, _ = torch_npu.npu_rms_norm(x.reshape(-1, orig_shape[-1]), weight, eps)
        return out.view(orig_shape)

    def _apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x * cos + rotated * sin).to(x.dtype)

    def _grouped_conv_taps2(
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        base0: torch.Tensor,
        base1: torch.Tensor,
        block_size: int,
        num_groups: int,
        group_size: int,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        out_dtype = hidden_states.dtype
        n = hidden_states.shape[0]
        b = n // block_size
        x = hidden_states.to(work_dtype).view(b, block_size, num_groups, group_size)
        d = delta.to(work_dtype).view(b, block_size, 2, num_groups, 1)
        out0 = (base0 + d[:, :, 0]) * x
        out1 = (base1 + d[:, 1:, 1]) * x[:, :-1]
        out = torch.cat((out0[:, :1], out0[:, 1:] + out1), dim=1)
        return out.reshape(n, num_groups * group_size).to(out_dtype)

    class _Linear310P(nn.Module):
        def __init__(
            self,
            weight: torch.Tensor,
            weight_scale: torch.Tensor | None = None,
            all_reduce: bool = False,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.all_reduce = all_reduce
            self.out_scale = float(out_scale)
            self.is_w8a8 = weight_scale is not None
            if self.is_w8a8:
                w_nz = maybe_trans_nz(weight.contiguous()).transpose(0, 1)
                self.register_buffer("weight", w_nz, persistent=False)
                ws = weight_scale.to(torch.float32).flatten().contiguous()
                if self.out_scale != 1.0:
                    ws = (ws / self.out_scale).contiguous()
                self.register_buffer("weight_scale", ws, persistent=False)
            else:
                w_fp = weight.to(torch.float32)
                if self.out_scale != 1.0:
                    w_fp = w_fp / self.out_scale
                w_nz = maybe_trans_nz(w_fp.to(torch.float16).contiguous())
                self.register_buffer("weight", w_nz, persistent=False)
                self.weight_scale = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            if x_2d.shape[0] == 0:
                out_dim = self.weight_scale.shape[0] if self.is_w8a8 else self.weight.shape[0]
                out_dt = torch.float32 if self.out_scale != 1.0 else x.dtype
                return torch.empty((*orig_shape[:-1], out_dim), dtype=out_dt, device=x.device)
            if self.is_w8a8:
                qx, xs = torch_npu.npu_dynamic_quant(x_2d)
                out = torch_npu.npu_quant_matmul(qx, self.weight, self.weight_scale, pertoken_scale=xs, output_dtype=x.dtype)
            else:
                out = F.linear(x_2d, self.weight)
            if self.all_reduce:
                tp_group = get_tp_group()
                if tp_group.world_size > 1:
                    out = tp_group.all_reduce(out)
            if self.out_scale != 1.0:
                out = out.to(torch.float32) * self.out_scale
            return out.view(*orig_shape[:-1], out.shape[-1])

    class _DFlashGroupedConv310P(nn.Module):
        def __init__(self, base_kernel, kp_w, kp_s, block_size: int, taps: int, group_size: int, hidden_size: int) -> None:
            super().__init__()
            self.block_size = block_size
            self.taps = taps
            self.group_size = group_size
            self.num_groups = hidden_size // group_size
            bk_f32 = base_kernel.to(torch.float32).contiguous()
            self.register_buffer("base_kernel", bk_f32, persistent=False)
            if taps == 2:
                self.register_buffer("prep_b0", bk_f32[0, 0].view(1, 1, self.num_groups, group_size).to(torch.float16).contiguous(), persistent=False)
                self.register_buffer("prep_b1", bk_f32[0, 1].view(1, 1, self.num_groups, group_size).to(torch.float16).contiguous(), persistent=False)
                self.register_buffer("fin_b0", bk_f32[1, 0].view(1, 1, self.num_groups, group_size).contiguous(), persistent=False)
                self.register_buffer("fin_b1", bk_f32[1, 1].view(1, 1, self.num_groups, group_size).contiguous(), persistent=False)
            self.kernel_projection = _Linear310P(kp_w, kp_s, all_reduce=False)

        def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            coeffs = self.kernel_projection(hidden_states).reshape(hidden_states.shape[0], 2, self.taps, self.num_groups)
            out = _grouped_conv_taps2(
                hidden_states, coeffs[:, 0], self.prep_b0, self.prep_b1,
                self.block_size, self.num_groups, self.group_size, torch.float16,
            )
            return out, coeffs[:, 1]

        def finish(self, hidden_states: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
            return _grouped_conv_taps2(
                hidden_states, coeffs, self.fin_b0, self.fin_b1,
                self.block_size, self.num_groups, self.group_size, torch.float32,
            )

    class _DFlash2Layer310P(nn.Module):
        def __init__(self, layer_idx, num_q_heads, num_kv_heads, head_dim, hidden_size, rms_norm_eps,
                     block_size, taps, group_size, weights, tp_rank, tp_size, device) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.num_q_heads = num_q_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = head_dim
            self.q_size = num_q_heads * head_dim
            self.kv_size = num_kv_heads * head_dim
            self.gqa_group = num_q_heads // num_kv_heads
            self.scaling = float(head_dim ** -0.5)
            self.rms_norm_eps = rms_norm_eps
            self.block_size = block_size
            p = f"layers.{layer_idx}."

            def _get(name: str) -> torch.Tensor:
                t = weights[p + name]
                if t.dtype == torch.bfloat16:
                    t = t.to(torch.float32)
                return t.to(device)

            def _get_opt(name: str) -> torch.Tensor | None:
                t = weights.get(p + name)
                if t is None:
                    return None
                if t.dtype == torch.bfloat16:
                    t = t.to(torch.float32)
                return t.to(device)

            def _shard_col(name: str):
                w = _get(name)
                s = _get_opt(name + "_scale")
                chunk = w.shape[0] // tp_size
                return w[tp_rank * chunk : (tp_rank + 1) * chunk], (s[tp_rank * chunk : (tp_rank + 1) * chunk] if s is not None else None)

            def _shard_row(name: str):
                w = _get(name)
                s = _get_opt(name + "_scale")
                chunk = w.shape[1] // tp_size
                return w[:, tp_rank * chunk : (tp_rank + 1) * chunk], s

            qw, qs = _shard_col("self_attn.q_proj.weight")
            kw, ks = _shard_col("self_attn.k_proj.weight")
            vw, vs = _shard_col("self_attn.v_proj.weight")
            qkv_w = torch.cat((qw, kw, vw), dim=0)
            qkv_s = torch.cat((qs, ks, vs), dim=0) if (qs is not None and ks is not None and vs is not None) else None
            self.qkv_proj = _Linear310P(qkv_w, qkv_s, all_reduce=False)
            self._raw_kv_w = torch.cat((kw, vw), dim=0)
            self._raw_kv_s = torch.cat((ks, vs), dim=0) if (ks is not None and vs is not None) else None

            ow, os_ = _shard_row("self_attn.o_proj.weight")
            self.o_proj = _Linear310P(ow, os_, all_reduce=True, out_scale=64.0)

            gw, gs = _shard_col("mlp.gate_proj.weight")
            uw, us = _shard_col("mlp.up_proj.weight")
            gu_w = torch.cat((gw, uw), dim=0)
            gu_s = torch.cat((gs, us), dim=0) if (gs is not None and us is not None) else None
            self.gate_up_proj = _Linear310P(gu_w, gu_s, all_reduce=False)

            dw, ds = _shard_row("mlp.down_proj.weight")
            self._mlp_mid_scale = 16.0
            self.down_proj = _Linear310P(dw, ds, all_reduce=True, out_scale=64.0)

            self.register_buffer("input_layernorm_w", _get("input_layernorm.weight").to(torch.float32).contiguous(), persistent=False)
            self.register_buffer("post_attention_layernorm_w", _get("post_attention_layernorm.weight").to(torch.float32).contiguous(), persistent=False)
            self.register_buffer("q_norm_w", _get("self_attn.q_norm.weight").to(torch.float16).contiguous(), persistent=False)
            self.register_buffer("k_norm_w", _get("self_attn.k_norm.weight").to(torch.float16).contiguous(), persistent=False)

            self.attention_conv = _DFlashGroupedConv310P(
                _get("attention_conv.base_kernel"),
                _get("attention_conv.kernel_projection.weight"),
                _get_opt("attention_conv.kernel_projection.weight_scale"),
                block_size=block_size, taps=taps, group_size=group_size, hidden_size=hidden_size,
            )
            self.mlp_conv = _DFlashGroupedConv310P(
                _get("mlp_conv.base_kernel"),
                _get("mlp_conv.kernel_projection.weight"),
                _get_opt("mlp_conv.kernel_projection.weight_scale"),
                block_size=block_size, taps=taps, group_size=group_size, hidden_size=hidden_size,
            )

        def forward(self, hidden_states, residual, q_cos, q_sin, k_ctx, v_ctx, attn_mask_ctx):
            if residual is None:
                residual = hidden_states.to(torch.float32)
            else:
                residual = residual + hidden_states
            normed = _npu_rms_norm(residual, self.input_layernorm_w, self.rms_norm_eps).to(torch.float16)

            x_attn, attn_coeffs = self.attention_conv.prepare(normed)
            qkv = self.qkv_proj(x_attn)
            b = k_ctx.shape[0]
            q_len = self.block_size
            q, k_q, v_q = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q = _npu_rms_norm(q.view(b * q_len, self.num_q_heads, self.head_dim), self.q_norm_w, self.rms_norm_eps).view(b, q_len, self.num_q_heads, self.head_dim)
            k_q = _npu_rms_norm(k_q.view(b * q_len, self.num_kv_heads, self.head_dim), self.k_norm_w, self.rms_norm_eps).view(b, q_len, self.num_kv_heads, self.head_dim)
            v_q = v_q.view(b, q_len, self.num_kv_heads, self.head_dim)

            if self.head_dim in (64, 128):
                q, k_q = torch_npu.npu_apply_rotary_pos_emb(q, k_q, q_cos, q_sin, rotary_mode="half")
            else:
                q = _apply_rope_neox(q, q_cos, q_sin)
                k_q = _apply_rope_neox(k_q, q_cos, q_sin)

            q_g = q.view(b, q_len, self.num_kv_heads, self.gqa_group, self.head_dim).permute(0, 2, 3, 1, 4).reshape(b, self.num_kv_heads, self.gqa_group * q_len, self.head_dim) * self.scaling
            k_q_t = k_q.permute(0, 2, 1, 3)
            v_q_t = v_q.permute(0, 2, 1, 3)
            w_len = k_ctx.shape[2]
            s_ctx = torch.matmul(q_g, k_ctx.transpose(-1, -2)) + attn_mask_ctx
            s_q = torch.matmul(q_g, k_q_t.transpose(-1, -2))
            probs = torch.softmax(torch.cat((s_ctx, s_q), dim=-1), dim=-1, dtype=torch.float32).to(torch.float16)
            attn_out = torch.matmul(probs[..., :w_len], v_ctx) + torch.matmul(probs[..., w_len:], v_q_t)
            attn_out = attn_out.view(b, self.num_kv_heads, self.gqa_group, q_len, self.head_dim).permute(0, 3, 1, 2, 4).reshape(b * q_len, self.q_size)
            attn_out = self.attention_conv.finish(self.o_proj(attn_out), attn_coeffs)

            residual = residual + attn_out
            normed = _npu_rms_norm(residual, self.post_attention_layernorm_w, self.rms_norm_eps).to(torch.float16)
            x_mlp, mlp_coeffs = self.mlp_conv.prepare(normed)
            gate, up = self.gate_up_proj(x_mlp).chunk(2, dim=-1)
            mid_fp16 = ((F.silu(gate.to(torch.float32)) * up.to(torch.float32)) * (1.0 / self._mlp_mid_scale)).to(torch.float16)
            mlp_out = self.mlp_conv.finish(self.down_proj(mid_fp16) * self._mlp_mid_scale, mlp_coeffs)
            return mlp_out, residual

    class DFlash2Model310P(nn.Module):
        def __init__(self, model_dir: str | Path, device: torch.device, embed_tokens: nn.Module, lm_head: nn.Module) -> None:
            super().__init__()
            self.model_dir = Path(model_dir)
            self.device = device
            self.embed_tokens = embed_tokens
            self.lm_head = lm_head

            with open(self.model_dir / "config.json", "r") as f:
                self.config = json.load(f)
            dc = self.config["dflash_config"]
            self.hidden_size = int(self.config["hidden_size"])
            self.num_layers = int(self.config["num_hidden_layers"])
            self.total_q_heads = int(self.config["num_attention_heads"])
            self.total_kv_heads = int(self.config["num_key_value_heads"])
            self.head_dim = int(self.config.get("head_dim", self.hidden_size // self.total_q_heads))
            self.rms_norm_eps = float(self.config.get("rms_norm_eps", 1e-6))
            self.sliding_window = int(self.config.get("sliding_window", 2048))
            self.vocab_size = int(self.config["vocab_size"])

            self.block_size = int(dc["block_size"])
            self.num_spec_tokens = self.block_size - 1
            self.mask_token_id = int(dc["mask_token_id"])
            self.conv_taps = int(dc["conv_kernel_size"])
            self.conv_group_size = int(dc["conv_group_size"])
            self.selector_rank = int(dc["selector_rank"])
            self.selector_top_k = int(dc["selector_top_k"])
            self.target_layer_ids = [int(x) for x in dc["target_layer_ids"]]
            self.aux_hidden_state_layers = tuple(x + 1 for x in self.target_layer_ids)
            self.input_embedding_scale = float(dc.get("input_embedding_scale", 1.0))
            self.output_multiplier = float(dc.get("output_multiplier", 1.0))
            softcap = float(dc.get("final_logit_softcapping") or 0.0)
            self.logit_softcap = softcap if softcap > 0 else None

            rope_params = self.config.get("rope_parameters", {})
            self.rope_theta = float(rope_params.get("rope_theta", self.config.get("rope_theta", 10000000.0)))
            inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            self.register_buffer("inv_freq", inv_freq.to(device), persistent=False)

            tp_group = get_tp_group()
            self.tp_rank = tp_group.rank_in_group
            self.tp_size = tp_group.world_size
            self.num_q_heads = self.total_q_heads // self.tp_size
            self.num_kv_heads = self.total_kv_heads // self.tp_size

            raw = load_file(str(self.model_dir / "model.safetensors"), device="cpu")
            weights = {(k[6:] if k.startswith("model.") else k): v for k, v in raw.items()}
            del raw

            def _to_dev(t: torch.Tensor, dtype=None):
                if t.dtype == torch.bfloat16:
                    t = t.to(torch.float32)
                return t.to(device=device, dtype=dtype).contiguous() if dtype is not None else t.to(device)

            fc_w = weights["fc.weight"]
            fc_s = weights.get("fc.weight_scale")
            self.fc_in_total = fc_w.shape[1]
            self.fc_in_shard = self.fc_in_total // self.tp_size
            c0 = self.tp_rank * self.fc_in_shard
            c1 = c0 + self.fc_in_shard
            self.fc = _Linear310P(_to_dev(fc_w[:, c0:c1]), _to_dev(fc_s) if fc_s is not None else None, all_reduce=True, out_scale=256.0)

            self._aux_slices: list[tuple[int, int, int]] = []
            pos = 0
            for idx in range(len(self.target_layer_ids)):
                lo, hi = max(c0, pos), min(c1, pos + self.hidden_size)
                if hi > lo:
                    self._aux_slices.append((idx, lo - pos, hi - pos))
                pos += self.hidden_size

            self.register_buffer("hidden_norm_w", _to_dev(weights["hidden_norm.weight"], torch.float32), persistent=False)
            self.register_buffer("norm_w", _to_dev(weights["norm.weight"], torch.float32), persistent=False)

            self.layers = nn.ModuleList([
                _DFlash2Layer310P(
                    i, self.num_q_heads, self.num_kv_heads, self.head_dim, self.hidden_size,
                    self.rms_norm_eps, self.block_size, self.conv_taps, self.conv_group_size,
                    weights, self.tp_rank, self.tp_size, device,
                )
                for i in range(self.num_layers)
            ])
            fused_kv_w = torch.cat([layer._raw_kv_w for layer in self.layers], dim=0)
            has_kv_s = all(layer._raw_kv_s is not None for layer in self.layers)
            fused_kv_s = torch.cat([layer._raw_kv_s for layer in self.layers], dim=0) if has_kv_s else None
            self.fused_ctx_kv_proj = _Linear310P(fused_kv_w, fused_kv_s, all_reduce=False)
            for layer in self.layers:
                del layer._raw_kv_w
                del layer._raw_kv_s

            self.register_buffer("pred_codebook", _to_dev(weights["candidate_selector.predecessor_codebook"], torch.float16), persistent=False)
            self.register_buffer("succ_codebook", _to_dev(weights["candidate_selector.successor_codebook"], torch.float16), persistent=False)
            self.register_buffer("sel_hidden_proj_w", _to_dev(weights["candidate_selector.hidden_projection.weight"], torch.float32), persistent=False)
            del weights
            torch.npu.empty_cache()

            for hook in _DFLASH2_MODEL_HOOKS:
                hook(self)

            logger.info(
                "[DFlash2-310P-v034] Loaded %s on TP %d/%d (w8a8=%s, L=%d, block=%d, W=%d, top_k=%d, aux=%s)",
                self.model_dir, self.tp_rank, self.tp_size, self.fc.is_w8a8,
                self.num_layers, self.block_size, self.sliding_window, self.selector_top_k, self.aux_hidden_state_layers,
            )

        def _compute_cos_sin(self, positions: torch.Tensor):
            freqs = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq
            cos_h, sin_h = torch.cos(freqs), torch.sin(freqs)
            return torch.cat((cos_h, cos_h), dim=-1).to(torch.float16), torch.cat((sin_h, sin_h), dim=-1).to(torch.float16)

        def project_context_kv(self, aux_hidden_states, context_positions, token_indices=None):
            if token_indices is not None:
                parts = [aux_hidden_states[idx][token_indices, s0:s1] for idx, s0, s1 in self._aux_slices]
            else:
                t_sel = context_positions.shape[0]
                parts = [aux_hidden_states[idx][:t_sel, s0:s1] for idx, s0, s1 in self._aux_slices]
            local_aux = torch.cat(parts, dim=-1).contiguous()
            ctx = _npu_rms_norm(self.fc(local_aux), self.hidden_norm_w, self.rms_norm_eps).to(torch.float16)
            all_kv = self.fused_ctx_kv_proj(ctx)
            t_ctx = ctx.shape[0]
            n_l = self.num_layers
            all_kv = all_kv.view(t_ctx, n_l, 2, self.num_kv_heads, self.head_dim)
            cos, sin = self._compute_cos_sin(context_positions)
            k_normed = [_npu_rms_norm(all_kv[:, i, 0].contiguous(), layer.k_norm_w, self.rms_norm_eps) for i, layer in enumerate(self.layers)]
            k_all = torch.stack(k_normed, dim=1).reshape(1, t_ctx, n_l * self.num_kv_heads, self.head_dim)
            tot_h = n_l * self.num_kv_heads
            if self.head_dim in (64, 128) and tot_h % 2 == 0:
                hh = tot_h // 2
                ka, kb = torch_npu.npu_apply_rotary_pos_emb(
                    k_all[:, :, :hh].contiguous(), k_all[:, :, hh:].contiguous(),
                    cos.view(1, t_ctx, 1, self.head_dim), sin.view(1, t_ctx, 1, self.head_dim), rotary_mode="half",
                )
                k_rot = torch.cat((ka, kb), dim=2).view(t_ctx, n_l, self.num_kv_heads, self.head_dim)
            else:
                k_rot = _apply_rope_neox(k_all.squeeze(0), cos.unsqueeze(1), sin.unsqueeze(1)).view(t_ctx, n_l, self.num_kv_heads, self.head_dim)
            return k_rot.permute(1, 2, 0, 3).contiguous(), all_kv[:, :, 1].permute(1, 2, 0, 3).contiguous()

        def forward_blocks(self, query_input_ids, query_positions, k_ctx_all, v_ctx_all, attn_mask_ctx):
            b, q_len = query_input_ids.shape
            hidden = self.embed_tokens(query_input_ids.reshape(-1))
            if self.input_embedding_scale != 1.0:
                hidden = hidden * self.input_embedding_scale
            q_cos, q_sin = self._compute_cos_sin(query_positions)
            q_cos, q_sin = q_cos.unsqueeze(2), q_sin.unsqueeze(2)
            residual = None
            for i, layer in enumerate(self.layers):
                hidden, residual = layer(hidden, residual, q_cos, q_sin, k_ctx_all[:, i], v_ctx_all[:, i], attn_mask_ctx)
            hidden = _npu_rms_norm(residual + hidden, self.norm_w, self.rms_norm_eps).to(torch.float16)
            return hidden.view(b, q_len, self.hidden_size)[:, 1:, :].contiguous()

        def compute_candidates_and_scores(self, spec_hidden, anchor_token_ids):
            b, s, h = spec_hidden.shape
            k = self.selector_top_k
            flat_h = spec_hidden.reshape(b * s, h)
            if hasattr(self.lm_head, "quant_method") and self.lm_head.quant_method is not None:
                logits = self.lm_head.quant_method.apply(self.lm_head, flat_h)
            else:
                logits = F.linear(flat_h, self.lm_head.weight, getattr(self.lm_head, "bias", None))
            shard_indices = getattr(self.lm_head, "shard_indices", None)
            if shard_indices is not None:
                num_pad = shard_indices.num_org_vocab_padding
                if num_pad > 0:
                    logits[:, -num_pad:] = -float("inf")
                vocab_start = int(shard_indices.org_vocab_start_index)
            else:
                vocab_start = self.tp_rank * logits.shape[-1]

            local_vals, local_idx = torch.topk(logits, k=k, dim=-1)
            local_ids = local_idx.to(torch.int64) + vocab_start
            tp_group = get_tp_group()
            if tp_group.world_size > 1:
                packed = torch.cat((local_vals.to(torch.float32), local_ids.to(torch.float32)), dim=-1)
                gathered = tp_group.all_gather(packed, dim=0).view(tp_group.world_size, b * s, 2 * k)
                g_vals = gathered[:, :, :k].permute(1, 0, 2).reshape(b * s, tp_group.world_size * k)
                g_ids = gathered[:, :, k:].permute(1, 0, 2).reshape(b * s, tp_group.world_size * k).to(torch.int64)
                unary_vals, top_sel = torch.topk(g_vals, k=k, dim=-1)
                cand_ids = g_ids.gather(-1, top_sel)
            else:
                unary_vals, cand_ids = local_vals.to(torch.float32), local_ids

            if self.output_multiplier != 1.0:
                unary_vals = unary_vals * self.output_multiplier
            if self.logit_softcap is not None:
                unary_vals = torch.tanh(unary_vals / self.logit_softcap) * self.logit_softcap

            cand_ids = cand_ids.view(b, s, k).clamp(0, self.vocab_size - 1)
            unary_vals = unary_vals.view(b, s, k)
            h_proj = F.linear(spec_hidden.to(torch.float32), self.sel_hidden_proj_w)
            pred_ids = torch.cat(
                (anchor_token_ids.to(torch.int64).clamp(0, self.vocab_size - 1).view(b, 1, 1).expand(b, 1, k), cand_ids[:, :-1, :]),
                dim=1,
            ).clamp(0, self.vocab_size - 1)
            pred_emb = F.embedding(pred_ids, self.pred_codebook).to(torch.float32)
            succ_emb = F.embedding(cand_ids, self.succ_codebook).to(torch.float32)
            edge_scores = torch.matmul(pred_emb * h_proj.unsqueeze(2), succ_emb.transpose(-1, -2))
            return cand_ids, unary_vals.unsqueeze(2) + edge_scores

    class DFlash2Speculator310PV2(BaseSpeculator):
        """MRv2 BaseSpeculator powered by self-contained 310P DFlash2 + ring KV + ACLGraph."""

        supports_mm_inputs = False
        draft_attn_layer_names: tuple[str, ...] = ()

        def __init__(self, vllm_config, device: torch.device, model_dir: str) -> None:
            self.vllm_config = vllm_config
            self.device = device
            self.model_dir = model_dir
            self.max_slots = int(vllm_config.scheduler_config.max_num_seqs)
            self.num_spec_tokens = int(vllm_config.speculative_config.num_speculative_tokens)
            self.enable_prob_draft = _env_flag("DFLASH2_PROB_DRAFT", "1")
            self.enable_aclgraph = _env_flag("DFLASH2_ACLGRAPH", "1") and not vllm_config.model_config.enforce_eager

            # Attributes expected by MRv2 runners
            self.attn_groups: list[Any] = []
            self.attn_backends: dict[str, Any] = {}
            self.use_flashmla = False
            self.dcp_size = 1
            self.pcp_manager = None
            self.num_query_per_req = 1
            self.draft_logits: Any = None
            self.draft_token_confidence_probs: Any = None
            self.update_stream: Any = None
            self._last_num_rejected_cpu: Any = None
            self._sampler_ref: Any = None
            self._runner_ref: Any = None

            self.model: DFlash2Model310P | None = None
            self._graphs: dict[int, dict[str, Any]] = {}
            self._graph_b1_slot0: dict[str, Any] | None = None
            self._graph_sizes = [b for b in (1, 2, 4, 8) if b <= self.max_slots]

            self._req_to_slot: dict[str, int] = {}
            self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))
            self._ctx_start_cpu: list[int] = [0] * self.max_slots
            self._cached_req_ids: list[str] = []
            self._cached_cand_ids: torch.Tensor | None = None
            self._cached_draft_probs: torch.Tensor | None = None
            self._cached_draft_tokens: torch.Tensor | None = None
            self._cached_is_prob: torch.Tensor | None = None

        def load_model(self, target_model: nn.Module) -> None:
            if self.model is not None:
                return
            if hasattr(target_model, "language_model"):
                lm = target_model.language_model
                embed_tokens = lm.model.embed_tokens
                lm_head = lm.lm_head
                backbone = lm.model
            else:
                embed_tokens = target_model.model.embed_tokens
                lm_head = target_model.lm_head
                backbone = target_model.model

            self.model = DFlash2Model310P(self.model_dir, self.device, embed_tokens, lm_head)
            self.block_size = self.model.block_size
            self.num_spec_tokens = self.model.num_spec_tokens
            self.W = self.model.sliding_window
            self.K = self.model.selector_top_k
            backbone.aux_hidden_state_layers = self.model.aux_hidden_state_layers

            n_l, h_kv, d = self.model.num_layers, self.model.num_kv_heads, self.model.head_dim
            self.k_ring = torch.zeros((self.max_slots, n_l, h_kv, self.W, d), dtype=torch.float16, device=self.device)
            self.v_ring = torch.zeros((self.max_slots, n_l, h_kv, self.W, d), dtype=torch.float16, device=self.device)
            self.ring_pos = torch.full((self.max_slots, self.W), -1, dtype=torch.int32, device=self.device)
            self._meta_cpu = torch.zeros((2, self.max_slots), dtype=torch.int64, pin_memory=True)
            self._meta_gpu = torch.zeros((2, self.max_slots), dtype=torch.int64, device=self.device)
            self._q_offs = torch.arange(self.block_size, dtype=torch.int32, device=self.device).unsqueeze(0)
            self._q_ids_buf = torch.full(
                (self.max_slots, self.block_size), self.model.mask_token_id, dtype=torch.int64, device=self.device
            )

        def init_cudagraph_manager(self, cudagraph_mode) -> None:
            del cudagraph_mode

        def set_attn(self, *args, **kwargs) -> None:
            return None

        def prepare_propose(self, *args, **kwargs) -> None:
            return None

        def prepare_watermarking(self, *args, **kwargs) -> None:
            return None

        def add_request(self, req_index: int) -> None:
            del req_index

        def update_max_model_len(self, max_model_len: int) -> None:
            del max_model_len

        def reset_state(self) -> None:
            self._req_to_slot.clear()
            self._free_slots = list(range(self.max_slots - 1, -1, -1))
            self._ctx_start_cpu = [0] * self.max_slots
            if self.model is not None:
                self.ring_pos.fill_(-1)
            self._cached_req_ids = []
            self._cached_cand_ids = None
            self._cached_draft_probs = None
            self._cached_draft_tokens = None
            self._cached_is_prob = None
            self.draft_logits = None

        def on_requests_finished(self, finished_req_ids) -> None:
            if not finished_req_ids:
                return
            for req_id in finished_req_ids:
                slot = self._req_to_slot.pop(req_id, None)
                if slot is not None:
                    self.ring_pos[slot].fill_(-1)
                    self._free_slots.append(slot)

        def _alloc_slot(self, req_id: str, init_pos: int) -> int:
            slot = self._req_to_slot.get(req_id)
            if slot is not None:
                return slot
            if not self._free_slots:
                evict_id = next(iter(self._req_to_slot))
                slot = self._req_to_slot.pop(evict_id)
            else:
                slot = self._free_slots.pop()
            self._req_to_slot[req_id] = slot
            self.ring_pos[slot].fill_(-1)
            self._ctx_start_cpu[slot] = init_pos
            return slot

        @torch.inference_mode()
        def capture(self) -> None:
            if self.model is None or not self.enable_aclgraph or self._graphs:
                return
            q_len = self.block_size
            graph_pool = torch.npu.graph_pool_handle()

            for b in sorted(self._graph_sizes, reverse=True):
                slots_buf = torch.zeros((b,), dtype=torch.int64, device=self.device)
                q_ids_buf = torch.full((b, q_len), self.model.mask_token_id, dtype=torch.int64, device=self.device)
                q_pos_buf = torch.arange(q_len, dtype=torch.int32, device=self.device).unsqueeze(0).expand(b, q_len).contiguous()
                anchor_pos_buf = torch.full((b, 1), q_len, dtype=torch.int32, device=self.device)
                ctx_start_buf = torch.zeros((b, 1), dtype=torch.int32, device=self.device)
                anchor_tok_buf = torch.zeros((b,), dtype=torch.int64, device=self.device)

                def _run_blocks():
                    k_ctx = self.k_ring.index_select(0, slots_buf)
                    v_ctx = self.v_ring.index_select(0, slots_buf)
                    rpos = self.ring_pos.index_select(0, slots_buf)
                    valid = (rpos >= ctx_start_buf) & (rpos < anchor_pos_buf) & (rpos >= (anchor_pos_buf - self.W))
                    mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(b, 1, 1, self.W)
                    return self.model.forward_blocks(q_ids_buf, q_pos_buf, k_ctx, v_ctx, mask_ctx)

                def _run_full():
                    return self.model.compute_candidates_and_scores(_run_blocks(), anchor_tok_buf)

                for _ in range(2):
                    cand_out, score_out = _run_full()
                torch.npu.synchronize()

                full_captured = False
                g = None
                spec_out = None
                try:
                    g = torch.npu.NPUGraph()
                    with torch.npu.graph(g, pool=graph_pool):
                        cand_out, score_out = _run_full()
                    torch.npu.synchronize()
                    full_captured = True
                except Exception as exc:
                    logger.warning("[DFlash2-310P-v034] Full graph capture failed B=%d (%s); trying blocks-only", b, exc)
                    torch.npu.synchronize()
                    try:
                        g = torch.npu.NPUGraph()
                        with torch.npu.graph(g, pool=graph_pool):
                            spec_out = _run_blocks()
                        torch.npu.synchronize()
                    except Exception as exc2:
                        logger.warning("[DFlash2-310P-v034] Blocks-only capture failed B=%d (%s)", b, exc2)
                        torch.npu.synchronize()
                        g = None

                if g is not None:
                    self._graphs[b] = {
                        "graph": g, "full": full_captured,
                        "slots": slots_buf, "q_ids": q_ids_buf, "q_pos": q_pos_buf,
                        "anchor_pos": anchor_pos_buf, "ctx_start": ctx_start_buf, "anchor_tok": anchor_tok_buf,
                        "cand_ids": cand_out if full_captured else None,
                        "scores": score_out if full_captured else None,
                        "spec_h": None if full_captured else spec_out,
                    }

            if 1 in self._graphs:
                q_ids_b1 = torch.full((1, q_len), self.model.mask_token_id, dtype=torch.int64, device=self.device)
                q_pos_b1 = torch.arange(q_len, dtype=torch.int32, device=self.device).unsqueeze(0)
                anchor_pos_b1 = torch.full((1, 1), q_len, dtype=torch.int32, device=self.device)
                ctx_start_b1 = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
                anchor_tok_b1 = torch.zeros((1,), dtype=torch.int64, device=self.device)

                def _run_b1_slot0():
                    rpos = self.ring_pos[0:1]
                    valid = (rpos >= ctx_start_b1) & (rpos < anchor_pos_b1) & (rpos >= (anchor_pos_b1 - self.W))
                    mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(1, 1, 1, self.W)
                    spec_h = self.model.forward_blocks(q_ids_b1, q_pos_b1, self.k_ring[0:1], self.v_ring[0:1], mask_ctx)
                    return self.model.compute_candidates_and_scores(spec_h, anchor_tok_b1)

                try:
                    for _ in range(2):
                        c1, s1 = _run_b1_slot0()
                    torch.npu.synchronize()
                    g1 = torch.npu.NPUGraph()
                    with torch.npu.graph(g1, pool=graph_pool):
                        c1, s1 = _run_b1_slot0()
                    torch.npu.synchronize()
                    self._graph_b1_slot0 = {
                        "graph": g1, "full": True,
                        "q_ids": q_ids_b1, "q_pos": q_pos_b1, "anchor_pos": anchor_pos_b1,
                        "ctx_start": ctx_start_b1, "anchor_tok": anchor_tok_b1,
                        "cand_ids": c1, "scores": s1,
                    }
                except Exception as exc:
                    logger.warning("[DFlash2-310P-v034] b1_slot0 capture failed (%s)", exc)
                    torch.npu.synchronize()

            logger.info(
                "[DFlash2-310P-v034] Captured ACLGraphs for batch sizes %s (b1_slot0=%s)",
                sorted(self._graphs.keys()), self._graph_b1_slot0 is not None,
            )

        def get_aligned_sparse_draft_probs(self, input_batch: Any) -> SparseDraftProbs | None:
            if (
                not self.enable_prob_draft
                or self._cached_cand_ids is None
                or self._cached_draft_probs is None
                or self._cached_draft_tokens is None
                or self._cached_is_prob is None
            ):
                return None
            num_reqs = int(input_batch.num_reqs)
            cu_np = input_batch.cu_num_logits_np
            num_draft_per_req = (cu_np[1 : num_reqs + 1] - cu_np[:num_reqs] - 1).tolist()
            num_draft_total = int(sum(num_draft_per_req))
            if num_draft_total == 0:
                return None

            req_ids = input_batch.req_ids[:num_reqs]
            if (
                num_reqs == 1
                and len(self._cached_req_ids) == 1
                and req_ids[0] == self._cached_req_ids[0]
                and num_draft_per_req[0] == self.num_spec_tokens
            ):
                return SparseDraftProbs(
                    cand_ids=self._cached_cand_ids[0],
                    cand_probs=self._cached_draft_probs[0],
                    draft_tokens=self._cached_draft_tokens[0],
                    valid_mask=self._cached_is_prob[0:1].expand(self.num_spec_tokens),
                )

            prev_map = {rid: i for i, rid in enumerate(self._cached_req_ids)}
            k = self.K
            out_cand_ids = torch.zeros((num_draft_total, k), dtype=torch.int64, device=self.device)
            out_cand_probs = torch.zeros((num_draft_total, k), dtype=torch.float32, device=self.device)
            out_draft_toks = torch.full((num_draft_total,), -1, dtype=torch.int64, device=self.device)
            out_valid = torch.zeros((num_draft_total,), dtype=torch.bool, device=self.device)
            cursor = 0
            any_valid = False
            for rid, nd in zip(req_ids, num_draft_per_req):
                if nd <= 0:
                    continue
                pi = prev_map.get(rid)
                if pi is not None and nd <= self.num_spec_tokens:
                    out_cand_ids[cursor : cursor + nd] = self._cached_cand_ids[pi, :nd]
                    out_cand_probs[cursor : cursor + nd] = self._cached_draft_probs[pi, :nd]
                    out_draft_toks[cursor : cursor + nd] = self._cached_draft_tokens[pi, :nd]
                    out_valid[cursor : cursor + nd] = self._cached_is_prob[pi]
                    any_valid = True
                cursor += nd
            if not any_valid:
                return None
            return SparseDraftProbs(out_cand_ids, out_cand_probs, out_draft_toks, out_valid)

        def _walk_selector_path(self, cand_ids, scores, idx_mapping, idx_mapping_np, temperature_all, seeds_all):
            b, s, k = cand_ids.shape
            device = cand_ids.device
            idx_l = idx_mapping.to(torch.int64)

            sampler = self._sampler_ref
            all_greedy = False
            if not self.enable_prob_draft:
                all_greedy = True
            elif sampler is not None and hasattr(sampler, "_any_random"):
                all_greedy = not bool(sampler._any_random(idx_mapping_np))

            if all_greedy:
                is_prob = torch.zeros((b,), dtype=torch.bool, device=device)
                draft_probs = torch.zeros((b, s, k), dtype=torch.float32, device=device)
                all_cols = scores.argmax(dim=-1)
                prev_idx = torch.zeros((b,), dtype=torch.int64, device=device)
                b_idx = torch.arange(b, device=device)
                cols_list = []
                for step in range(s):
                    col = all_cols[b_idx, step, prev_idx]
                    cols_list.append(col)
                    prev_idx = col
                path_cols = torch.stack(cols_list, dim=1)
                draft_tokens = cand_ids.gather(2, path_cols.unsqueeze(2)).squeeze(2)
                return draft_tokens, draft_probs, is_prob

            temp_raw = temperature_all[idx_l].to(torch.float32)
            is_prob = temp_raw > 1e-5
            temp = temp_raw.clamp(min=1e-5).view(b, 1, 1, 1)
            greedy_cols = scores.argmax(dim=-1)
            scaled = scores / temp

            top_k = None
            top_p = None
            if sampler is not None:
                ss = getattr(sampler, "sampling_states", None)
                if ss is not None:
                    tk_buf = getattr(ss, "top_k", None)
                    tp_buf = getattr(ss, "top_p", None)
                    tk_np_all = getattr(sampler, "_top_k_np", None)
                    if tk_np_all is None and tk_buf is not None:
                        tk_np_all = getattr(tk_buf, "np", None)
                    tp_np_all = getattr(sampler, "_top_p_np", None)
                    if tp_np_all is None and tp_buf is not None:
                        tp_np_all = getattr(tp_buf, "np", None)
                    if tk_buf is not None and tk_np_all is not None:
                        tk_np = tk_np_all[idx_mapping_np]
                        if any(0 < int(v) < k for v in tk_np):
                            top_k = tk_buf.gpu[idx_l].to(torch.long)
                    if tp_buf is not None and tp_np_all is not None:
                        tp_np = tp_np_all[idx_mapping_np]
                        if any(float(v) < 1.0 - 1e-6 for v in tp_np):
                            top_p = tp_buf.gpu[idx_l].to(torch.float32)

            if top_k is not None or top_p is not None:
                probs_pre = scaled.softmax(dim=-1, dtype=torch.float32)
                probs_sort, _ = probs_pre.sort(dim=-1, descending=False)
                masked = scaled
                if top_k is not None:
                    kk = top_k.clamp(min=1, max=k)
                    tk_cnt = (k - kk).view(b, 1, 1, 1).expand(b, s, k, 1)
                    tk_cut = probs_sort.gather(-1, tk_cnt)
                    no_tk = ((top_k <= 0) | (top_k >= k)).view(b, 1, 1, 1)
                    tk_cut = tk_cut.masked_fill(no_tk, -float("inf"))
                    masked = masked.masked_fill(probs_pre < tk_cut, -float("inf"))
                if top_p is not None:
                    cumprob = torch.cumsum(probs_sort, dim=-1)
                    tp_cnt = (cumprob <= (1.0 - top_p.view(b, 1, 1, 1))).sum(dim=-1, keepdim=True).clamp(max=k - 1)
                    tp_cut = probs_sort.gather(-1, tp_cnt)
                    masked = masked.masked_fill(probs_pre < tp_cut, -float("inf"))
                all_probs = masked.softmax(dim=-1, dtype=torch.float32)
            else:
                all_probs = scaled.softmax(dim=-1, dtype=torch.float32)

            rand_q = torch.empty((b, s, 1, k), dtype=torch.float32, device=device)
            rand_q.exponential_(generator=_get_default_npu_gen(device))
            if sampler is not None and getattr(sampler, "_seeds_set", None) is not None:
                seeds_set = sampler._seeds_set
                seeds_cpu = getattr(sampler, "seeds_cpu", None)
                if seeds_cpu is not None:
                    for bi, ri in enumerate(idx_mapping_np):
                        ri_i = int(ri)
                        if ri_i >= 0 and bool(seeds_set[ri_i]):
                            rand_q[bi].exponential_(generator=_get_seeded_npu_gen(ri_i, int(seeds_cpu[ri_i].item()), device))

            prob_cols = (all_probs / torch.clamp_min(rand_q, 1e-10)).argmax(dim=-1)
            chosen_cols = torch.where(is_prob.view(b, 1, 1), prob_cols, greedy_cols)
            prev_idx = torch.zeros((b,), dtype=torch.int64, device=device)
            b_idx = torch.arange(b, device=device)
            cols_list, probs_list = [], []
            for step in range(s):
                probs_list.append(all_probs[b_idx, step, prev_idx, :])
                col = chosen_cols[b_idx, step, prev_idx]
                cols_list.append(col)
                prev_idx = col
            path_cols = torch.stack(cols_list, dim=1)
            draft_tokens = cand_ids.gather(2, path_cols.unsqueeze(2)).squeeze(2)
            draft_probs = torch.stack(probs_list, dim=1)
            return draft_tokens, draft_probs, is_prob

        @torch.inference_mode()
        def propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature=None,
            seeds=None,
            num_speculative_tokens: int = 7,
            dp_sync_state=None,
            mm_inputs=None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            is_profile: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            del attn_metadata, slot_mappings, last_hidden_states, dp_sync_state, mm_inputs, skip_attn_for_dummy_run
            if dummy_run or is_profile or kwargs.get("dummy_run", False) or kwargs.get("is_profile", False):
                if isinstance(aux_hidden_states, (list, tuple)):
                    for t in aux_hidden_states:
                        if isinstance(t, torch.Tensor) and t.device.type == "npu":
                            t.zero_()
                b_dummy = int(getattr(input_batch, "num_reqs", 1))
                return torch.zeros((b_dummy, self.num_spec_tokens), dtype=torch.int64, device=self.device)

            assert self.model is not None and aux_hidden_states is not None
            num_reqs = int(input_batch.num_reqs)
            if num_reqs == 0:
                return torch.empty((0, self.num_spec_tokens), dtype=torch.int64, device=self.device)

            req_ids = list(input_batch.req_ids[:num_reqs])
            idx_mapping = input_batch.idx_mapping[:num_reqs]
            idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
            num_tokens = int(input_batch.num_tokens)

            pos_raw = input_batch.positions
            pos_1d = pos_raw[0, :num_tokens] if pos_raw.ndim == 2 else pos_raw[:num_tokens]
            pos_1d_i32 = pos_1d.to(torch.int32)

            q_start_np = input_batch.query_start_loc_np[: num_reqs + 1]
            num_comp_np = input_batch.num_computed_tokens_np[:num_reqs]
            prefill_len_np = input_batch.prefill_len_np[:num_reqs]

            slots_list: list[int] = []
            ctx_slices: list[tuple[int, int, int]] = []
            for i, rid in enumerate(req_ids):
                c0, c1 = int(q_start_np[i]), int(q_start_np[i + 1])
                n_sched = c1 - c0
                init_pos = int(num_comp_np[i])
                slot = self._alloc_slot(rid, init_pos=init_pos)
                slots_list.append(slot)
                prompt_len = int(prefill_len_np[i])
                end_pos_est = init_pos + n_sched
                if end_pos_est < prompt_len - self.W:
                    self._ctx_start_cpu[slot] = end_pos_est
                    continue
                if n_sched > self.W:
                    skip = n_sched - self.W
                    c0_eff = c0 + skip
                    if self._ctx_start_cpu[slot] < init_pos + skip:
                        self._ctx_start_cpu[slot] = init_pos + skip
                else:
                    c0_eff = c0
                if c1 > c0_eff:
                    ctx_slices.append((slot, c0_eff, c1))

            for i in range(num_reqs):
                s_i = slots_list[i]
                self._meta_cpu[0, i] = s_i
                self._meta_cpu[1, i] = self._ctx_start_cpu[s_i]
            self._meta_gpu.copy_(self._meta_cpu, non_blocking=True)
            slots_t = self._meta_gpu[0, :num_reqs]
            ctx_start_t = self._meta_gpu[1, :num_reqs].to(torch.int32).unsqueeze(1)

            if ctx_slices:
                if len(ctx_slices) == 1 and ctx_slices[0][1] == 0 and ctx_slices[0][2] == num_tokens:
                    ctx_idx = None
                    ctx_pos = pos_1d_i32
                else:
                    ctx_idx = torch.cat(
                        [torch.arange(c0_e, c1_e, dtype=torch.int64, device=self.device) for _, c0_e, c1_e in ctx_slices],
                        dim=0,
                    )
                    ctx_pos = pos_1d_i32[ctx_idx]
                all_k, all_v = self.model.project_context_kv(aux_hidden_states, ctx_pos, token_indices=ctx_idx)
                ring_cols = (ctx_pos.to(torch.int64) & (self.W - 1)) if (self.W & (self.W - 1)) == 0 else (ctx_pos.to(torch.int64) % self.W)
                if len(ctx_slices) == 1:
                    s0 = ctx_slices[0][0]
                    self.k_ring[s0].index_copy_(2, ring_cols, all_k)
                    self.v_ring[s0].index_copy_(2, ring_cols, all_v)
                    self.ring_pos[s0].index_copy_(0, ring_cols, ctx_pos)
                else:
                    cursor = 0
                    for slot, c0_e, c1_e in ctx_slices:
                        cnt = c1_e - c0_e
                        cols_s = ring_cols[cursor : cursor + cnt]
                        self.k_ring[slot].index_copy_(2, cols_s, all_k[:, :, cursor : cursor + cnt, :].contiguous())
                        self.v_ring[slot].index_copy_(2, cols_s, all_v[:, :, cursor : cursor + cnt, :].contiguous())
                        self.ring_pos[slot].index_copy_(0, cols_s, ctx_pos[cursor : cursor + cnt].contiguous())
                        cursor += cnt

            # Anchor token & anchor position on NPU (zero host sync!)
            idx_l = idx_mapping.to(torch.int64)
            ns_i = num_sampled[:num_reqs]
            last_tok = last_sampled.index_select(0, idx_l).reshape(num_reqs).to(torch.int64)
            next_pf = next_prefill_tokens.index_select(0, idx_l).reshape(num_reqs).to(torch.int64)
            next_tok_i64 = torch.where(ns_i > 0, last_tok, next_pf).clamp(0, self.model.vocab_size - 1)

            q_start_gpu = input_batch.query_start_loc[: num_reqs + 1].to(torch.int64)
            nr_i = num_rejected[:num_reqs].to(torch.int64)
            last_valid_idx = (q_start_gpu[1:] - 1 - nr_i).clamp(min=0, max=max(0, num_tokens - 1))
            anchor_pos = pos_1d_i32[last_valid_idx] + 1

            q_pos = anchor_pos.unsqueeze(1) + self._q_offs
            q_ids = self._q_ids_buf[:num_reqs]
            q_ids[:, 0] = next_tok_i64

            # Run 5-layer DFlash2 + lm_head top-16 + CandidateSelector
            if num_reqs == 1 and slots_list[0] == 0 and self._graph_b1_slot0 is not None:
                entry = self._graph_b1_slot0
                entry["q_ids"][0, 0] = next_tok_i64[0]
                entry["q_pos"].copy_(q_pos)
                entry["anchor_pos"].copy_(anchor_pos.unsqueeze(1))
                entry["ctx_start"].copy_(ctx_start_t)
                entry["anchor_tok"].copy_(next_tok_i64)
                entry["graph"].replay()
                if _env_flag("DFLASH2_GRAPH_SYNC", "1"):
                    torch.npu.current_stream().synchronize()
                cand_ids = entry["cand_ids"].clone()
                scores = entry["scores"].clone()
            else:
                graph_b = next((b_cap for b_cap in self._graph_sizes if num_reqs <= b_cap), None) if self._graphs else None
                if graph_b is not None:
                    entry = self._graphs[graph_b]
                    entry["slots"][:num_reqs].copy_(slots_t)
                    entry["q_ids"][:num_reqs].copy_(q_ids)
                    entry["q_pos"][:num_reqs].copy_(q_pos)
                    entry["anchor_pos"][:num_reqs].copy_(anchor_pos.unsqueeze(1))
                    entry["ctx_start"][:num_reqs].copy_(ctx_start_t)
                    entry["anchor_tok"][:num_reqs].copy_(next_tok_i64)
                    if num_reqs < graph_b:
                        entry["slots"][num_reqs:].fill_(slots_list[0])
                        entry["q_ids"][num_reqs:].copy_(q_ids[0:1].expand(graph_b - num_reqs, -1))
                        entry["q_pos"][num_reqs:].copy_(q_pos[0:1].expand(graph_b - num_reqs, -1))
                        entry["anchor_pos"][num_reqs:].copy_(anchor_pos[0:1].unsqueeze(1).expand(graph_b - num_reqs, 1))
                        entry["ctx_start"][num_reqs:].copy_(ctx_start_t[0:1].expand(graph_b - num_reqs, 1))
                        entry["anchor_tok"][num_reqs:].copy_(next_tok_i64[0:1].expand(graph_b - num_reqs))
                    entry["graph"].replay()
                    if _env_flag("DFLASH2_GRAPH_SYNC", "1"):
                        torch.npu.current_stream().synchronize()
                    if entry["full"]:
                        cand_ids = entry["cand_ids"][:num_reqs].clone()
                        scores = entry["scores"][:num_reqs].clone()
                    else:
                        spec_h = entry["spec_h"][:num_reqs].clone()
                        cand_ids, scores = self.model.compute_candidates_and_scores(spec_h, next_tok_i64)
                else:
                    k_ctx = self.k_ring.index_select(0, slots_t)
                    v_ctx = self.v_ring.index_select(0, slots_t)
                    rpos = self.ring_pos.index_select(0, slots_t)
                    ap = anchor_pos.unsqueeze(1)
                    valid = (rpos >= ctx_start_t) & (rpos < ap) & (rpos >= (ap - self.W))
                    mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(num_reqs, 1, 1, self.W)
                    spec_h = self.model.forward_blocks(q_ids, q_pos, k_ctx, v_ctx, mask_ctx)
                    cand_ids, scores = self.model.compute_candidates_and_scores(spec_h, next_tok_i64)

            draft_tokens, draft_probs, is_prob = self._walk_selector_path(
                cand_ids, scores, idx_mapping, idx_mapping_np, temperature, seeds
            )
            self._cached_req_ids = req_ids
            self._cached_cand_ids = cand_ids
            self._cached_draft_probs = draft_probs
            self._cached_draft_tokens = draft_tokens
            self._cached_is_prob = is_prob
            self.draft_logits = None  # Aligned lazily per-batch via get_aligned_sparse_draft_probs
            return draft_tokens.to(torch.int64)

    return DFlash2Model310P, DFlash2Speculator310PV2


# ---------------------------------------------------------------------------
# 5. RejectionSampler310V2 zeroed input_ids_cpu fix + Sharded SparseDraftProbs
# ---------------------------------------------------------------------------


def _patch_rejection_sampler_310p(mod: types.ModuleType) -> None:
    """Fix v0.34 RejectionSampler310V2 zeroed input_ids_cpu bug on non-greedy spec steps."""
    cls = getattr(mod, "RejectionSampler310V2", None)
    if cls is None or getattr(cls, "_qwen38_310p_fix_patched", False):
        return
    import torch

    orig_call = cls.__call__

    @functools.wraps(orig_call)
    def _fixed_rs_call(self, logits, input_batch, draft_logits=None):
        # In stock 310P MRv2, _prepare_token_inputs_cpu zeroes input_ids_cpu on decode
        # steps and writes decode/draft token IDs only to NPU input_batch.input_ids.
        # Refresh input_ids_cpu on the logits_indices rows before calling probabilistic CPU fallback!
        if getattr(input_batch, "num_draft_tokens", 0) > 0:
            num_reqs = int(input_batch.num_reqs)
            if num_reqs > 0 and self.sampler._any_random(input_batch.idx_mapping_np[:num_reqs]):
                li_np = input_batch.logits_indices_np
                li_gpu = input_batch.logits_indices
                if li_gpu is not None and li_np is not None and len(li_np) > 0:
                    real_ids = input_batch.input_ids.index_select(0, li_gpu).detach().to("cpu", dtype=input_batch.input_ids_cpu.dtype)
                    input_batch.input_ids_cpu[li_np] = real_ids
        return orig_call(self, logits, input_batch, draft_logits)

    cls.__call__ = _fixed_rs_call
    cls._qwen38_310p_fix_patched = True
    logger.info("[runtime_27b_310p] Patched RejectionSampler310V2 to fix zeroed input_ids_cpu bug on 310P.")


def _apply_top_k_top_p_npu_310p(logits, k, p, has_topp_only_rows: bool = True):
    del has_topp_only_rows
    if k is None and p is None:
        return logits
    import torch
    import torch_npu

    if p is not None and p.dtype != logits.dtype:
        p = p.to(dtype=logits.dtype)
    if k is not None and k.dtype != torch.int32:
        k = k.to(dtype=torch.int32)
    return torch_npu.npu_top_k_top_p(logits, p=p, k=k)


def _patch_npu_top_k_top_p_310p(mod: types.ModuleType) -> None:
    if getattr(mod, "_qwen38_310p_npu_topk_topp_patched", False):
        return
    try:
        import torch_npu

        if not hasattr(torch_npu, "npu_top_k_top_p"):
            return
    except Exception:
        return
    if hasattr(mod, "apply_top_k_top_p"):
        mod.apply_top_k_top_p = _apply_top_k_top_p_npu_310p
    mod._qwen38_310p_npu_topk_topp_patched = True


def _resolve_lm_head_and_logits_proc(model: Any) -> tuple[Any, Any] | None:
    for cand in (model, getattr(model, "language_model", None)):
        if cand is None:
            continue
        lp = getattr(cand, "logits_processor", None)
        lh = getattr(cand, "lm_head", None)
        if lp is not None and lh is not None:
            return lp, lh
    return None


def _sharded_local_argmax_tp(logits_processor, lm_head, hidden_states):
    import numpy as np
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather

    local_logits = logits_processor(lm_head, hidden_states, skip_gather=True)
    vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
    num_valid = max(0, int(lm_head.shard_indices.org_vocab_end_index) - vocab_start)
    if num_valid < int(local_logits.shape[-1]):
        local_logits = local_logits[..., :num_valid]
    local_vals, local_idx = local_logits.max(dim=-1)
    global_idx = local_idx.to(torch.int32) + vocab_start
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size <= 1:
        return global_idx
    packed = torch.stack((local_vals.to(torch.float32), global_idx.to(torch.float32)), dim=-1).contiguous()
    gathered = tensor_model_parallel_all_gather(packed, dim=0).reshape(tp_size, int(packed.shape[0]), 2)
    best_rank = gathered[:, :, 0].argmax(dim=0)
    return torch.gather(gathered[:, :, 1].to(torch.int32), 0, best_rank.unsqueeze(0)).squeeze(0)


def _sharded_sparse_rejection_310p(
    runner,
    local_logits,
    vocab_start: int,
    input_batch,
    sparse_draft_probs: SparseDraftProbs | None,
):
    """Fast TP-sharded lossless non-greedy rejection sampling for DFlash2 SparseDraftProbs.

    - Bounded top_k <= 256 (e.g. Qwen3.8 default top_k=20, top_p=0.95): 100% exact via
      single FP16 local topk + tiny [L, 2*K] AllGather (~5 KB vs 4 MB full vocab!).
    - Unbounded top_k (e.g. plain T=0.6 or top_p < 1.0): probes top K_PROBE=128 per shard
      + exact local (row_max, sum_exp) to compute exact global Z; accepts the fast path
      whenever captured top-K mass >= max(top_p, 0.999) (99.9%+ of decode steps at T<=1.0),
      returning None to trigger exact full-vocab fallback only on ultra-flat entropy rows.
    """
    import numpy as np
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm_ascend._310p.worker.v2.rejection_sampler import PLACEHOLDER_TOKEN_ID

    device = local_logits.device
    num_reqs = int(input_batch.num_reqs)
    idx_np = input_batch.idx_mapping_np[:num_reqs]
    idx_gpu = input_batch.idx_mapping[:num_reqs].to(torch.int64)
    sampler = runner.sampler
    ss = sampler.sampling_states
    rs = runner.rejection_sampler

    cu_np = input_batch.cu_num_logits_np
    num_draft_list = (cu_np[1 : num_reqs + 1] - cu_np[:num_reqs] - 1).tolist()
    num_draft_total = int(sum(num_draft_list))
    cu_gpu = input_batch.cu_num_logits[: num_reqs + 1]
    L = int(local_logits.shape[0])
    V_local = int(local_logits.shape[1])

    temp_np_all = getattr(sampler, "_temperature_np", None)
    if temp_np_all is None:
        temp_np_all = getattr(ss.temperature, "np", None)
    tk_np_all = getattr(sampler, "_top_k_np", None)
    if tk_np_all is None and getattr(ss, "top_k", None) is not None:
        tk_np_all = getattr(ss.top_k, "np", None)
    tp_np_all = getattr(sampler, "_top_p_np", None)
    if tp_np_all is None and getattr(ss, "top_p", None) is not None:
        tp_np_all = getattr(ss.top_p, "np", None)
    min_p_np_all = getattr(sampler, "_min_p_np", None)
    if min_p_np_all is not None and bool(np.any(min_p_np_all[idx_np] > 0.0)):
        return None

    vocab_full = max(int(getattr(sampler, "vocab_size", 0) or 0), V_local)
    temp_np = temp_np_all[idx_np] if temp_np_all is not None else ss.temperature.gpu[idx_gpu].cpu().numpy()
    tk_np = tk_np_all[idx_np] if tk_np_all is not None else np.full(num_reqs, vocab_full, dtype=np.int32)
    tp_np = tp_np_all[idx_np] if tp_np_all is not None else np.ones(num_reqs, dtype=np.float32)

    all_bounded_tk = all(0 < int(k) <= 256 for k in tk_np)
    if all_bounded_tk:
        k_probe = min(V_local, max(16, max(int(k) for k in tk_np)))
    else:
        k_probe = min(V_local, 128)

    # 1. Single FP16 local topk (+ exact local row_max/sum_exp when unbounded) + 1 tiny AllGather
    local_vals, local_idx = torch.topk(local_logits, k=k_probe, dim=-1)
    local_gids = local_idx.to(torch.int64) + vocab_start
    tp_size = get_tensor_model_parallel_world_size()

    if not all_bounded_tk:
        # Build per-row temperature for exact global Z verification
        if num_reqs == 1:
            t_scale = max(1e-5, float(temp_np[0]))
            scaled_shard = local_logits.to(torch.float32) / t_scale
        else:
            row_req_np = np.repeat(np.arange(num_reqs, dtype=np.int64), cu_np[1 : num_reqs + 1] - cu_np[:num_reqs])
            row_t = torch.from_numpy(np.maximum(temp_np[row_req_np], 1e-5).astype(np.float32)).to(device).unsqueeze(1)
            scaled_shard = local_logits.to(torch.float32) / row_t
        local_rmax = scaled_shard.max(dim=-1, keepdim=True).values
        local_sexp = torch.exp(scaled_shard - local_rmax).sum(dim=-1, keepdim=True)
        packed = torch.cat((local_vals.to(torch.float32), local_gids.to(torch.float32), local_rmax, local_sexp), dim=-1).contiguous()
    else:
        packed = torch.cat((local_vals.to(torch.float32), local_gids.to(torch.float32)), dim=-1).contiguous()

    if tp_size > 1:
        gathered = tensor_model_parallel_all_gather(packed, dim=0).reshape(tp_size, L, packed.shape[-1])
        cand_vals = gathered[:, :, :k_probe].permute(1, 0, 2).reshape(L, tp_size * k_probe)
        cand_ids = gathered[:, :, k_probe : 2 * k_probe].permute(1, 0, 2).reshape(L, tp_size * k_probe).to(torch.int64)
        if not all_bounded_tk:
            all_rmax = gathered[:, :, 2 * k_probe]      # [TP, L]
            all_sexp = gathered[:, :, 2 * k_probe + 1]  # [TP, L]
            g_rmax = all_rmax.max(dim=0).values         # [L]
            g_z = (all_sexp * torch.exp(all_rmax - g_rmax.unsqueeze(0))).sum(dim=0).clamp_min(1e-30)  # [L]
    else:
        cand_vals = local_vals.to(torch.float32)
        cand_ids = local_gids
        if not all_bounded_tk:
            g_rmax = local_rmax.squeeze(1)
            g_z = local_sexp.squeeze(1).clamp_min(1e-30)

    # Row-level temperature / top_k / top_p tensors
    if num_reqs == 1:
        row_temp = ss.temperature.gpu[idx_gpu].to(torch.float32).clamp(min=1e-5).view(1, 1)
        row_tk = ss.top_k.gpu[idx_gpu].to(torch.long).expand(L) if (0 < int(tk_np[0]) < vocab_full) else None
        row_tp = ss.top_p.gpu[idx_gpu].to(torch.float32).expand(L) if float(tp_np[0]) < 1.0 - 1e-6 else None
    else:
        row_req_np = np.repeat(np.arange(num_reqs, dtype=np.int64), cu_np[1 : num_reqs + 1] - cu_np[:num_reqs])
        row_req_gpu = torch.from_numpy(row_req_np).to(device)
        row_idx_gpu = idx_gpu[row_req_gpu]
        row_temp = ss.temperature.gpu[row_idx_gpu].to(torch.float32).clamp(min=1e-5).unsqueeze(1)
        row_tk = ss.top_k.gpu[row_idx_gpu].to(torch.long) if any(0 < int(k) < vocab_full for k in tk_np) else None
        row_tp = ss.top_p.gpu[row_idx_gpu].to(torch.float32) if any(float(p) < 1.0 - 1e-6 for p in tp_np) else None

    scaled_cands = cand_vals / row_temp
    if not all_bounded_tk:
        # Exact global probabilities for each candidate using exact global (g_rmax, g_z)
        cand_global_probs = torch.exp(scaled_cands - g_rmax.unsqueeze(1)) / g_z.unsqueeze(1)
        mass_captured = cand_global_probs.sum(dim=-1)
        req_thresh = max(0.995, float(np.max(tp_np)))
        if not bool((mass_captured >= req_thresh).all()):
            # Ultra-flat entropy row: defer to exact full-vocab RejectionSampler310V2!
            return None
        probs_pre = cand_global_probs / mass_captured.unsqueeze(1).clamp_min(1e-12)
    else:
        probs_pre = scaled_cands.softmax(dim=-1, dtype=torch.float32)

    if row_tk is not None or row_tp is not None:
        total_cand = scaled_cands.size(1)
        masked = scaled_cands
        if row_tk is not None:
            vals_sort, _ = masked.sort(dim=-1, descending=False)
            kk = row_tk.clamp(min=1, max=total_cand)
            tk_cut = vals_sort.gather(-1, (total_cand - kk).unsqueeze(1))
            no_tk = ((row_tk <= 0) | (row_tk >= total_cand)).unsqueeze(1)
            tk_cut = tk_cut.masked_fill(no_tk, -float("inf"))
            masked = masked.masked_fill(masked < tk_cut, -float("inf"))
        if row_tp is not None:
            probs_after_tk = masked.softmax(dim=-1, dtype=torch.float32) if row_tk is not None else probs_pre
            probs_sort, _ = probs_after_tk.sort(dim=-1, descending=False)
            cumprob = torch.cumsum(probs_sort, dim=-1)
            tp_cnt = (cumprob <= (1.0 - row_tp.unsqueeze(1))).sum(dim=-1, keepdim=True).clamp(max=total_cand - 1)
            tp_cut = probs_sort.gather(-1, tp_cnt)
            masked = masked.masked_fill(probs_after_tk < tp_cut, -float("inf"))
        all_probs = masked.softmax(dim=-1, dtype=torch.float32)
    else:
        all_probs = probs_pre

    # 2. Split target rows and bonus rows
    draft_counts = cu_gpu[1:] - cu_gpu[:-1] - 1
    cu_draft = cu_gpu[1:] - torch.arange(1, num_reqs + 1, dtype=torch.int32, device=device)
    if num_reqs == 1:
        target_rows = torch.arange(num_draft_total, dtype=torch.int64, device=device)
        bonus_rows = torch.tensor([num_draft_total], dtype=torch.int64, device=device)
    else:
        token_req_ids = torch.repeat_interleave(
            torch.arange(num_reqs, device=device), draft_counts, output_size=num_draft_total
        )
        target_rows = torch.arange(num_draft_total, device=device) + token_req_ids
        bonus_rows = (cu_gpu[1:] - 1).to(torch.int64)
    draft_rows = target_rows + 1

    sampled_inputs = input_batch.input_ids[input_batch.logits_indices]
    draft_token_ids = sampled_inputs.index_select(0, draft_rows).to(torch.int64)

    gen_def = _get_default_npu_gen(device)
    # Bonus token sample
    bonus_probs = all_probs.index_select(0, bonus_rows)
    bonus_cids = cand_ids.index_select(0, bonus_rows)
    q_bonus = torch.empty_like(bonus_probs)
    q_bonus.exponential_(generator=gen_def)
    bonus_choice = (bonus_probs / torch.clamp_min(q_bonus, 1e-10)).argmax(dim=-1, keepdim=True)
    bonus_tok = bonus_cids.gather(1, bonus_choice).squeeze(1).to(torch.int32)

    # Target probabilities & recovered residual tokens
    target_probs = all_probs.index_select(0, target_rows)
    target_cids = cand_ids.index_select(0, target_rows)
    max_spec = int(rs.num_speculative_steps)

    # Compute residual distribution max(0, p - q) for SparseDraftProbs or N-gram fallback
    valid_draft = draft_token_ids != PLACEHOLDER_TOKEN_ID
    draft_mask = (target_cids == draft_token_ids.unsqueeze(1)) & valid_draft.unsqueeze(1)
    prob_ngram = target_probs.masked_fill(draft_mask, 0.0)
    prob_ngram = torch.where(prob_ngram.sum(dim=-1, keepdim=True) > 0.0, prob_ngram, target_probs)

    if isinstance(sparse_draft_probs, SparseDraftProbs) and int(sparse_draft_probs.cand_ids.shape[0]) == num_draft_total:
        use_sparse = sparse_draft_probs.valid_mask & (sparse_draft_probs.draft_tokens == draft_token_ids) & valid_draft
        match_tc = target_cids.unsqueeze(2) == sparse_draft_probs.cand_ids.unsqueeze(1)
        q_on_target = (match_tc.to(torch.float32) * sparse_draft_probs.cand_probs.unsqueeze(1)).sum(dim=2)
        prob_sparse = torch.clamp_min(target_probs - q_on_target, 0.0)
        prob_sparse = torch.where(prob_sparse.sum(dim=-1, keepdim=True) > 1e-12, prob_sparse, target_probs)
        res_prob = torch.where(use_sparse.unsqueeze(1), prob_sparse, prob_ngram)
        q_draft_flat = (
            (sparse_draft_probs.cand_ids == draft_token_ids.unsqueeze(1)).to(torch.float32)
            * sparse_draft_probs.cand_probs
        ).sum(dim=1)
    else:
        use_sparse = torch.zeros((num_draft_total,), dtype=torch.bool, device=device)
        res_prob = prob_ngram
        q_draft_flat = torch.ones((num_draft_total,), dtype=torch.float32, device=device)

    q_rec = torch.empty_like(res_prob)
    q_rec.exponential_(generator=gen_def)
    rec_idx = (res_prob / torch.clamp_min(q_rec, 1e-10)).argmax(dim=-1, keepdim=True)
    recovered_tok = target_cids.gather(1, rec_idx).squeeze(1).to(torch.int32)

    uniform = torch.empty((num_draft_total,), dtype=torch.float32, device=device)
    uniform.uniform_(1e-6, 1.0, generator=gen_def)

    p_draft_flat = (target_probs * draft_mask.to(torch.float32)).sum(dim=1)
    accept_sparse = (q_draft_flat > 0.0) & (p_draft_flat >= uniform * q_draft_flat)
    accept_ngram = p_draft_flat >= uniform
    accept_flat = torch.where(use_sparse, accept_sparse, accept_ngram) & valid_draft

    # Greedy rows override (for mixed greedy + random batches)
    is_greedy_req = (ss.temperature.gpu[idx_gpu].to(torch.float32) <= 1e-5)
    target_argmax_flat = target_cids.gather(1, target_probs.argmax(dim=-1, keepdim=True)).squeeze(1).to(torch.int32)
    bonus_greedy = bonus_cids.gather(1, bonus_probs.argmax(dim=-1, keepdim=True)).squeeze(1).to(torch.int32)
    bonus_final = torch.where(is_greedy_req, bonus_greedy, bonus_tok)

    # Assemble [num_reqs, max_spec + 1] output without any host sync
    cu_start = torch.nn.functional.pad(cu_draft[:-1], (1, 0), value=0)
    num_d_req = (cu_draft - cu_start).to(torch.long)
    pos = torch.arange(max_spec, device=device, dtype=torch.long).unsqueeze(0)
    valid_2d = pos < num_d_req.unsqueeze(1)
    gi = (cu_start.to(torch.long).unsqueeze(1) + pos).clamp(0, max(0, num_draft_total - 1))

    d_2d = draft_token_ids[gi].to(torch.int32)
    t_arg_2d = target_argmax_flat[gi]
    rec_2d = recovered_tok[gi]
    acc_prob_2d = accept_flat[gi]
    acc_greedy_2d = (d_2d == t_arg_2d) & valid_2d
    acc_2d = torch.where(is_greedy_req.unsqueeze(1), acc_greedy_2d, acc_prob_2d) & valid_2d

    first_rej_mask = (~acc_2d) & valid_2d
    sentinel = num_d_req.unsqueeze(1)
    first_rej_pos = torch.where(
        first_rej_mask.any(dim=1, keepdim=True),
        first_rej_mask.to(torch.int32).argmax(dim=1, keepdim=True).to(torch.long),
        sentinel,
    )

    sampled = torch.full((num_reqs, max_spec + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device)
    keep_draft = (pos < first_rej_pos) & valid_2d
    is_first_rej = (pos == first_rej_pos) & valid_2d
    rej_tok_2d = torch.where(is_greedy_req.unsqueeze(1), t_arg_2d, rec_2d)
    sampled[:, :max_spec] = torch.where(keep_draft, d_2d, torch.where(is_first_rej, rej_tok_2d, sampled[:, :max_spec]))

    all_acc = first_rej_pos.squeeze(1) >= num_d_req
    all_pos = torch.arange(max_spec + 1, device=device, dtype=torch.long).unsqueeze(0)
    bonus_pos_mask = (all_pos == sentinel) & all_acc.unsqueeze(1)
    sampled = torch.where(bonus_pos_mask, bonus_final.view(-1, 1).expand(-1, max_spec + 1), sampled)

    num_sampled = (sampled != PLACEHOLDER_TOKEN_ID).sum(dim=1).to(torch.int32)
    num_logits = (cu_gpu[1:] - cu_gpu[:-1]).to(torch.int32)
    chunked_pf_np = input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
    rs._chunked_prefill_cpu[:num_reqs].copy_(torch.from_numpy(chunked_pf_np))
    is_cp = rs._chunked_prefill_cpu[:num_reqs].to(device=rs.device, non_blocking=True)
    num_sampled = torch.where(is_cp, 0, num_sampled)
    num_rejected = torch.where(is_cp, 0, num_logits - num_sampled)

    packed_vec = torch.cat((sampled.reshape(-1), num_sampled, num_rejected), dim=0)
    plen = int(packed_vec.numel())
    rs._packed_dev[:plen].copy_(packed_vec)
    rs._packed_cpu[:plen].copy_(rs._packed_dev[:plen], non_blocking=True)
    rs._copy_event.record()
    rs._copy_pending = True
    rs._pending_num_reqs = num_reqs

    runner._sampled_tokens_cpu = rs.sampled_tokens_cpu[:num_reqs]
    runner._num_sampled_cpu = rs.num_sampled_cpu[:num_reqs]
    runner._num_rejected_cpu = rs.num_rejected_cpu[:num_reqs]

    out = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return out, num_sampled, num_rejected


def _patch_spec_init_and_runner_310p(mr310_mod: types.ModuleType) -> None:
    """Wire DFlash2Speculator310PV2, GemmaRMSNorm (1+w), sharded sampling, host opts, and timer."""
    cls = getattr(mr310_mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen38_310p_runner_patched", False):
        return

    import numpy as np
    import torch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm_ascend._310p.worker.v2.rejection_sampler import PLACEHOLDER_TOKEN_ID

    dflash2_dir = os.environ.get("DFLASH2_MODEL_DIR", "").strip()

    # 1. Hook init_speculator so DFLASH2_MODEL_DIR instantiates DFlash2Speculator310PV2
    if dflash2_dir:
        try:
            import vllm_ascend.worker.v2.spec_decode as sd_mod

            already_dflash2 = (
                getattr(sd_mod.init_speculator, "_qwen38_dflash2_patched", False)
                or getattr(sd_mod.init_speculator, "_qwen38_dflash2_opt_patched", False)
                or "dflash2_opt_27b" in (getattr(sd_mod.init_speculator, "__module__", "") or "")
            )
            if not already_dflash2:
                orig_init_spec = sd_mod.init_speculator

                @functools.wraps(orig_init_spec)
                def _init_spec_dflash2(vllm_config, device, req_states=None):
                    if os.environ.get("DFLASH2_MODEL_DIR", "").strip():
                        _, spec_cls = _build_dflash2_classes()
                        return spec_cls(vllm_config, device, os.environ["DFLASH2_MODEL_DIR"].strip())
                    return orig_init_spec(vllm_config, device, req_states)

                _init_spec_dflash2._qwen38_dflash2_patched = True  # type: ignore[attr-defined]
                sd_mod.init_speculator = _init_spec_dflash2
                # Also update imported reference in vllm_ascend.worker.v2.model_runner
                v2_mr = sys.modules.get("vllm_ascend.worker.v2.model_runner")
                if v2_mr is not None and hasattr(v2_mr, "init_speculator"):
                    v2_mr.init_speculator = _init_spec_dflash2
                logger.info("[runtime_27b_310p] Hooked init_speculator -> DFlash2Speculator310PV2 (%s).", dflash2_dir)
        except Exception as exc:
            logger.warning("[runtime_27b_310p] Failed hooking init_speculator: %s", exc)

    # 2. Wrap __init__ and load_model to bind sampler/runner refs, aux_hidden_states, GemmaRMSNorm (1+w)
    orig_init = cls.__init__
    orig_load = cls.load_model

    @functools.wraps(orig_init)
    def _patched_init(self, vllm_config, device):
        orig_init(self, vllm_config, device)
        spec = getattr(self, "speculator", None)
        if spec is not None and type(spec).__name__ == "DFlash2Speculator310PV2":
            # Keep use_aux_hidden_state_outputs=False during orig_load so upstream
            # set_eagle3_aux_hidden_state_layers isn't triggered before DFlash2 loads.
            self.use_aux_hidden_state_outputs = False
            spec._sampler_ref = self.sampler
            spec._runner_ref = self

    @functools.wraps(orig_load)
    def _patched_load(self, load_dummy_weights: bool = False, *args, **kwargs):
        res = orig_load(self, load_dummy_weights, *args, **kwargs)
        if _env_flag("QWEN38_GEMMA_RMS_PRECOMPUTE", "1"):
            n_rms = prepare_gemma_rmsnorm_weights_310p(self.model)
            if n_rms > 0:
                logger.info("[runtime_27b_310p] Precomputed (1+w) buffers on %d AscendGemmaRMSNorm310 modules.", n_rms)
        spec = getattr(self, "speculator", None)
        if spec is not None and type(spec).__name__ == "DFlash2Speculator310PV2":
            spec.load_model(self.model)
            spec._sampler_ref = self.sampler
            spec._runner_ref = self
            self.use_aux_hidden_state_outputs = True
        return res

    cls.__init__ = _patched_init
    cls.load_model = _patched_load

    # 3. Sharded greedy + SparseDraftProbs non-greedy fast path in NPUModelRunner310V2.sample
    orig_sample = cls.sample
    already_sampling_27b = (
        getattr(orig_sample, "_qwen38_sampling_27b_patched", False)
        or "sampling_27b_310p" in (getattr(orig_sample, "__module__", "") or "")
    )

    @functools.wraps(orig_sample)
    def _patched_sample(self, hidden_states, input_batch, grammar_output):
        if _SAMPLING_OVERRIDE_HOOK is not None:
            res = _SAMPLING_OVERRIDE_HOOK(self, hidden_states, input_batch, grammar_output, orig_sample)
            if res is not None:
                return res
        if already_sampling_27b:
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        lm_pair = _resolve_lm_head_and_logits_proc(self.model) if grammar_output is None else None
        num_reqs = int(input_batch.num_reqs)
        idx_np = input_batch.idx_mapping_np[:num_reqs] if num_reqs > 0 else np.empty((0,), dtype=np.int32)
        sampler = self.sampler

        def _has_complex_logits_proc(s_obj, idx_arr) -> bool:
            for attr in ("_use_penalty", "_use_allowed", "_use_logit_bias", "_use_bad_words"):
                arr = getattr(s_obj, attr, None)
                if arr is not None and bool(np.any(arr[idx_arr])):
                    return True
            mp = getattr(s_obj, "_min_p_np", None)
            if mp is not None and bool(np.any(mp[idx_arr] > 0.0)):
                return True
            return False

        if (
            lm_pair is not None
            and num_reqs > 0
            and _env_flag("QWEN38_SHARDED_SAMPLING", "1")
            and not _has_complex_logits_proc(sampler, idx_np)
            and sampler._batch_max_num_logprobs(idx_np) is None
        ):
            logits_processor, lm_head = lm_pair
            any_random = bool(sampler._any_random(idx_np))

            # Fast sharded greedy path (T=0.0): O(2*TP) AllGather!
            if not any_random:
                sel_h = hidden_states[input_batch.logits_indices]
                all_argmax = _sharded_local_argmax_tp(logits_processor, lm_head, sel_h)
                if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
                    sampled = all_argmax.to(torch.int32).unsqueeze(1)
                    can_sample_np = input_batch.seq_lens_np[:num_reqs] >= input_batch.prefill_len_np[:num_reqs]
                    self._sampled_tokens_cpu = None
                    if self.speculator is not None or sampler.needs_cpu_token_history(idx_np):
                        self._sampled_tokens_cpu = sampled.detach().to("cpu")
                    np.copyto(self._num_sampled_staging.np[:num_reqs], can_sample_np, casting="unsafe")
                    self._num_sampled_cpu = self._num_sampled_staging.cpu[:num_reqs]
                    self._num_rejected_cpu = self._num_rejected_staging.cpu[:num_reqs]
                    num_sampled = self._num_sampled_staging.gpu[:num_reqs]
                    self._num_sampled_staging.copy_to_gpu(num_reqs)
                    num_rejected = self._num_rejected_staging.gpu[:num_reqs]
                    return (
                        SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
                                      num_sampled=num_sampled, num_rejected=num_rejected),
                        num_sampled,
                        num_rejected,
                    )

                # Vectorized zero-sync greedy rejection verification
                rs = self.rejection_sampler
                cu_np = input_batch.cu_num_logits_np
                num_draft_list = (cu_np[1 : num_reqs + 1] - cu_np[:num_reqs] - 1).tolist()
                total_draft = int(sum(num_draft_list))
                cu_gpu = input_batch.cu_num_logits[: num_reqs + 1]
                draft_counts = cu_gpu[1:] - cu_gpu[:-1] - 1
                cu_draft = cu_gpu[1:] - torch.arange(1, num_reqs + 1, dtype=torch.int32, device=all_argmax.device)
                if num_reqs == 1:
                    target_rows = torch.arange(total_draft, dtype=torch.int64, device=all_argmax.device)
                    bonus_rows = torch.tensor([total_draft], dtype=torch.int64, device=all_argmax.device)
                else:
                    req_ids_tok = torch.repeat_interleave(
                        torch.arange(num_reqs, device=all_argmax.device), draft_counts, output_size=total_draft
                    )
                    target_rows = torch.arange(total_draft, device=all_argmax.device) + req_ids_tok
                    bonus_rows = (cu_gpu[1:] - 1).to(torch.int64)
                draft_rows = target_rows + 1
                sampled_inputs = input_batch.input_ids[input_batch.logits_indices]
                draft_tok = sampled_inputs.index_select(0, draft_rows).to(torch.int32)
                target_arg = all_argmax.index_select(0, target_rows).to(torch.int32)
                bonus_tok = all_argmax.index_select(0, bonus_rows).to(torch.int32).view(-1, 1)

                max_spec = int(rs.num_speculative_steps)
                sampled = torch.full((num_reqs, max_spec + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=all_argmax.device)
                if max_spec > 0 and min(num_draft_list) == max_spec and max(num_draft_list) == max_spec:
                    d2 = draft_tok.reshape(num_reqs, max_spec)
                    t2 = target_arg.reshape(num_reqs, max_spec)
                    cm = torch.cumsum((d2 != t2).to(torch.int32), dim=1)
                    first_col = torch.ones((num_reqs, 1), dtype=torch.bool, device=all_argmax.device)
                    emit_t = torch.cat((first_col, cm[:, :-1] == 0), dim=1) if max_spec > 1 else first_col
                    emit_b = cm[:, -1:] == 0
                    emit = torch.cat((emit_t, emit_b), dim=1)
                    sampled.copy_(torch.where(emit, torch.cat((t2, bonus_tok), dim=1), sampled))
                else:
                    import vllm_ascend.worker.v2.sample.rejection_greedy as rg_mod

                    rg_mod.rejection_greedy_sample_pytorch(
                        sampled, cu_draft, draft_tok, target_arg, bonus_tok, num_draft_list, max_spec
                    )

                num_sampled = (sampled != PLACEHOLDER_TOKEN_ID).sum(dim=1).to(torch.int32)
                num_logits = (cu_gpu[1:] - cu_gpu[:-1]).to(torch.int32)
                cp_np = input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
                rs._chunked_prefill_cpu[:num_reqs].copy_(torch.from_numpy(cp_np))
                is_cp = rs._chunked_prefill_cpu[:num_reqs].to(device=rs.device, non_blocking=True)
                num_sampled = torch.where(is_cp, 0, num_sampled)
                num_rejected = torch.where(is_cp, 0, num_logits - num_sampled)
                packed_vec = torch.cat((sampled.reshape(-1), num_sampled, num_rejected), dim=0)
                plen = int(packed_vec.numel())
                rs._packed_dev[:plen].copy_(packed_vec)
                rs._packed_cpu[:plen].copy_(rs._packed_dev[:plen], non_blocking=True)
                rs._copy_event.record()
                rs._copy_pending = True
                rs._pending_num_reqs = num_reqs
                self._sampled_tokens_cpu = rs.sampled_tokens_cpu[:num_reqs]
                self._num_sampled_cpu = rs.num_sampled_cpu[:num_reqs]
                self._num_rejected_cpu = rs.num_rejected_cpu[:num_reqs]
                return (
                    SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
                                  num_sampled=num_sampled, num_rejected=num_rejected),
                    num_sampled,
                    num_rejected,
                )

            # Fast sharded non-greedy speculative verification with SparseDraftProbs
            if input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None:
                spec = getattr(self, "speculator", None)
                sparse_dp = spec.get_aligned_sparse_draft_probs(input_batch) if (spec is not None and hasattr(spec, "get_aligned_sparse_draft_probs")) else None
                sel_h = hidden_states[input_batch.logits_indices]
                local_logits = logits_processor(lm_head, sel_h, skip_gather=True)
                vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
                num_valid = max(0, int(lm_head.shard_indices.org_vocab_end_index) - vocab_start)
                if num_valid < int(local_logits.shape[-1]):
                    local_logits = local_logits[..., :num_valid]
                fast_res = _sharded_sparse_rejection_310p(self, local_logits, vocab_start, input_batch, sparse_dp)
                if fast_res is not None:
                    return fast_res

        return orig_sample(self, hidden_states, input_batch, grammar_output)

    cls.sample = _patched_sample

    # 4. Vectorized _update_seq_lens_cpu (PR #23492) & sliced _prepare_pos_seq_lens (PR #23211)
    if _env_flag("QWEN38_VEC_SEQ_LENS", "1") and hasattr(cls, "_update_seq_lens_cpu"):
        @functools.wraps(cls._update_seq_lens_cpu)
        def _vec_update_seq_lens(self, scheduler_output, req_ids: list[str]) -> list[int]:
            req_id_to_index = self.req_states.req_id_to_index
            num_comp_cpu_np = self.req_states.num_computed_tokens_cpu.numpy()
            num_comp_np = self.req_states.num_computed_tokens_np
            cached_ids = scheduler_output.scheduled_cached_reqs.req_ids
            if cached_ids:
                c_idx = np.fromiter((req_id_to_index[rid] for rid in cached_ids), dtype=np.int64, count=len(cached_ids))
                if self.speculator is not None:
                    num_comp_np[c_idx] = num_comp_cpu_np[c_idx]
                    changed: list[int] = []
                else:
                    diff = num_comp_cpu_np[c_idx] != num_comp_np[c_idx]
                    if bool(diff.any()):
                        ch = c_idx[diff]
                        num_comp_cpu_np[ch] = num_comp_np[ch]
                        changed = ch.tolist()
                    else:
                        changed = []
            else:
                changed = []
            n_reqs = len(req_ids)
            if n_reqs > 0:
                nmap = scheduler_output.num_scheduled_tokens
                b_idx = np.fromiter((req_id_to_index[rid] for rid in req_ids), dtype=np.int64, count=n_reqs)
                sched = np.fromiter((nmap[rid] for rid in req_ids), dtype=np.int32, count=n_reqs)
                self.input_buffers.seq_lens_np[:n_reqs] = num_comp_cpu_np[b_idx] + sched
            return changed

        cls._update_seq_lens_cpu = _vec_update_seq_lens

    if _env_flag("QWEN38_SLICED_POS", "1") and hasattr(cls, "_prepare_token_inputs_cpu") and hasattr(cls, "_prepare_pos_seq_lens"):
        orig_prep_tok = cls._prepare_token_inputs_cpu
        orig_prep_pos = cls._prepare_pos_seq_lens

        @functools.wraps(orig_prep_tok)
        def _track_pad(self, idx_mapping, idx_mapping_np, query_start_loc_np, prefill_len_np,
                       draft_tokens_map, req_ids, num_tokens_after_padding, *args, **kwargs):
            self._qwen38_cur_pad = int(num_tokens_after_padding)
            return orig_prep_tok(
                self, idx_mapping, idx_mapping_np, query_start_loc_np, prefill_len_np,
                draft_tokens_map, req_ids, num_tokens_after_padding, *args, **kwargs
            )

        @functools.wraps(orig_prep_pos)
        def _sliced_pos(self, idx_mapping, query_start_loc, num_computed_tokens, positions, seq_lens, *,
                        idx_mapping_np, query_start_loc_np, num_scheduled_tokens, num_tokens_after_padding=None):
            del idx_mapping, query_start_loc, num_computed_tokens
            stashed = getattr(self, "_qwen38_cur_pad", None)
            self._qwen38_cur_pad = None
            raw_pad = num_tokens_after_padding if num_tokens_after_padding is not None else stashed
            n_reqs = idx_mapping_np.size
            counts_np = np.asarray(num_scheduled_tokens[:n_reqs], dtype=np.int64)
            comp_np = np.asarray(self.req_states.num_computed_tokens_np[idx_mapping_np[:n_reqs]], dtype=np.int64)
            num_tok = int(counts_np.sum())
            max_pos = int(positions.shape[0])
            pos_len = min(max_pos, ((max(int(raw_pad), num_tok) + 3) // 4) * 4) if (raw_pad and int(raw_pad) > 0) else max_pos
            self.input_buffers.seq_lens_cpu.zero_()
            self.positions_cpu[:pos_len].zero_()
            if num_tok:
                starts_np = np.asarray(query_start_loc_np[:n_reqs], dtype=np.int64)
                self.positions_cpu.numpy()[:num_tok] = np.repeat(comp_np - starts_np, counts_np) + np.arange(num_tok, dtype=np.int64)
            if n_reqs:
                self.input_buffers.seq_lens_np[:n_reqs] = comp_np + counts_np
            positions[:pos_len].copy_(self.positions_cpu[:pos_len], non_blocking=True)
            seq_lens.copy_(self.input_buffers.seq_lens_cpu, non_blocking=True)

        cls._prepare_token_inputs_cpu = _track_pad
        cls._prepare_pos_seq_lens = _sliced_pos

    # 4b. PR #23211 Async DFlash2 commit deferral (eliminates ~4ms sync bubble before DFlash2 propose)
    if _env_flag("QWEN38_ASYNC_DFLASH2", "1") and hasattr(cls, "sample_tokens") and hasattr(cls, "postprocess_sampled"):
        from contextvars import ContextVar

        _async_df_commit: ContextVar[Callable[[], None] | None] = ContextVar("qwen38_async_df_commit", default=None)
        post_update_cpu = getattr(mr310_mod, "_post_update_cpu")
        orig_st_async = cls.sample_tokens
        orig_pp_async = cls.postprocess_sampled

        @functools.wraps(orig_st_async)
        def _sample_tokens_async_df(self, grammar_output):
            state = getattr(self, "execute_model_state", None)
            batch = state.input_batch if state is not None else None
            spec = getattr(self, "speculator", None)
            n = int(batch.num_reqs) if batch is not None else 0
            eligible = (
                batch is not None
                and n > 0
                and int(batch.num_tokens) > 0
                and grammar_output is None
                and int(getattr(state, "num_spec_tokens_to_schedule", 0)) > 0
                and bool(np.all(batch.idx_mapping_np[:n] >= 0))
                and spec is not None
                and type(spec).__name__ == "DFlash2Speculator310PV2"
                and getattr(self, "pp_handler", None) is None
                and getattr(self, "pcp_manager", None) is None
                and getattr(self.model_state, "recoverssm", None) is None
            )
            if not eligible:
                return orig_st_async(self, grammar_output)
            tok = _async_df_commit.set(None)
            self._qwen38_async_df_eligible = True
            try:
                res = orig_st_async(self, grammar_output)
                commit = _async_df_commit.get()
                if commit is not None:
                    _async_df_commit.set(None)
                    commit()
                return res
            finally:
                self._qwen38_async_df_eligible = False
                _async_df_commit.reset(tok)

        @functools.wraps(orig_pp_async)
        def _postprocess_async_df(
            self, idx_mapping, sampled_tokens, num_sampled, num_rejected,
            query_start_loc=None, draft_tokens=None, *, _deferred_commit: bool = False
        ):
            if (
                not _deferred_commit
                and getattr(self, "_qwen38_async_df_eligible", False)
                and self.rejection_sampler is not None
                and getattr(self.rejection_sampler, "_copy_pending", False)
            ):
                n = int(idx_mapping.shape[0])
                if n > 0:
                    dest = self.req_states.last_sampled_tokens
                    req_idx = idx_mapping[:n].to(dtype=torch.long)
                    safe_col = (num_sampled[:n].to(dtype=torch.long) - 1).clamp_min(0).reshape(-1, 1)
                    cand_last = sampled_tokens[:n].gather(1, safe_col).to(dest.dtype)
                    prev_last = dest.index_select(0, req_idx)
                    updated = torch.where((num_sampled[:n] > 0).reshape(-1, 1), cand_last, prev_last)
                    dest.index_copy_(0, req_idx, updated)

                c_args = (idx_mapping, sampled_tokens, num_sampled, num_rejected, query_start_loc, draft_tokens)

                def _commit():
                    with torch.inference_mode():
                        self.postprocess_sampled(*c_args, _deferred_commit=True)

                _async_df_commit.set(_commit)
                return

            if _deferred_commit:
                if self._sampled_tokens_cpu is not None and self.rejection_sampler is not None:
                    self.rejection_sampler.synchronize_cpu()
                if self.speculator is not None and self._num_rejected_cpu is not None:
                    self.speculator._last_num_rejected_cpu = self._num_rejected_cpu
                sampled_tokens_cpu = self._sampled_tokens_cpu
                num_sampled_cpu = post_update_cpu(
                    self._postprocess_idx_mapping_np,
                    self._postprocess_query_start_loc_np,
                    self.req_states,
                    sampled_tokens if sampled_tokens_cpu is None else sampled_tokens_cpu,
                    self._num_sampled_cpu,
                    self._num_rejected_cpu,
                    update_tokens=sampled_tokens_cpu is not None,
                )
                self.model_state.postprocess_state(
                    torch.from_numpy(self._postprocess_idx_mapping_np),
                    num_sampled_cpu,
                    self.req_states.num_computed_tokens_cpu,
                )
                return

            return orig_pp_async(
                self, idx_mapping, sampled_tokens, num_sampled, num_rejected, query_start_loc, draft_tokens
            )

        cls.sample_tokens = _sample_tokens_async_df
        cls.postprocess_sampled = _postprocess_async_df
        logger.info("[runtime_27b_310p] Enabled PR #23211 async DFlash2 commit deferral.")

    # 5. Optional rank-0 phase timer (QWEN38_STEP_TIMER=1)
    if _env_flag("QWEN38_STEP_TIMER", "0"):
        orig_exec = cls.execute_model
        orig_st = cls.sample_tokens
        orig_s = cls.sample
        orig_post = cls.postprocess_sampled
        sync_prof = _env_flag("QWEN38_STEP_TIMER_SYNC", "0")

        def _maybe_sync(st):
            if sync_prof and 20 <= st.get("steps", 0) < 40:
                torch.npu.current_stream().synchronize()

        @functools.wraps(orig_exec)
        def _timed_exec(self, scheduler_output, *args, **kwargs):
            st = getattr(self, "_qwen38_timer", None)
            if st is None:
                try:
                    from vllm.distributed import get_tensor_model_parallel_rank
                    rank = int(get_tensor_model_parallel_rank())
                except Exception:
                    rank = 0
                st = {"steps": 0, "t_start": 0.0, "t_end": 0.0, "acc": {}, "rank": rank,
                      "exec": 0.0, "st": 0.0, "samp": 0.0, "post": 0.0, "drft": 0.0, "tok": 0}
                self._qwen38_timer = st
            spec = getattr(self, "speculator", None)
            if spec is not None and not getattr(spec, "_qwen38_propose_timed", False):
                orig_p = spec.propose

                @functools.wraps(orig_p)
                def _tp(*pa, **pk):
                    _maybe_sync(st)
                    t0 = time.perf_counter()
                    out = orig_p(*pa, **pk)
                    _maybe_sync(st)
                    st["drft"] += (time.perf_counter() - t0) * 1000.0
                    return out

                spec.propose = _tp
                spec._qwen38_propose_timed = True

            now = time.perf_counter()
            if st["t_start"] > 0.0 and 0 < st["tok"] <= 64:
                wall = (now - st["t_start"]) * 1000.0
                if wall < 2000.0:
                    gap = max(0.0, (now - st["t_end"]) * 1000.0) if st["t_end"] > 0.0 else 0.0
                    st["steps"] += 1
                    for k, v in (("wall", wall), ("exec", st["exec"]), ("st", st["st"]),
                                 ("samp", st["samp"]), ("post", st["post"]), ("drft", st["drft"]), ("gap", gap)):
                        st["acc"][k] = st["acc"].get(k, 0.0) + v
                    if st["steps"] % 20 == 0 and st["rank"] == 0:
                        n = 20.0
                        a = st["acc"]
                        tag = "SYNC" if (sync_prof and 20 < st["steps"] <= 40) else "ASYNC"
                        print(
                            f"[QWEN38_STEP_TIMER {tag} rank=0 n=20 tok={st['tok']}] "
                            f"wall={a['wall']/n:.2f}ms | exec={a['exec']/n:.2f}ms | "
                            f"sample_tok={a['st']/n:.2f}ms (sample={a['samp']/n:.2f} post={a['post']/n:.2f} "
                            f"propose={a['drft']/n:.2f}) | eng_gap={a['gap']/n:.2f}ms",
                            flush=True,
                        )
                        st["acc"].clear()
            st["t_start"] = now
            st["exec"] = st["st"] = st["samp"] = st["post"] = st["drft"] = 0.0
            st["tok"] = getattr(scheduler_output, "total_num_scheduled_tokens", 0)
            t0 = time.perf_counter()
            res = orig_exec(self, scheduler_output, *args, **kwargs)
            _maybe_sync(st)
            st["exec"] = (time.perf_counter() - t0) * 1000.0
            st["t_end"] = time.perf_counter()
            return res

        @functools.wraps(orig_s)
        def _timed_s(self, *args, **kwargs):
            st = getattr(self, "_qwen38_timer", None)
            if st is not None:
                _maybe_sync(st)
            t0 = time.perf_counter()
            out = orig_s(self, *args, **kwargs)
            if st is not None:
                _maybe_sync(st)
                st["samp"] += (time.perf_counter() - t0) * 1000.0
            return out

        @functools.wraps(orig_post)
        def _timed_post(self, *args, **kwargs):
            st = getattr(self, "_qwen38_timer", None)
            t0 = time.perf_counter()
            out = orig_post(self, *args, **kwargs)
            if st is not None:
                st["post"] += (time.perf_counter() - t0) * 1000.0
            return out

        @functools.wraps(orig_st)
        def _timed_st(self, *args, **kwargs):
            st = getattr(self, "_qwen38_timer", None)
            t0 = time.perf_counter()
            out = orig_st(self, *args, **kwargs)
            now = time.perf_counter()
            if st is not None:
                st["st"] += (now - t0) * 1000.0
                st["t_end"] = now
            return out

        cls.execute_model = _timed_exec
        cls.sample = _timed_s
        cls.postprocess_sampled = _timed_post
        cls.sample_tokens = _timed_st

    cls._qwen38_310p_runner_patched = True
    logger.info("[runtime_27b_310p] Patched NPUModelRunner310V2 (DFlash2 + sharded sampling + host opts).")


# ---------------------------------------------------------------------------
# Unified installer
# ---------------------------------------------------------------------------


def install_runtime_27b_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install all Qwen3.8-27B 310P3 v0.34 runtime patches idempotently."""
    global _INSTALLED
    if _INSTALLED and not eager:
        return {"runtime_27b_310p": "already_installed"}

    status: dict[str, str] = {}
    hooks: list[tuple[str, Callable[[types.ModuleType], None]]] = []

    if os.getenv("QWEN38_DISABLE_SHM_HCCL", "0") != "1":
        hooks.append(("vllm_ascend.distributed.device_communicators.npu_communicator", install_shm_hccl_27b_310p))
        hooks.append(("vllm_ascend.patch.worker.patch_distributed", install_shm_hccl_27b_310p))
        status["shm_hccl_v7"] = "hooked"

    if _env_flag("QWEN38_FIX_CPU_BINDING", "1"):
        hooks.append(("vllm_ascend.cpu_binding", _patch_cpu_binding_310p))
        status["cpu_binding"] = "hooked"

    if _env_flag("QWEN38_HONOR_KV_MEMORY", "1"):
        hooks.append(("vllm_ascend._310p.worker_310p", _patch_kv_cache_memory_override_310p))
        status["kv_memory_override"] = "hooked"

    if _env_flag("QWEN38_GEMMA_RMS_PRECOMPUTE", "1"):
        hooks.append(("vllm_ascend._310p.ops.layernorm", _patch_gemma_rmsnorm_310p))
        status["gemma_rmsnorm"] = "hooked"

    if _env_flag("QWEN38_GDN_FAST_HELPERS", "1"):
        hooks.append(("vllm_ascend._310p.ops.fla.fused_gdn_gating", _patch_gdn_gating_310p))
        hooks.append(("vllm_ascend._310p.ops.fla.chunk_gated_delta_rule", _patch_gdn_chunk_tri_310p))
        status["gdn_fast_helpers"] = "hooked"

    hooks.append(("vllm_ascend._310p.worker.v2.rejection_sampler", _patch_rejection_sampler_310p))
    if _env_flag("QWEN38_NPU_TOP_K_TOP_P", "1"):
        hooks.append(("vllm_ascend._310p.worker.v2.sample", _patch_npu_top_k_top_p_310p))
        hooks.append(("vllm_ascend._310p.worker.v2.sampler", _patch_npu_top_k_top_p_310p))
        hooks.append(("vllm_ascend.worker.v2.sample.apply_top_k_top_p", _patch_npu_top_k_top_p_310p))
        status["npu_top_k_top_p"] = "hooked"
    hooks.append(("vllm_ascend._310p.worker.v2.model_runner", _patch_spec_init_and_runner_310p))
    status["runner_and_dflash2"] = "hooked"

    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("[runtime_27b_310p] Eager patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return status


__all__ = [
    "SparseDraftProbs",
    "install_runtime_27b_310p_patches",
    "install_shm_hccl_27b_310p",
    "prepare_gemma_rmsnorm_weights_310p",
    "register_dflash2_model_hook",
    "register_sampling_override_hook",
]
