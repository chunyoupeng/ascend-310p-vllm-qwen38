# SPDX-License-Identifier: Apache-2.0
"""Opt-in explicit *physical* KV budget for vllm-ascend v0.34's NPUWorker310."""

from functools import wraps
import os


def _real_free_physical_limit():
    """Return safe physical KV ceiling from live NPU free memory when available."""
    try:
        import torch  # noqa: PLC0415

        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()
            free_bytes, _ = torch.npu.mem_get_info()
            reserve_mib = int(os.environ.get("MUSE_KV_RESERVE_MIB", "1280"))
            return max(0, int(free_bytes) - reserve_mib * 1024 * 1024)
    except Exception:
        return 0
    return 0


def _patch(module):
    worker = module.NPUWorker310
    original = worker.determine_available_memory

    @wraps(original)
    def determine(self, *args, **kwargs):
        # Preserve full profiling and device initialization, including peak
        # activation measurements. The 310P override halves the free budget
        # for workspace before scaling to vLLM's multi-group planner layout.
        default = original(self, *args, **kwargs)
        requested = getattr(self.cache_config, "kv_cache_memory_bytes", None)
        if not requested or self.model_config.hf_config.model_type not in (
            "muse_glimmer",
            "muse_glimmer_text",
        ):
            return default
        # The CLI argument is bytes of actual NPU allocations, NOT what the
        # planner advertises. 52 layers with 4 groups of 13 usually scale 1/4.
        scaled = int(self._scale_kv_cache_memory_for_multi_group(requested))
        max_planner = 2 * default
        live_phys = _real_free_physical_limit()
        if live_phys > 0:
            max_planner = max(
                max_planner,
                int(self._scale_kv_cache_memory_for_multi_group(live_phys)),
            )
        if scaled <= 0 or scaled > max_planner:
            raise ValueError(
                f"Muse physical KV request {requested} bytes maps to {scaled} planner bytes, "
                f"outside the profiled budget (0, {max_planner}]"
            )
        self.available_kv_cache_memory_bytes = scaled
        print(
            f"[Muse KV] physical={requested} planner={scaled} default={default} max={max_planner} bytes",
            flush=True,
        )
        return scaled

    worker.determine_available_memory = determine


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported("vllm_ascend._310p.worker_310p", _patch)
