"""Load only the MiniCPM worker hooks, before spawn but without importing torch."""
import os

if os.getenv('O55_WORKER_PATCHES') == '1':
    from qwen38_v2.patches.register_qwen38_27b_310p import on_module_imported
    from qwen38_v2.patches.runtime_27b_310p import (
        _patch_cpu_binding_310p, _patch_kv_cache_memory_override_310p,
    )

    def install_shm(module):
        from qwen4.patches.shm_hccl_v034_patch import install_shm_hccl_v034_patch
        if not install_shm_hccl_v034_patch():
            raise RuntimeError('MiniCPM TP4 requires libshm_hccl_v7.so')

    def preserve_canvas(module):
        # Upstream's text-only verifier explicitly pops the MRoPE fields. The
        # conditional verifier keeps them while applying the same SSM checks.
        cls = module.Qwen3_5ForCausalLMConfig
        original = cls.verify_and_update_config

        def verify_and_update_config(vllm_config):
            text = vllm_config.model_config.hf_text_config
            if getattr(text, 'mrope_mode', None) == 'canvas':
                return module.Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
            return original(vllm_config)

        cls.verify_and_update_config = staticmethod(verify_and_update_config)

    def install_media(module):
        from minicpm_o55.patches.canvas_bridge import patch_state
        patch_state(module.Ascend310PMambaHybridModelState)

    on_module_imported('vllm_ascend.distributed.device_communicators.npu_communicator', install_shm)
    on_module_imported('vllm_ascend.patch.worker.patch_distributed', install_shm)
    on_module_imported('vllm_ascend.cpu_binding', _patch_cpu_binding_310p)
    on_module_imported('vllm_ascend._310p.worker_310p', _patch_kv_cache_memory_override_310p)
    on_module_imported('vllm.model_executor.models.config', preserve_canvas)
    on_module_imported('vllm_ascend._310p.worker.v2.model_state', install_media)
    if os.getenv('O55_STAGE2') or os.getenv('O55_CANVAS_310P') == '1':
        from minicpm_o55.csrc.stage2_310p import register
        register(on_module_imported)
