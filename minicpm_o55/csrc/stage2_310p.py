"""Independent lab toggles for the MiniCPM-o 5.5 v0.34.0rc1-310p worker.

Call register(on_module_imported) in the isolated worker's sitecustomize.py.
No torch, driver, vLLM or Qwen4 imports at sitecustomize time. In particular
this never runs Qwen4's global installer, model registration or MTP code.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

_PREFIX = 'vllm_ascend._310p.'
_DENSE = {
    'w8_gdn': {'linear_attn.in_proj_qkvz': (3072, 2048), 'linear_attn.out_proj': (2048, 1024)},
    'w8_attn': {'self_attn.qkv_proj': (2560, 2048), 'self_attn.o_proj': (2048, 1024)},
    'w8_shared': {'shared_expert.gate_up_proj': (256, 2048), 'shared_expert.down_proj': (2048, 128)},
}
_FLAGS = {'audit', 'filter', 'moe', 'gdn_decode', 'gdn_prefill', *_DENSE}


def _info(message):
    print(f'[O55-310P pid={os.getpid()}] {message}', flush=True)


def _canvas_prefill(mod):
    # vLLM decorates the *inner* Qwen3_5Model with a single AOT signature
    # warmed on text ids. It cannot later take None in that tensor slot. Use
    # the same bypass as support_torch_compile(skip_compiled=True), but only
    # for the media bridge's prefill; retain outer post-norm speech hooks.
    cls = mod.Qwen3_5Model
    if getattr(cls, '_o55_embed_bypass', False):
        return
    original = cls.__call__

    @functools.wraps(original)
    def call(self, *args, **kwargs):
        embeds = kwargs.get('inputs_embeds') if len(args) < 4 else args[3]
        if embeds is not None and getattr(self.config, 'mrope_mode', None) == 'canvas':
            return self.forward(*args, **kwargs)
        return original(self, *args, **kwargs)

    cls.__call__ = call
    cls._o55_embed_bypass = True
    _info('armed eager media embedding prefill; text and graph decode unchanged')


def _graph_audit(mod):
    cls = mod.ModelAclGraphManager310
    if getattr(cls, '_o55_audited', False):
        return
    capture, replay = cls.capture, cls.run_fullgraph

    @functools.wraps(capture)
    def logged_capture(self, *args, **kwargs):
        result = capture(self, *args, **kwargs)
        self._o55_seen = set()
        _info(f'capture mode={self.cudagraph_mode} graphs={list(self.graphs)}')
        return result

    @functools.wraps(replay)
    def logged_replay(self, desc, *args, **kwargs):
        result = replay(self, desc, *args, **kwargs)
        seen = getattr(self, '_o55_seen', None)
        if seen is not None and desc not in seen:
            seen.add(desc)
            _info(f'first full replay {desc}')
        return result

    cls.capture, cls.run_fullgraph = logged_capture, logged_replay
    cls._o55_audited = True


def _native_filter(mod):
    import torch_npu
    from qwen4.patches.sharded_sampling_310p import _apply_top_k_top_p_npu_310p
    if not hasattr(torch_npu, 'npu_top_k_top_p') or not hasattr(mod, 'apply_top_k_top_p'):
        raise RuntimeError(f'unsupported 310P sampler ABI in {mod.__name__}')
    mod.apply_top_k_top_p = _apply_top_k_top_p_npu_310p
    _info(f'native top-k/p filter in {mod.__name__}')


def _pin_lib(root, key, filename):
    # The upstream loaders otherwise try global fallbacks including older
    # development copies. Explicitly pin and verify, and never replace a DSO.
    target = (root / filename).resolve(strict=True)
    os.environ[key] = str(target)
    return target


def _verify_lib(lib, path):
    if lib is None or Path(lib._name).resolve() != path:
        raise RuntimeError(f'could not load the exact requested 310P DSO: {path}')
    _info(f'loaded {path}')


def _fused(mod, *, feature, path):
    from qwen4.patches import moe_gdn_310p as kernels
    _verify_lib(kernels.get_moe_gdn_lib(), path)
    method, cls = {
        'gdn_decode': (kernels._patch_310p_gdn_module, 'AscendGatedDeltaNetAttention310'),
        'gdn_norm': (kernels._patch_310p_layernorm_module, 'AscendRMSNormGated310'),
        'moe': (kernels._patch_310p_fused_moe_module, 'AscendMoERunner310'),
    }[feature]
    method(mod)
    if not getattr(getattr(mod, cls), '_qwen4_moe_gdn_310p_patched', False):
        raise RuntimeError(f'{feature} hook was not installed on {cls}')
    _info(f'armed {feature} on {cls}')


def _prefill(mod, *, path):
    from qwen4.patches import prefill_opt_310p as kernels
    _verify_lib(kernels.get_prefill_ascendc_lib(), path)
    # Patch the binding actually used by _forward_core; no QSA hooks.
    kernels._patch_gdn_chunk_module(mod)
    if not getattr(mod.chunk_gated_delta_rule_310, '_qwen4_prefill_opt_patched', False):
        raise RuntimeError('GDN prefill hook was not installed')
    _info('armed GDN prefill WY/solve/FwdHO')


def _dense_plan(named_modules, features):
    """Require the entire TP4 shape inventory before replacing any weight."""
    expected = {suffix: shape for f in features for suffix, shape in _DENSE[f].items()}
    plan = []
    counts = dict.fromkeys(expected, 0)
    for name, module in named_modules:
        if '.layers.' not in '.' + name or not hasattr(module, 'quant_method'):
            continue
        suffix = '.'.join(name.split('.')[-2:])
        if suffix not in expected:
            continue
        if tuple(module.weight.shape) != expected[suffix]:
            raise ValueError(f'{name}: expected {expected[suffix]}, got {module.weight.shape}')
        counts[suffix] += 1
        plan.append((name, module))
    for suffix, number in counts.items():
        wanted = {'shared_expert': 40, 'linear_attn': 30, 'self_attn': 10}[suffix.split('.')[0]]
        if number != wanted:
            raise ValueError(f'{suffix}: expected {wanted} distinct projections, got {number}')
    return plan


def _dense(mod, *, features):
    from qwen4.patches import runtime_opt_310p as runtime
    cls = mod.NPUModelRunner310V2
    if getattr(cls, '_o55_dense', False):
        return
    original = cls.load_model

    @functools.wraps(original)
    def load(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        import torch
        plan = _dense_plan(self.model.named_modules(), features)
        for name, layer in plan:
            if layer.weight.device.type != 'npu' or layer.weight.dtype != torch.float16:
                raise RuntimeError(f'{name} is not an unconverted FP16 NPU weight')
        if not runtime._register_w8a8_linear_custom_op():
            raise RuntimeError('W8A8 PrivateUse1 custom op is unavailable')
        for name, layer in plan:
            if not runtime._quantize_linear_module_w8a8_310p(layer):
                # Never resume serving after a partially completed conversion.
                raise RuntimeError(f'{name}: NZ W8A8 conversion failed; restart with option disabled')
        torch.npu.empty_cache()
        _info(f'converted {len(plan)} dense projections {sorted(features)}; BA remains FP16')
        return result

    cls.load_model = load
    cls._o55_dense = True


def _canvas(mod):
    from .ops_310p import install
    if not install():
        raise RuntimeError('canvas hook disabled after registration')


def register(on_module_imported):
    """Register opt-in post-import hooks using Stage 1's existing hook manager."""
    flags = {v.strip() for v in os.getenv('O55_STAGE2', '').split(',') if v.strip()}
    if flags - _FLAGS:
        raise ValueError(f'unknown O55_STAGE2 flags: {sorted(flags-_FLAGS)}')
    enabled = os.getenv('O55_CANVAS_310P') == '1'
    if not flags and not enabled:
        return
    root = Path(os.getenv('O55_KERNEL_DIR') or Path(__file__).with_name('build')).resolve()
    on_module_imported('vllm.model_executor.models.qwen3_5', _canvas_prefill)
    if enabled:
        on_module_imported('vllm.model_executor.models.qwen3_next', _canvas)
    if 'audit' in flags:
        on_module_imported(_PREFIX+'worker.v2.aclgraph', _graph_audit)
    if 'filter' in flags:
        for name in ('sample', 'sampler'):
            on_module_imported(_PREFIX+'worker.v2.'+name, _native_filter)
    if flags & {'moe', 'gdn_decode'}:
        path = _pin_lib(root, 'QWEN4_MOE_GDN_LIB', 'libo55_moe.so')
        os.environ.update(QWEN4_MOE_GDN_ASCENDC='1', QWEN4_GDN_MERGE_BA='0',
                          QWEN4_MOE_SHARED_OVERLAP='0', QWEN4_MOE_SHARED_CUBE='0')
        for feature, target in (('gdn_decode', 'attention.gdn_310'), ('gdn_norm', 'ops.layernorm'),
                                ('moe', 'fused_moe.fused_moe')):
            if ('gdn_decode' if feature == 'gdn_norm' else feature) in flags:
                on_module_imported(_PREFIX+target, functools.partial(_fused, feature=feature, path=path))
    if 'gdn_prefill' in flags:
        path = _pin_lib(root, 'QWEN4_PREFILL_ASCENDC_LIB', 'libo55_prefill.so')
        os.environ.update(QWEN4_PREFILL_OPT_310P='1', QWEN4_PREFILL_GDN_WY='1',
                          QWEN4_PREFILL_GDN_FWD_ASCENDC='1')
        on_module_imported(_PREFIX+'attention.gdn_310', functools.partial(_prefill, path=path))
    dense = flags.intersection(_DENSE)
    if dense:
        on_module_imported(_PREFIX+'worker.v2.model_runner', functools.partial(_dense, features=dense))
    _info(f'worker toggles {sorted(flags)}, canvas={enabled}')
