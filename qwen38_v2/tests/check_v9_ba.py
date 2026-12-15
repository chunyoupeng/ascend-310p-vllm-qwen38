# SPDX-License-Identifier: Apache-2.0
"""Test-only load hook: check FP16 BA row splitting using actual TP weights.

Call install() in the isolated usercustomize after installing v8/v9 hooks.
Runs once per rank at model load, outside all measurements and captures.
"""


def check(model):
    import torch

    layers = getattr(model, 'language_model', model).model.layers
    gdns = [ly.linear_attn for ly in layers if ly.layer_type == 'linear_attention']
    if len(gdns) != 48:
        raise RuntimeError('expected 48 local GDN layers')
    device = gdns[0].in_proj_ba.weight.device
    with torch.inference_mode():
        for seed in (6251, 337):
            rng = torch.Generator().manual_seed(seed)
            for n in (4096, 3584):
                x = torch.randn(n, 5120, generator=rng, dtype=torch.float16).to(device)
                for gdn in gdns:
                    proj = gdn.in_proj_ba
                    expected, _ = proj(x)
                    if expected.shape != (n, 24) or expected.dtype != torch.float16:
                        raise RuntimeError(f'unexpected BA layout at {gdn.prefix}')
                    actual = torch.cat([proj(t)[0] for t in x.chunk(2)], dim=0)
                    ref = expected.cpu()
                    if not torch.isfinite(ref).all() or not ref.count_nonzero():
                        raise AssertionError(f'invalid BA reference: {gdn.prefix}')
                    if not torch.equal(ref.view(torch.int16), actual.cpu().view(torch.int16)):
                        raise AssertionError(f'BA differs: {gdn.prefix} rows={n} seed={seed}')
                print(f'[V9-BA] PASS bitwise 48 layers rows={n} seed={seed}', flush=True)


def install():
    import v8_pipeline

    orig = v8_pipeline._attach

    def attach(model, *args, **kwargs):
        orig(model, *args, **kwargs)
        check(model)

    v8_pipeline._attach = attach
