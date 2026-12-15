"""Opt-in isolated v11 experiments; put this directory before the v5 patches."""
import os

if os.getenv('QWEN38_310P_PATCHES') == '1':
    try:
        import v8_first_touch
        import v9_lookahead
        import v8_conv
        import v11_attn_prefill

        v8_first_touch.install()
        v9_lookahead.install()
        v8_conv.install()
        v11_attn_prefill.install()
    except Exception as exc:
        # site.execusercustomize otherwise catches Exception and continues.
        raise SystemExit(f'Cannot initialize v11 worker: {exc}') from exc
