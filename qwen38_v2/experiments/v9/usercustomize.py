"""Opt-in isolated v5 experiments; put this directory before the v5 patches."""
import os

if os.getenv('QWEN38_310P_PATCHES') == '1':
    try:
        import v8_first_touch
        import v9_pipeline
        import v8_conv

        v8_first_touch.install()
        v9_pipeline.install()
        v8_conv.install()
    except Exception as exc:
        # site.execusercustomize otherwise catches Exception and continues.
        raise SystemExit(f'Cannot initialize v9 worker: {exc}') from exc
