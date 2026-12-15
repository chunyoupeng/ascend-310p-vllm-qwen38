"""Opt-in isolated v5 experiments; put this directory before the v5 patches."""
import os

if os.getenv('QWEN38_310P_PATCHES') == '1':
    try:
        import v8_first_touch
        import v8_pipeline_edges
        import v8_conv

        v8_first_touch.install()
        v8_pipeline_edges.install()
        v8_conv.install()
    except Exception as exc:
        # site.execusercustomize otherwise catches Exception and continues.
        raise SystemExit(f'Cannot initialize v8 worker: {exc}') from exc
