# SPDX-License-Identifier: Apache-2.0
"""Lazy ``MUSE_GLIMMER_PLUGINS=dflash2`` entry point for MRv2."""


def install():
    from register_muse_glimmer_310p import on_module_imported

    from .dflash2_muse_310p import install_hooks

    install_hooks(on_module_imported)
