# SPDX-License-Identifier: Apache-2.0
"""Opt-in lazy hook: MUSE_GLIMMER_PLUGINS=muse_shm_310p,muse_glimmer.csrc.plugin.

Only the target's SWA instances are changed. Keep variable-length prefill on
its eager reference; capture only uniform decode with persistent metadata.
"""


def _patch_swa(module):
    import os
    import torch
    from . import ops

    wide = os.getenv('MUSE_PREFILL_MODE') == 'stagger'
    original = module.install_window

    def install_window(impl):
        original(impl)
        if (
            type(impl).__name__ != "AscendAttentionBackendImpl310"
            or (impl.num_heads, impl.num_kv_heads, impl.head_size) != (8, 1, 128)
            or impl.sliding_window != 2048
            or abs(impl.scale - 128**-0.5) > 1e-7
        ):
            return
        fallback = impl.forward_impl

        def forward_impl(query, key, value, kv_cache, attn_metadata, output):
            md = attn_metadata
            length = md.seq_lens
            table = md.block_tables
            capture = (
                query.device.type == "npu" and torch.npu.is_current_stream_capturing()
            )
            # Eager mixed prompts and irregular batch ramps retain the validated
            # reference. Never let a graph capture Python length values.
            if (
                query.device.type != "npu"
                or query.dtype != torch.float16
                or impl.key_cache is None
                or impl.key_cache.shape[1:] not in ((8, 64, 16), (8, 128, 16))
                or length is None
                or table is None
                or table.ndim != 2
                or length.ndim != 1
                or len(length) != len(table)
                or not len(length)
            ):
                return fallback(query, key, value, kv_cache, md, output)
            batch = len(length)
            n = query.numel() // 1024
            if capture:
                state = md.attn_state.name
                if (
                    state not in ("SpecDecoding", "DecodeOnly")
                    or n % batch
                    or (state == "DecodeOnly" and n != batch)
                    or length.device != query.device
                ):
                    raise RuntimeError(
                        "Muse graph requires uniform decode and persistent device lengths"
                    )
            else:
                # The stock fused prefill is exact for an entire request
                # inside one window. Keep its rounding and avoid a redundant
                # cache read there. Never decide this from a captured length:
                # replay may cross 2048 without re-entering Python.
                lengths = getattr(md, "seq_lens_list", None)
                state = getattr(getattr(md, "attn_state", None), "name", None)
                if (
                    state in ("PrefillNoCache", "PrefillCacheHit", "ChunkedPrefill")
                    and lengths
                    and max(lengths) <= impl.sliding_window
                ):
                    return fallback(query, key, value, kv_cache, md, output)
                n = md.num_actual_tokens
                ends = md.actual_seq_lengths_q
                if (
                    not n
                    or n % batch
                    or n // batch > (8192 if wide and batch == 1 else 4096)
                    or list(ends) != list(range(n // batch, n + 1, n // batch))
                ):
                    return fallback(query, key, value, kv_cache, md, output)
                if length.device != query.device:
                    length = length.to(device=query.device, non_blocking=True)
                    # Metadata may be shared with a native ATB Full-Attn layer,
                    # whose prefill requires the original CPU lengths.
            q = query.view(-1, 1024)[:n].contiguous()
            dst = output.view(-1, 1024)
            if not capture and batch == 1 and n > 4096:
                # The original writer already populated all KV pages. The first
                # query slice must end *before* the tail, not at the full length.
                split = ((n + 63) // 64) * 32
                for a, b, end in ((0, split, length - (n - split)), (split, n, length)):
                    dst[a:b].copy_(ops.attention(q[a:b], impl.key_cache, impl.value_cache, table, end, 2048))
            else:
                dst[:n].copy_(ops.attention(q, impl.key_cache, impl.value_cache, table, length, 2048))
            if len(dst) > n:
                dst[n:].zero_()
            return output

        impl.forward_impl = forward_impl

    module.install_window = install_window


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported("muse_swa_310p", _patch_swa)
