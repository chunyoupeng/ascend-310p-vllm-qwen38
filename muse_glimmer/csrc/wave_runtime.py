# SPDX-License-Identifier: Apache-2.0
"""Lab-only sequence-parallel prefill for a single text request, three TP4s.

The scheduler allocates the entire causal prefix on each participating host.
Only the worker's query range is local. All previous global KV and the SWA
boundary are produced concurrently, never taken from a prefix cache. The
terminal host keeps the full request, absolute positions and normal decode.
"""

import copy
import functools
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter


_active = None  # One synchronous model execution per worker; max_num_seqs=1.


def token_digest(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def local_batch(output, req, start, count):
    """Private worker view. Never alter engine-side accounting or token buffers."""
    if (len(output.scheduled_new_reqs) != 1 or output.num_scheduled_tokens != {req.req_id: start + count}
            or req.num_computed_tokens or len(req.prompt_token_ids) != start + count
            or req.mm_features or output.scheduled_spec_decode_tokens):
        raise RuntimeError('wave requires one fresh, fully allocated text prefill')
    batch = copy.copy(output)
    local = copy.copy(req)
    local.num_computed_tokens = start
    batch.scheduled_new_reqs = [local]
    batch.total_num_scheduled_tokens = count
    batch.num_scheduled_tokens = {req.req_id: count}
    return batch


def transfers(role, rows, layer):
    """Logical [start,count] of each incoming packet. Never import the local tail."""
    a, b, _ = rows
    if role == 'A':
        return {}
    if layer % 4 != 3:
        return {'A': (a - 2048, 2048)} if role == 'B' else {'B': (a + b - 2048, 2048)}
    return {'A': (0, a)} if role == 'B' else {'A': (0, a), 'B': (a, b)}


def _view(tensor):
    return memoryview(tensor.numpy()).cast('B')


class Wave:
    def __init__(self, wire, role, rows, req, audit):
        self.wire, self.role, self.rows = wire, role, rows
        self.count = rows['ABC'.index(role)]
        self.end = len(req.prompt_token_ids)
        self.owned = {p for group in req.block_ids for p in group if p > 0}
        self.audit = hashlib.sha256() if audit else None
        self.plans = {}
        self.buffers = []
        self.layer = 0
        self.wait = 0.

    def buffer(self, count):
        import torch
        # A sender thread can still be reading a layer after exchange returns.
        buf = torch.empty((2, count * 128), device='cpu', dtype=torch.float16, pin_memory=True)
        self.buffers.append(buf)
        return buf

    def process(self, impl, key, value, md):
        from .wave_tokens import TokenPlan, export_tokens
        i = self.layer
        full = i % 4 == 3
        if (i >= 52 or (impl.sliding_window == 2048) == full or md.num_actual_tokens != self.count
                or md.actual_seq_lengths_q != [self.count] or len(md.seq_lens) != 1
                or (self.role != 'A' and md.attn_state.name not in ('ChunkedPrefill', 'PrefillCacheHit'))):
            raise RuntimeError(f'invalid wave metadata: {i=} {md.attn_state=} {md.num_actual_tokens=}')
        k, v = impl.key_cache, impl.value_cache
        capacity, _, page, _ = k.shape
        send = None
        if self.wire.sender or self.audit is not None:
            # A/B are whole-page aligned. Audit all four ranks on those hosts.
            n = self.count if full else 2048
            if self.role != 'C':
                packed = self.buffer(n)
                export_tokens(key.reshape(-1, 128)[:self.count][-n:],
                              value.reshape(-1, 128)[:self.count][-n:], packed, page)
                if self.audit is not None:
                    self.audit.update(_view(packed))
                if self.wire.sender:
                    send = _view(packed)
        incoming = transfers(self.role, self.rows, i)
        bufs = {src: self.buffer(n) for src, (_, n) in incoming.items()}
        t = perf_counter()
        self.wire.exchange(i, send, {src: _view(buf) for src, buf in bufs.items()})
        self.wait += perf_counter() - t
        if incoming:
            # Restrict validation to the live absolute table. Padded columns
            # after this request may contain recycled physical IDs.
            width = (self.end + page - 1) // page
            table = tuple(md.block_tables[0, :width].cpu().tolist())
            if len(table) != width:
                raise RuntimeError('short absolute block table')
            for src, (start, n) in incoming.items():
                ident = (table, start, n, page, capacity)
                if ident not in self.plans:
                    self.plans[ident] = TokenPlan(table, start=start, count=n, page_size=page,
                                                  capacity=capacity, owned=self.owned, device=k.device)
                self.plans[ident].fill(k, v, bufs[src])
        self.layer += 1


def _patch_backend(module):
    cls = module.AscendAttentionBackendImpl310
    original = cls.reshape_and_cache

    @functools.wraps(original)
    def store(self, query, key, value, kv_cache, attn_metadata, output):
        result = original(self, query, key, value, kv_cache, attn_metadata, output)
        if _active is not None:
            _active.process(self, key, value, attn_metadata)
        return result

    cls.reshape_and_cache = store


def _patch_runner(module, role, limits, hosts, port, secret):
    from .wave_schedule import partition
    from .wave_wire import WaveWire

    cls = module.NPUModelRunner310V2
    original = cls.execute_model

    @functools.wraps(original)
    def execute(self, scheduler_output, *args, **kwargs):
        global _active
        requests = scheduler_output.scheduled_new_reqs if scheduler_output is not None else []
        req = requests[0] if len(requests) == 1 else None
        spec = partition(req.sampling_params, role, limits, len(req.prompt_token_ids or [])) if req else None
        if spec is None:
            return original(self, scheduler_output, *args, **kwargs)
        from vllm.distributed import get_tensor_model_parallel_rank
        session, start, count = spec
        opts = req.sampling_params.extra_args
        rows = (*limits[:2], int(opts['wave_tail']))
        if (not 3072 <= rows[2] <= limits[2] or rows[2] % 32 or rows['ABC'.index(role)] != count
                or start + count != sum(rows[:'ABC'.index(role) + 1]) or _active is not None):
            raise RuntimeError('inconsistent wave partition')
        # Authenticate the two prompt prefixes on every host that consumes them.
        digests = [opts['wave_a'], opts['wave_ab']]
        for end, expected in zip((rows[0], sum(rows[:2])), digests):
            if end <= start + count and token_digest(req.prompt_token_ids[:end]) != expected:
                raise RuntimeError('wave prefix token mismatch')
        topic = session + ':' + hashlib.sha256(''.join(digests).encode()).hexdigest()
        batch = local_batch(scheduler_output, req, start, count)
        rank = get_tensor_model_parallel_rank()
        t = perf_counter()
        wire = WaveWire(role, rank, hosts, port, topic, secret, rows, timeout=18)
        wave = Wave(wire, role, rows, req, opts.get('wave_audit') == 1)
        _active = wave
        try:
            result = original(self, batch, *args, **kwargs)
            if wave.layer != 52:
                raise RuntimeError(f'incomplete wave execution, layers={wave.layer}')
        finally:
            _active = None
            wire.close()
        print('[Muse wave] ' + json.dumps(dict(session=session, role=role, rank=rank,
              start=start, rows=count, layers=wave.layer, wait_s=wave.wait, elapsed_s=perf_counter() - t,
              kv=wave.audit.hexdigest() if wave.audit is not None and role != 'C' else None)), flush=True)
        return result

    cls.execute_model = execute


def install():
    from register_muse_glimmer_310p import on_module_imported
    from . import wave_schedule

    role = os.environ['MUSE_WAVE_ROLE']
    limits = tuple(map(int, os.environ['MUSE_WAVE_LIMITS'].split(',')))
    hosts = tuple(os.environ['MUSE_WAVE_HOSTS'].split(','))
    port = int(os.environ['MUSE_WAVE_PORT'])
    secret = Path('/run/muse-wave-key').read_bytes()
    if (role not in ('A', 'B', 'C') or len(limits) != 3 or len(hosts) != 3 or len(secret) != 32
            or os.environ['MUSE_PREFIX_CACHE_310P'] != '0' or os.environ['MUSE_PREFILL_MODE'] != 'stagger'):
        raise ValueError('invalid isolated wave configuration')
    wave_schedule.install(on_module_imported, role, limits)
    on_module_imported('vllm_ascend._310p.attention.attention_v1', _patch_backend)
    on_module_imported('vllm_ascend._310p.worker.v2.model_runner',
                       lambda m: _patch_runner(m, role, limits, hosts, port, secret))
