"""Isolated R2 short text prefix-hit experiment. No opt-in, no changed QKV math."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
import hashlib
import json
from types import SimpleNamespace


@dataclass
class Audit:
    mode: str
    start: int
    rows: int
    digest: str
    layers: int = 0
    rope: int = 0
    mismatches: int = 0

    def complete(self) -> bool:
        return self.layers == 52 and self.rope == 39 and self.mismatches == 0


_current: ContextVar[Audit | None] = ContextVar('muse_hot_qk', default=None)


def _turn(output) -> Audit | None:
    if output is None or len(output.scheduled_new_reqs) != 1:
        return None
    req = output.scheduled_new_reqs[0]
    opts = getattr(req.sampling_params, 'extra_args', None) or {}
    mode = opts.get('muse_hot_qk')
    if mode not in ('audit', 'joint') or 'muse_wave' in opts or req.mm_features:
        return None
    start = req.num_computed_tokens
    rows = output.total_num_scheduled_tokens
    ids = req.prompt_token_ids
    if (not start or start % 128 or not 33 <= rows <= 64 or ids is None or start + rows != len(ids)
            or output.num_scheduled_tokens != {req.req_id: rows} or output.scheduled_spec_decode_tokens):
        return None
    digest = hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()
    return Audit(mode, start, rows, digest)


def _patch_runner(module):
    cls = module.NPUModelRunner310V2
    original = cls.execute_model
    verified: dict[int, str] = {}  # Per worker/process; only keep the last audited input for each width.

    @wraps(original)
    def execute(self, scheduler_output, *args, **kwargs):
        turn = _turn(scheduler_output)
        if turn is None:
            return original(self, scheduler_output, *args, **kwargs)
        from vllm.distributed import get_tensor_model_parallel_rank

        if turn.mode == 'audit':
            verified.pop(turn.rows, None)
        elif verified.get(turn.rows) != turn.digest:
            # Unverified input stays native. Missing trace disqualifies the experiment.
            return original(self, scheduler_output, *args, **kwargs)
        token = _current.set(turn)
        try:
            result = original(self, scheduler_output, *args, **kwargs)
        finally:
            _current.reset(token)
        if turn.complete() and turn.mode == 'audit':
            verified[turn.rows] = turn.digest
        print('[Muse hot QK] ' + json.dumps(dict(rank=get_tensor_model_parallel_rank(),
              complete=turn.complete(), **asdict(turn))), flush=True)
        return result

    cls.execute_model = execute


def _patch_attention(module):
    cls = module.MuseGlimmerAttention
    original = cls.attend

    @wraps(original)
    def attend(self, positions, hidden_states):
        turn = _current.get()
        if turn is None:
            return original(self, positions, hidden_states)
        import torch
        from .bench_hot_qk import joint

        if (hidden_states.device.type != 'npu' or torch.npu.is_current_stream_capturing()
                or hidden_states.dtype != torch.float16 or tuple(hidden_states.shape) != (turn.rows, 6656)
                or (self.q_size, self.kv_size, self.head_dim) != (1024, 128, 128)
                or not self.use_qk_norm or self.layer_idx != turn.layers or positions.numel() != turn.rows):
            return original(self, positions, hidden_states)
        turn.layers += 1
        turn.rope += int(self.rotary_emb is not None)
        if turn.mode == 'joint':
            return joint(self, positions, hidden_states)

        # Audit exactly the same real projection twice. Only the reference
        # reaches the cache writer, attention and later layers, even on failure.
        qkv, _ = self.qkv_proj(hidden_states)
        frame = SimpleNamespace(q_size=self.q_size, kv_size=self.kv_size, head_dim=self.head_dim,
                                use_qk_norm=True, scale_query_by=self.scale_query_by, qk_norm=self.qk_norm,
                                rotary_emb=self.rotary_emb, qkv_proj=lambda _: (qkv, None),
                                attn=lambda q, k, v: (q, k, v))
        expected = original(frame, positions, hidden_states)
        candidate = joint(frame, positions, hidden_states)
        for ref, value in zip(expected, candidate):
            a = ref.cpu().contiguous().view(torch.int16)
            b = value.cpu().contiguous().view(torch.int16)
            turn.mismatches += int((a != b).sum())
        return self.attn(*expected)

    cls.attend = attend


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported('muse_glimmer_310p', _patch_attention)
    on_module_imported('vllm_ascend._310p.worker.v2.model_runner', _patch_runner)
