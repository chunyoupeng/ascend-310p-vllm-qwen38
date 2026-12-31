"""Private, request-scoped tensor bridge between the local HF frontend and MRv2.

Token IDs still go through vLLM scheduling/sampling. At prefill only, replace
those IDs' embeddings and 3D positions with HF MiniCPM-o canvas features. No
pickle, network tensor endpoint, or client-controlled filesystem paths.
"""
from __future__ import annotations

import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(os.getenv('O55_BRIDGE_DIR', '/tmp/o55-bridge'))
REQUEST = re.compile(r'^cmpl-(o55[0-9a-f]{32})-0(?:-|$)')


@contextmanager
def publish(prompt, capture=None):
    n = len(prompt.token_ids)
    start, end = capture or (0, 0)
    if capture and not (0 <= start < end <= n):
        raise ValueError('Invalid speech span')
    if prompt.position_ids.shape != (3, n) or prompt.embeddings.shape != (n, 2048):
        raise ValueError('Expected canvas [3,S] and embeddings [S,2048]')
    if not torch.isfinite(prompt.embeddings).all() or prompt.embeddings.dtype != torch.float16:
        raise ValueError('Expected finite FP16 embeddings')
    key = 'o55' + uuid4().hex
    ROOT.mkdir(exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=key + '-', dir=ROOT) as name:
        path = Path(name)
        save_file({'embeds': prompt.embeddings.cpu().contiguous(),
                   'positions': prompt.position_ids.cpu().long().contiguous(),
                   'ids': torch.tensor(prompt.token_ids, dtype=torch.long),
                   'info': torch.tensor([int(prompt.rope_delta), start, end], dtype=torch.long)},
                  path / 'input.safetensors')
        yield path


def request_id(path):
    return path.name.split('-')[0]


def read_result(path, capture=None, tp=4):
    if not all((path / f'used-{rank}').is_file() for rank in range(tp)):
        raise RuntimeError('Missing TP media acknowledgment; refusing a text-only fallback')
    if capture:
        start, end = capture
        chunks = []
        for file in sorted(path.glob('hidden-*.safetensors')):
            if int(file.stem.split('-')[1]) != start:
                raise RuntimeError('Noncontiguous teacher-forcing capture')
            rows = load_file(file)['hidden']
            start += len(rows)
            chunks.append(rows)
        if start != end:
            raise RuntimeError('Missing teacher-forcing hidden states')
        return torch.cat(chunks)


def _load(req):
    match = REQUEST.match(req.req_id)
    if not match:
        return None
    path = next(ROOT.glob(match[1] + '-*'), None)
    if path is None:
        return None  # client cancelled before scheduling
    try:
        data = load_file(path / 'input.safetensors')
    except FileNotFoundError:
        return None
    if data['ids'].tolist() != req.prompt_token_ids:
        return None  # gateway checks all ranks' acknowledgments
    return path, data


def _save_hidden(state, output):
    for path, start, left, right in state._o55_capture:
        rows = output[left:right].detach().cpu().contiguous()
        try:
            save_file({'hidden': rows}, path / f'hidden-{start:09d}.safetensors')
        except Exception:
            # A disconnected client may already have removed its temporary dir.
            if path.exists():
                raise
    state._o55_capture.clear()


def patch_state(cls, rank=None):
    """Patch the verified v0.34-310P model-state contract, not global torch ops."""
    if getattr(cls, '_o55_installed', False):
        return
    add, remove, prepare = cls.add_request, cls.remove_request, cls.prepare_inputs

    def add_request(self, req_index, new_req_data):
        add(self, req_index, new_req_data)
        media = _load(new_req_data)
        if media is None or self.rope_state is None:
            # Gateway requires four acknowledgments; reject rather than crashing
            # the entire engine if upstream disabled the MRoPE state.
            return
        if not hasattr(self, '_o55_media'):
            self._o55_media = {}
            self._o55_capture = []
            self._o55_rank = torch.distributed.get_rank() if rank is None else rank
            if self._o55_rank == 0:
                self.model.register_forward_hook(lambda model, args, out: _save_hidden(self, out))
        path, data = media
        delta, start, end = data['info'].tolist()
        self._o55_media[new_req_data.req_id] = (path, data['embeds'], start, end)
        rope = self.rope_state
        rope.prefill_delta.np[req_index] = delta
        # On preemption, scheduler prefill also includes the already generated tail.
        tail = len(new_req_data.prefill_token_ids) - len(data['ids'])
        for dim in range(3):
            row = data['positions'][dim].tolist()
            row.extend(range(len(row) + delta, len(row) + delta + tail))
            rope.prefill_positions.stage_write(3 * req_index + dim, 0, row)

    def remove_request(self, req_id):
        getattr(self, '_o55_media', {}).pop(req_id, None)
        return remove(self, req_id)

    def prepare_inputs(self, input_batch, req_states):
        result = prepare(self, input_batch, req_states)
        if not getattr(self, '_o55_media', None):
            return result
        embeddings = None
        for batch, slot in enumerate(input_batch.idx_mapping_np):
            media = self._o55_media.get(req_states.index_to_req_id.get(int(slot)))
            if media is None:
                continue
            path, features, start, end = media
            offset = int(req_states.num_computed_tokens_np[slot])
            left, right = map(int, input_batch.query_start_loc_np[batch:batch+2])
            count = min(right - left, len(features) - offset)
            if count <= 0:
                continue  # generated tokens use normal TP embeddings
            if embeddings is None:
                # Other requests in the same microbatch may be text or decode.
                embeddings = self.model.embed_input_ids(input_batch.input_ids)
            embeddings[left:left+count].copy_(features[offset:offset+count])
            lo, hi = max(offset, start), min(offset + count, end)
            if self._o55_rank == 0 and lo < hi:
                self._o55_capture.append((path, lo, left + lo - offset, left + hi - offset))
            if offset + count == len(features):
                try:
                    (path / f'used-{self._o55_rank}').touch()
                except FileNotFoundError:
                    pass
        if embeddings is not None:
            result.update(input_ids=None, inputs_embeds=embeddings)
        return result

    cls.add_request, cls.remove_request, cls.prepare_inputs = add_request, remove_request, prepare_inputs
    cls._o55_installed = True
