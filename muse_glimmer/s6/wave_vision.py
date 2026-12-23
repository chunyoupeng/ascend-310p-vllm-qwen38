"""Optional isolated ABC path for one inline PNG wholly inside B, with both delimiters."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
from dataclasses import replace
from functools import wraps
from http.client import HTTPConnection

from .layout import packet_rows

IMAGE = 200092
PNG = 'data:image/png;base64,'


def png_digest(url: str) -> str:
    if not isinstance(url, str) or not url.startswith(PNG) or len(url) > 120000:
        raise ValueError('expected a bounded inline PNG')
    data = base64.b64decode(url[len(PNG):], validate=True)
    if (len(data) < 24 or not data.startswith(b'\x89PNG\r\n\x1a\n\0\0\0\rIHDR')
            or not all(0 < n <= 2048 for n in struct.unpack('>II', data[16:24]))):
        raise ValueError('invalid PNG header or dimensions')
    return hashlib.sha256(data).hexdigest()


def single_image(payload: dict) -> dict | None:
    messages = payload.get('messages')
    if (not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict)
            or messages[0].get('role') != 'user' or not isinstance(messages[0].get('content'), list)
            or any(k in payload for k in ('tools', 'mm_processor_kwargs', 'media_io_kwargs'))):
        return None
    image = None
    for part in messages[0]['content']:
        if not isinstance(part, dict):
            return None
        if set(part) == {'type', 'text'} and part['type'] == 'text' and isinstance(part['text'], str):
            continue
        if image is not None or set(part) not in ({'image_url'}, {'image_url', 'uuid'}):
            return None
        try:
            png_digest(part['image_url'])
        except ValueError:
            return None
        image = part
    return image


def bind_image(image: dict, ids: list[int], rows: tuple[int, ...], opts: dict) -> bool:
    if len(rows) != 3 or IMAGE not in ids:
        return False
    start = ids.index(IMAGE) - 1
    end = start + ids.count(IMAGE) + 2
    if (not rows[0] <= start < end <= sum(rows[:2])
            or any(x != IMAGE for x in ids[start + 1:end - 1])):
        return False
    opts['wave_image'] = f"{png_digest(image['image_url'])}:{start}:{end}"
    # Never let gateway tokenization or an untrusted client UUID prime the trial.
    image['uuid'] = image_id(opts)
    return True


def image_id(opts: dict) -> str:
    return hashlib.sha256((opts['muse_wave'] + ':' + opts['wave_image']).encode()).hexdigest()


def bounds(opts: dict, rows: tuple[int, ...]) -> tuple[int, int]:
    value = opts['wave_image']
    if len(rows) != 3 or not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}:[0-9]{1,5}:[0-9]{1,5}', value):
        raise ValueError('invalid wave image descriptor')
    _, x, y = value.split(':')
    start, end = int(x), int(y)
    if not rows[0] <= start < start + 2 < end <= sum(rows[:2]):
        raise ValueError('image crosses a partition')
    return start, end


def image_prefix(port: int, model: str, ids: list[int], opts: dict, url: str) -> int:
    if png_digest(url) != opts['wave_image'].split(':')[0]:
        raise ValueError('image bytes do not match wave')
    # Send only the single PNG and the authenticated token prefix, not C's suffix.
    part = dict(image_url=url, uuid=image_id(opts))
    args = dict(opts, wave_prefix_ids=json.dumps(ids, separators=(',', ':')))
    body = dict(model=model, messages=[dict(role='user', content=[part])], max_tokens=1,
                seed=6251, temperature=0.6, top_p=0.95, top_k=20, vllm_xargs=args)
    conn = HTTPConnection('127.0.0.1', port, timeout=36)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with conn.getresponse() as resp:
            if resp.status != 200 or json.load(resp)['usage']['prompt_tokens'] != len(ids):
                raise ValueError('image helper rejected or changed the authenticated prefix')
    finally:
        conn.close()
    return len(ids)


def _check_feature(req, opts: dict, start: int, end: int) -> None:
    feature, = req.mm_features
    pos = feature.mm_position
    if (feature.modality != 'image' or feature.identifier != image_id(opts)
            or pos.offset != start or pos.length != end - start or pos.is_embed is None
            or pos.is_embed.tolist() != [False] + [True] * (end - start - 2) + [False]
            or req.prompt_token_ids[start + 1:end - 1] != [IMAGE] * (end - start - 2)):
        raise ValueError('incorrect Muse image feature identity, mask or positions')


def apply_prefix(req, rows: tuple[int, ...]) -> None:
    """Keep native preprocessing, replace B's transport template before KV allocation."""
    opts = req.sampling_params.extra_args
    start, end = bounds(opts, rows)
    ids = json.loads(opts.pop('wave_prefix_ids'))
    if (not isinstance(ids, list) or len(ids) != sum(rows[:2]) or any(type(t) is not int or t < 0 for t in ids)
            or hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest() != opts['wave_ab']
            or req.prompt_embeds is not None or req.prompt_is_token_ids is not None):
        raise ValueError('invalid image helper prefix')
    feature, = req.mm_features
    pos = feature.mm_position
    _check_feature(req, opts, pos.offset, pos.offset + end - start)
    if req.prompt_token_ids[pos.offset:pos.offset + pos.length] != ids[start:end]:
        raise ValueError('image start, placeholders or end differ between B and C')
    feature.mm_position = replace(pos, offset=start)
    req.prompt_token_ids = ids


def admit(req, role: str, limits: tuple[int, ...], *, fresh: bool = False) -> bool:
    opts = req.sampling_params.extra_args
    if 'wave_image' not in opts:
        return not req.mm_features
    rows = packet_rows(opts, limits)
    start, end = bounds(opts, rows)
    if role == 'A' or (role == 'C' and not fresh):
        return not req.mm_features
    _check_feature(req, opts, start, end)
    if fresh:
        data = req.mm_features[0].data
        # Hash preprocessed CPU pixels and patch grid on both hosts, not just the PNG.
        hashes = {}
        for name in ('pixel_values', 'image_grid_thw'):
            tensor = data[name].data
            if tensor.device.type != 'cpu':
                raise ValueError('expected CPU image features before encoder scheduling')
            array = tensor.contiguous().numpy()
            hashes[name] = dict(shape=list(array.shape), dtype=str(array.dtype),
                                sha256=hashlib.sha256(memoryview(array).cast('B')).hexdigest())
        print('[Muse vision] ' + json.dumps(dict(session=opts['muse_wave'], role=role,
              image=opts['wave_image'], features=hashes)), flush=True)
    if role == 'C':
        # All media positions are strictly before C's query range. B supplies their KV.
        # Leave the complete prompt IDs, absolute RoPE positions and C's decode untouched.
        req.mm_features = []
    return True


def install():
    if os.environ['MUSE_WAVE_ROLE'] != 'B':
        return
    from register_muse_glimmer_310p import on_module_imported
    limits = tuple(map(int, os.environ['MUSE_WAVE_LIMITS'].split(',')))

    def patch(module):
        original = module.InputProcessor.process_inputs

        @wraps(original)
        def process(self, *args, **kwargs):
            req = original(self, *args, **kwargs)
            opts = getattr(req.sampling_params, 'extra_args', None)
            if isinstance(opts, dict) and 'wave_image' in opts:
                apply_prefix(req, packet_rows(opts, limits))
            return req

        module.InputProcessor.process_inputs = process

    on_module_imported('vllm.v1.engine.input_processor', patch)
