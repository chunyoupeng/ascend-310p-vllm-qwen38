"""Single-prompt MiniCPM-o 5.5 frontend for the vLLM worker bridge."""
import base64
import binascii
import io
import json
import math
import threading
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageOps
from scipy.signal import resample_poly
from torch import nn

from ._checkpoint import Checkpoint, voice_path


@dataclass
class PreparedPrompt:
    token_ids: list[int]
    embeddings: torch.Tensor  # CPU FP16 [S, 2048]
    position_ids: torch.Tensor  # CPU int64 [3, S], excludes HF's causal text row
    rope_delta: int  # decode position = logical sequence length + rope_delta


def _inline(data, kind):
    if not isinstance(data, str) or len(data) > 32 * 1024 * 1024:
        raise ValueError('Missing or oversized inline media (32 MiB encoded limit)')
    if data.startswith('data:'):
        header, _, data = data.partition(',')
        if not header.startswith('data:' + kind + '/') or not header.endswith(';base64'):
            raise ValueError('Expected a matching base64 data URI')
    elif kind != 'audio':
        raise ValueError('Use inline media data URIs, not file or network URLs')
    try:
        return io.BytesIO(base64.b64decode(data, validate=True))
    except binascii.Error as exc:
        raise ValueError('Invalid base64 media') from exc


def read_audio(source):
    """Decode a local file/BytesIO to finite mono 16 kHz FP32 before Whisper FFT."""
    with sf.SoundFile(source) as f:
        if not 1000 <= f.samplerate <= 192000 or f.channels > 8 or not 0.1 <= f.frames / f.samplerate <= 120:
            raise ValueError('Expected 0.1–120 s of audio, at most 8 channels')
        mono = f.read(dtype='float32', always_2d=True).mean(axis=1)
        rate = f.samplerate
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor)
    if not np.isfinite(mono).all():
        raise ValueError('Non-finite audio')
    return mono.astype(np.float32, copy=False)


def _video_frames(source):
    # Local in-memory MP4 only. Never let demuxers resolve external playlists.
    import av
    with av.open(source, format='mp4', options={'protocol_whitelist': 'pipe'}) as container:
        if not container.streams.video:
            raise ValueError('No video track')
        stream = container.streams.video[0]
        if stream.width * stream.height > 4096 * 2160:
            raise ValueError('Video exceeds 4K')
        stride = max(1, round(float(stream.average_rate or 1)))
        for i, frame in enumerate(container.decode(video=0)):
            if i >= 1800 or i // stride >= 16:
                break
            if i % stride == 0:
                yield frame.to_image()


def _parts(content):
    for part in content if isinstance(content, list) else [content]:
        if part is None:
            continue
        if isinstance(part, (str, Image.Image, np.ndarray)):
            yield part
            continue
        if not isinstance(part, dict):
            raise ValueError('Invalid message content')
        kind = part.get('type')
        if kind in ('text', 'input_text'):
            yield part['text']
        elif kind in ('image_url', 'video_url'):
            value = part[kind]
            resource = _inline(value['url'] if isinstance(value, dict) else value, kind[:-4])
            if kind == 'video_url':
                yield from _video_frames(resource)
            else:
                with Image.open(resource) as image:
                    if image.width * image.height > 16_000_000:
                        raise ValueError('Image exceeds 16 megapixels')
                    yield ImageOps.exif_transpose(image).convert('RGB')
        elif kind == 'input_audio':
            yield read_audio(_inline(part['input_audio']['data'], 'audio'))
        else:
            raise ValueError(f'Unsupported content part: {kind}')


def _messages(messages):
    result, images, audio, turns = [], [], [], []
    for i, message in enumerate(messages):
        pieces = []
        for item in _parts(message.get('content')):
            if isinstance(item, Image.Image):
                if len(images) >= 16:
                    raise ValueError('Too many frames or images (limit 16)')
                images.append(item.convert('RGB'))
                pieces.append('(<image>./</image>)')
            elif isinstance(item, np.ndarray):
                if item.ndim != 1 or item.size < 1600 or not np.isfinite(item).all():
                    raise ValueError('Expected mono 16 kHz samples, at least 0.1 s')
                if sum(map(len, audio)) + item.size > 120 * 16000:
                    raise ValueError('Audio exceeds 120 seconds')
                audio.append(item.astype(np.float32, copy=False))
                turns.append(i)
                pieces.append('<audio>./</audio>')
            elif isinstance(item, str):
                pieces.append(item)
            else:
                raise ValueError('Invalid text content')
        msg = {**message, 'content': '\n'.join(pieces)}
        if msg.get('tool_calls'):
            msg['tool_calls'] = deepcopy(msg['tool_calls'])
            for call in msg['tool_calls']:
                fn = call.get('function', call)
                if isinstance(fn.get('arguments'), str):
                    fn['arguments'] = json.loads(fn['arguments'] or '{}')
                if not isinstance(fn.get('arguments', {}), dict):
                    raise ValueError('Tool arguments must be JSON objects')
        result.append(msg)
    return result, images, audio, turns


def canvas_positions(model, data):
    # The bundled algorithm connects source images, irregular slices and row
    # breaks on one canvas. A Qwen image_grid_thw or arange is not equivalent.
    ids, delta = model._compute_canvas_position_ids(
        data['input_ids'], data.get('attention_mask'), data['image_bound'], data['tgt_sizes']
    )
    positions = ids[1:, 0].long().cpu().contiguous()
    return positions, int(delta.item())


class MediaFrontend:
    def __init__(self, model_dir, device='cpu', *, dtype=torch.float16, weights_dir=None, max_length=8192):
        self.checkpoint = ck = Checkpoint(model_dir, device, dtype, weights_dir)
        self.model = model = ck.shell()
        model.processor = ck.code.MiniCPMOProcessor.from_pretrained(
            str(ck.root), trust_remote_code=True, local_files_only=True
        )
        self.tokenizer = model.processor.tokenizer
        model.llm = nn.Module()
        model.llm.config = SimpleNamespace()
        model.llm.model = nn.Module()
        model.llm.model.embed_tokens = ck.embedding()
        self.max_length = max_length
        self._lock = threading.Lock()

    def _ensure_towers(self, images, audio):
        model, ck = self.model, self.checkpoint
        if images and not hasattr(model, 'resampler'):
            # Both towers have no nonpersistent buffers in transformers 5.27.
            # Avoid filling ~865M random parameters before strict assign=True.
            with torch.device('meta'):
                vision = model.init_vision_module()
                merger = model.init_resampler(model.embed_dim, vision.embed_dim)
            model.vpm = ck.load('vpm', vision)
            model.resampler = ck.load('resampler', merger)
        if audio and not hasattr(model, 'audio_projection_layer'):
            with torch.device('meta'):
                whisper = model.init_audio_module()
                projector = ck.code.MultiModalProjector(whisper.config.d_model, model.embed_dim)
            model.apm = ck.load('apm', whisper)
            model.audio_encoder_layer = -1
            step = model.config.audio_pool_step
            model.audio_avg_pooler = nn.AvgPool1d(step, stride=step)
            model.audio_projection_layer = ck.load('audio_projection_layer', projector)
        model.eval()

    @torch.inference_mode()
    def prepare(self, messages, tools=None, use_tts_template=False, enable_thinking=False, *, max_slice_nums=None):
        with self._lock:
            msgs, images, audio, turns = _messages(messages)
            prompt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, tools=tools or None,
                use_tts_template=bool(use_tts_template or audio), enable_thinking=enable_thinking,
            )
            return self._encode(prompt, images, audio, turns, max_slice_nums)

    def _encode(self, prompt, images, audio, turns, max_slice_nums):
        model = self.model
        data = model.processor(
            [prompt], [images], [audio], [turns], return_tensors='pt',
            max_slice_nums=max_slice_nums, use_image_id=model.config.use_image_id,
            stream_input=False, downsample_mode=model.config.downsample_mode,
        )
        tokens = data['input_ids'][0].tolist()
        if not 0 < len(tokens) <= self.max_length:
            raise ValueError(f'Prompt length {len(tokens)} exceeds allowed range 1..{self.max_length}')
        positions, delta = canvas_positions(model, data)
        self._ensure_towers(images, audio)
        data = data.to(self.checkpoint.device)
        embeds, _ = model.get_vllm_embedding(data)
        if audio:
            embeds = model.get_omni_embedding(data, embeds, chunk_length=model.config.audio_chunk_length)
        embeds = embeds[0].to('cpu', dtype=torch.float16).contiguous()
        if not torch.isfinite(embeds).all():
            raise RuntimeError('Non-finite media embeddings')
        return PreparedPrompt(tokens, embeds, positions, delta)

    @torch.inference_mode()
    def prepare_speech(self, text, voice='en'):
        """Teacher-forced prompt and half-open range for the rank-0 hidden-state tap."""
        if not isinstance(text, str) or not text.strip() or '<|' in text:
            raise ValueError('Speech input must be non-empty plain text')
        with self._lock:
            ref = read_audio(voice_path(self.checkpoint.root, voice))
            system = self.model.get_sys_prompt(ref, mode='voice_cloning', language=voice)
            request = '请朗读以下内容：' if voice == 'zh' else 'Read this text aloud: '
            msgs, images, audio, turns = _messages([system, {'role': 'user', 'content': request + text}])
            prompt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, use_tts_template=True,
            )
            result = self._encode(prompt + text + '<|tts_eos|>', images, audio, turns, None)
            bos = self.tokenizer.convert_tokens_to_ids('<|tts_bos|>')
            eos = self.tokenizer.convert_tokens_to_ids('<|tts_eos|>')
            start = result.token_ids.index(bos) + 1
            end = result.token_ids.index(eos, start)
            if end <= start:
                raise ValueError('No spoken tokens')
            return result, start, end
