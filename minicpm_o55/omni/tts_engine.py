"""Native MiniCPMTTS (one 25 Hz codebook) and Step-Audio2 Token2wav."""
import io
import threading
import wave
from typing import Iterator

import torch
from torch.nn.utils.parametrize import remove_parametrizations

from ._checkpoint import Checkpoint, voice_path


def _condition(model, token_ids, hidden_states):
    """Match _generate_speech_non_streaming: merge text + semantic, then two controls."""
    tts = model.tts
    config = tts.config
    if config.condition_type != 'tokens_and_hidden_merge' or not config.disable_spk_emb:
        raise ValueError('Expected MiniCPM-o 5.5 semantic conditioning without speaker slots')
    weight = tts.emb_text.weight
    ids = torch.as_tensor(token_ids, dtype=torch.long, device=weight.device)
    if ids.ndim != 1 or not ids.numel() or ids.min() < 0 or ids.max() >= config.num_text_tokens:
        raise ValueError('Missing or unsupported spoken text token IDs')
    if hidden_states is None or tuple(hidden_states.shape) != (ids.numel(), config.llm_dim):
        raise ValueError('Expected one final LLM hidden state per spoken token, excluding BOS/EOS')
    if not torch.isfinite(hidden_states).all():
        raise ValueError('Non-finite LLM hidden states')
    semantic = tts.projector_semantic(hidden_states.to(weight))
    if config.normalize_projected_hidden:
        semantic = model._normalize_projected(semantic, tts.projector_semantic_norm)
    controls = ids.new_tensor([config.text_eos_token_id, config.audio_bos_token_id])
    return torch.cat([tts.emb_text(ids) + semantic, tts.emb_text(controls)]).unsqueeze(0)


def _stream_pcm(vocoder, codes, ref):
    # Causal flow holds three codes as right context. They must be replayed in
    # the next chunk, including a final chunk consisting only of those codes.
    vocoder.set_stream_cache(str(ref))
    buffer = []
    for code in codes:
        buffer.append(code)
        if len(buffer) == 28:
            yield vocoder.stream(buffer, last_chunk=False)
            buffer = buffer[25:]
    if not buffer:
        raise RuntimeError('Talker produced no speech codes')
    yield vocoder.stream(buffer, last_chunk=True)


class TTSEngine:
    """Accept teacher-forced IDs + matching final LLM states, not text-only surrogate features."""

    def __init__(self, model_dir, device='cpu', *, dtype=torch.float16, weights_dir=None,
                 n_timesteps=10, max_codes=2048):
        from stepaudio2 import Token2wav

        self.checkpoint = ck = Checkpoint(model_dir, device, dtype, weights_dir)
        self.model = ck.shell()
        with torch.device('meta'):
            talker = self.model.init_tts_module()
        # Llama's only nonpersistent buffers are the two rotary frequency
        # vectors. Rebuild them in FP32 outside meta before placing the model.
        rotary = type(talker.model.rotary_emb)
        talker.model.rotary_emb = rotary(talker.model.config)
        self.model.tts = tts = ck.load('tts', talker)
        if tts.config.num_vq != 1 or tts.config.num_audio_tokens != 6562:
            raise ValueError('Expected the 6562-entry S3 codebook')
        # Resolve fixed weight normalization once, not over 5M values per code.
        head = tts.head_code[0].float()
        remove_parametrizations(head, 'weight', leave_parametrized=True)
        head.to(dtype=dtype)
        self.sampling = ck.code.TTSSamplingParams()
        self.max_codes = max_codes
        # CV3 integrates phase in float64 and uses complex ISTFT. Neither should
        # be downcast or sent to 310P, even with the Llama Talker on an NPU.
        self.vocoder = Token2wav(ck.root / 'assets/token2wav_causal_vocoder',
                                 float16=False, n_timesteps=n_timesteps, device='cpu')
        self._lock = threading.Lock()  # causal Token2wav maintains mutable stream caches

    @torch.inference_mode()
    def _codes(self, token_ids, hidden_states) -> Iterator[int]:
        # Same sampling order as MiniCPMTTS.generate, yielding before EOS. The
        # upstream generate(streaming=True) raises NotImplementedError.
        tts = self.model.tts
        x = _condition(self.model, token_ids, hidden_states)
        limit = min(self.max_codes, tts.config.max_position_embeddings - x.size(1))
        if limit <= 0:
            raise ValueError('Input exhausts Talker context')
        p = self.sampling
        warpers, processors = self.checkpoint.code.gen_logits(
            num_code=tts.config.num_audio_tokens, top_p=p.top_p, top_k=p.top_k,
            repetition_penalty=p.repetition_penalty,
        )
        cache = None
        history = torch.empty(1, limit, dtype=torch.long)
        for i in range(limit):
            output = tts.model(inputs_embeds=x, cache=cache, use_cache=True, output_attentions=False)
            cache = output.cache
            # Small 6562-wide sampler stays in CPU FP32 (including top-p sort).
            logits = tts.head_code[0](output.last_hidden_state[:, -1]).float().cpu() / p.temperature
            if i:
                for processor in (*processors, *warpers):
                    logits = processor(history[:, :i], logits)
            code = torch.multinomial(logits.softmax(-1), 1).item()
            if code == tts.config.num_audio_tokens - 1:
                return
            history[0, i] = code
            yield code
            x = tts.emb_code[0](history[:, i:i + 1].to(x.device))
        raise RuntimeError(f'Talker reached {limit} codes without EOS; shorten speech input')

    @torch.inference_mode()
    def synthesize(self, token_ids, hidden_states, voice='en', response_format='wav') -> bytes:
        """Whole utterance via the original HiFT vocoder; mono WAV or raw signed LE PCM16."""
        if response_format not in ('wav', 'pcm', 'pcm16'):
            raise ValueError('Expected wav, pcm or pcm16')
        ref = voice_path(self.checkpoint.root, voice)
        with self._lock:
            codes = list(self._codes(token_ids, hidden_states))
            if not codes:
                raise RuntimeError('Talker produced no speech codes')
            data = self.vocoder(codes, str(ref))
        with wave.open(io.BytesIO(data), 'rb') as wav:
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 24000, 2) or not wav.getnframes():
                raise RuntimeError('Expected nonempty mono PCM16 at 24 kHz from Token2wav')
            return data if response_format == 'wav' else wav.readframes(wav.getnframes())

    @torch.inference_mode()
    def stream(self, token_ids, hidden_states, voice='en') -> Iterator[bytes]:
        """Incremental raw PCM16 at 24 kHz via causal HiFT, with a new cache per utterance."""
        ref = voice_path(self.checkpoint.root, voice)
        with self._lock:
            yield from _stream_pcm(self.vocoder, self._codes(token_ids, hidden_states), ref)
