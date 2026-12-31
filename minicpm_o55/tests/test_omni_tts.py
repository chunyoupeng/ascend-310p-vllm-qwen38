import io
import threading
import unittest
import wave
from types import SimpleNamespace

import torch
from torch import nn

from minicpm_o55.omni.tts_engine import TTSEngine, _condition, _stream_pcm


class TalkerTests(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(condition_type='tokens_and_hidden_merge', disable_spk_emb=True,
                                 num_text_tokens=8, llm_dim=2, normalize_projected_hidden=True,
                                 text_eos_token_id=6, audio_bos_token_id=7,
                                 max_position_embeddings=30, num_audio_tokens=4)
        table = nn.Embedding.from_pretrained(torch.arange(16).float().reshape(8, 2))
        self.tts = SimpleNamespace(config=config, projector_semantic=nn.Identity(),
                                   projector_semantic_norm=None, emb_text=table)
        self.engine = TTSEngine.__new__(TTSEngine)
        self.engine.model = SimpleNamespace(tts=self.tts, _normalize_projected=lambda x, _: nn.functional.normalize(x))
        self.engine.checkpoint = SimpleNamespace(root='/model')
        self.engine._lock = threading.Lock()

    def test_native_condition_order(self):
        merged = _condition(self.engine.model, [0, 1], torch.tensor([[3., 4.], [1., 0.]]))
        torch.testing.assert_close(merged, torch.tensor([[[.6, 1.8], [3., 3.], [12., 13.], [14., 15.]]]))

    def test_no_semantic_fallback(self):
        for bad in (None, torch.ones(1, 2), torch.full((2, 2), float('nan'))):
            with self.assertRaises(ValueError):
                _condition(self.engine.model, [0, 1], bad)
        with self.assertRaises(ValueError):
            self.engine.synthesize([], None, voice='../../some/path')

    def test_streaming_overlap_and_flush(self):
        seen = []
        class Vocoder:
            def set_stream_cache(self, ref):
                seen.append(ref)

            def stream(self, codes, last_chunk):
                seen.append((codes, last_chunk))
                return bytes(codes if last_chunk else codes[:-3])

        for count in (1, 27, 28, 29, 53, 79):
            seen.clear()
            chunks = list(_stream_pcm(Vocoder(), range(count), 'zh.wav'))
            self.assertEqual(b''.join(chunks), bytes(range(count)))
            self.assertEqual(seen[0], 'zh.wav')
            self.assertTrue(seen[-1][1])
            for i in range(1, len(seen) - 1):
                self.assertFalse(seen[i][1])
                self.assertEqual(seen[i][0][-3:], seen[i + 1][0][:3])

    def test_wav_and_pcm(self):
        data = io.BytesIO()
        with wave.open(data, 'wb') as out:
            out.setparams((1, 2, 24000, 0, 'NONE', ''))
            out.writeframes(b'\x08\x00\x11\x00')
        self.engine._codes = lambda *_: iter([7, 8])
        def vocoder(codes, ref):
            self.assertTrue(ref.endswith('/assets/ref_audio_en.wav'))
            self.assertEqual(codes, [7, 8])
            return data.getvalue()
        self.engine.vocoder = vocoder
        self.assertEqual(self.engine.synthesize(None, None), data.getvalue())
        self.assertEqual(self.engine.synthesize(None, None, response_format='pcm'), b'\x08\x00\x11\x00')

    def test_decoder_prefill_cache_and_eos(self):
        calls = []
        def decoder(inputs_embeds, cache, **_):
            calls.append((inputs_embeds.size(1), cache))
            return SimpleNamespace(cache=len(calls), last_hidden_state=inputs_embeds)
        def head(_):
            logits = torch.full((1, 4), -torch.inf)
            logits[0, len(calls)] = 1.
            return logits
        self.tts.model = decoder
        self.tts.head_code = [head]
        self.tts.emb_code = [nn.Embedding(4, 2)]
        self.engine.max_codes = 4
        self.engine.sampling = SimpleNamespace(temperature=.8, top_p=.85, top_k=25, repetition_penalty=1.05)
        self.engine.checkpoint.code = SimpleNamespace(gen_logits=lambda **_: ([], []))
        codes = list(self.engine._codes([1, 2], torch.ones(2, 2)))
        self.assertEqual(codes, [1, 2])
        self.assertEqual(calls, [(4, None), (1, 1), (1, 2)])
