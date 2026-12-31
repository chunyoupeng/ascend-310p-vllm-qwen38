"""Real-weight diagnostic only. No vLLM/MoE is constructed or simulated."""
import argparse
import itertools
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model_dir', type=Path)
    ap.add_argument('--device', default='cpu', help='cpu, or npu:0 only with exclusive access')
    ap.add_argument('--weights-dir', type=Path, help='optional FP16 ancillary export')
    ap.add_argument('--fp32', action='store_true', help='CPU debugging only')
    ap.add_argument('--tts', action='store_true', help='exercise Talker + both HiFT vocoders')
    ap.add_argument('--hidden', type=Path, help='safetensors containing hidden for the exact prefill range')
    args = ap.parse_args()
    if args.device == 'cpu':
        # Image has torch_npu installed even in a CPU-only test container with no driver.
        os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
        sys.modules['torch_npu'] = None
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from .media_frontend import MediaFrontend, read_audio
    from .tts_engine import TTSEngine, _stream_pcm

    root = args.model_dir
    opts = dict(device=args.device, weights_dir=args.weights_dir, dtype=torch.float32 if args.fp32 else torch.float16)
    f = MediaFrontend(root, **opts)
    for kind, media in [('audio', read_audio(root / 'assets/user_audio.wav')[:16000]),
                        ('image', Image.open(root / 'assets/example1.jpg').resize((224, 224)))]:
        p = f.prepare([{'role': 'user', 'content': [media, 'What is this?']}], max_slice_nums=1)
        assert p.embeddings.shape == (len(p.token_ids), 2048) and p.embeddings.isfinite().all()
        assert p.position_ids.shape == (3, len(p.token_ids))
        assert int(p.position_ids.max()) + 1 == len(p.token_ids) + p.rope_delta
        assert (p.rope_delta < 0) == (kind == 'image')
        print(kind, p.embeddings.shape, 'delta', p.rope_delta, flush=True)
    text = '你好世界。'
    p, start, end = f.prepare_speech(text, voice='zh')
    ids = p.token_ids[start:end]
    assert f.tokenizer.decode(ids) == text
    print('speech prefill', p.embeddings.shape, 'speaker=zh', start, end, flush=True)
    if not args.tts:
        return
    engine = TTSEngine(root, **opts)
    if args.hidden:
        hidden = load_file(args.hidden)['hidden']
        print('wav bytes', len(engine.synthesize(ids, hidden, voice='zh')))
        print('stream PCM bytes', [len(chunk) for chunk in engine.stream(ids, hidden, voice='zh')])
    else:
        # Never serve this path: random vectors only exercise the decoder plumbing,
        # not speech quality. End-to-end tests must use real rank-0 hidden states.
        torch.manual_seed(3)
        dummy = torch.randn(len(ids), 2048) * .03
        codes = list(itertools.islice(engine._codes(ids, dummy), 29))
        ref = root / 'assets/ref_audio_zh.wav'
        wav = engine.vocoder(codes, str(ref))
        chunks = list(_stream_pcm(engine.vocoder, codes, ref))
        assert wav.startswith(b'RIFF') and len(wav) > 44 and sum(map(len, chunks)) > 0
        print('synthetic conditioning only:', len(codes), 'codes, WAV bytes', len(wav),
              'PCM chunks', list(map(len, chunks)))


if __name__ == '__main__':
    main()
