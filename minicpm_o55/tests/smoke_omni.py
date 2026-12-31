#!/usr/bin/env python3
"""End-to-end OpenAI probes. Only the standard library is needed on the client."""
import argparse
import base64
import io
import json
import struct
import time
import urllib.error
import urllib.request
import wave
import zlib
from pathlib import Path


def red_png():
    def chunk(key, data):
        return struct.pack('>I', len(data)) + key + data + struct.pack('>I', zlib.crc32(key + data))
    size = 384
    data = (b'\0' + b'\xff\0\0' * size) * size
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(data)) + chunk(b'IEND', b''))


def check(ok, detail):
    if not ok:
        raise RuntimeError(str(detail)[:800])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--url', default='http://127.0.0.1:18004')
    ap.add_argument('--model', default='openbmb/MiniCPM-o-5_5')
    ap.add_argument('--cases', default='text,tool,image,speech,audio')
    ap.add_argument('--audio', type=Path, help='WAV input; defaults to freshly generated TTS')
    ap.add_argument('--expect-audio', default='blue')
    ap.add_argument('--save-wav', type=Path)
    ap.add_argument('--temperature', type=float, default=.6)
    args = ap.parse_args()
    cases = set(args.cases.split(','))
    check(cases <= {'text', 'tool', 'image', 'audio', 'speech'}, cases)

    def fetch(path, payload=None):
        start = time.monotonic()
        data = json.dumps({'model': args.model, **payload}).encode() if payload is not None else None
        request = urllib.request.Request(args.url + path, data=data, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=1800) as res:
                result = res.read()
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read()[:2000]) from error
        print(f'{path}: {time.monotonic()-start:.2f}s', flush=True)
        return result

    def ask(content, **kwargs):
        response = json.loads(fetch('/v1/chat/completions', dict(messages=[{'role': 'user', 'content': content}],
                                                               temperature=args.temperature, top_p=.95, top_k=20,
                                                               max_tokens=96, seed=42, **kwargs)))
        msg = response['choices'][0]['message']
        print(str(msg)[:500], flush=True)
        check('\ufffd' not in str(msg), 'Invalid Unicode')
        return msg if 'tools' in kwargs else msg['content'].lower()

    fetch('/health')
    check(args.model in [x['id'] for x in json.loads(fetch('/v1/models'))['data']], 'Missing model')
    if 'text' in cases:
        check('巴黎' in ask('法国的首都是哪里？请仅输出城市中文名。'), 'Chinese QA failed')
        check('56' in ask('What is 7 times 8? Answer using only digits.'), 'English QA failed')
    if 'tool' in cases:
        tool = {'type': 'function', 'function': {'name': 'lookup_weather', 'description': 'Look up live weather',
                'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
        msg = ask('Call lookup_weather for Paris now. Do not guess.', tools=[tool], tool_choice='auto')
        fn = msg['tool_calls'][0]['function']
        check(fn['name'] == 'lookup_weather' and 'paris' in json.loads(fn['arguments'])['city'].lower(), fn)
    if 'image' in cases:
        uri = 'data:image/png;base64,' + base64.b64encode(red_png()).decode()
        answer = ask([{'type': 'image_url', 'image_url': {'url': uri}},
                      {'type': 'text', 'text': 'Which single color fills the image? Reply in English.'}])
        check('red' in answer, 'Red image not recognized')
    wav = None
    if 'speech' in cases:
        wav = fetch('/v1/audio/speech', {'input': 'The sky is blue.', 'voice': 'en', 'response_format': 'wav'})
        with wave.open(io.BytesIO(wav), 'rb') as f:
            check(f.getnframes() > f.getframerate() // 4 and f.getsampwidth() == 2, f.getparams())
            pcm = f.readframes(f.getnframes())
            check(max(abs(x[0]) for x in struct.iter_unpack('<h', pcm)) > 64, 'Silent speech')
            print(f'WAV {f.getparams()}')
        if args.save_wav:
            args.save_wav.write_bytes(wav)
    if 'audio' in cases:
        wav = args.audio.read_bytes() if args.audio else wav
        check(wav, 'Pass --audio FILE or also run speech')
        answer = ask([{'type': 'input_audio', 'input_audio': {'format': 'wav', 'data': base64.b64encode(wav).decode()}},
                      {'type': 'text', 'text': 'Transcribe this recording exactly, in its original language.'}])
        check(args.expect_audio.lower() in answer, 'Transcript mismatch')
    print('PASS', ','.join(sorted(cases)))


if __name__ == '__main__':
    main()
