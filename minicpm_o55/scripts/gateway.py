"""Single-node OpenAI facade. Only the private backend runs vLLM and its patches."""
from __future__ import annotations

import asyncio
import base64
import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from minicpm_o55.patches.canvas_bridge import publish, read_result, request_id

MODEL = 'openbmb/MiniCPM-o-5_5'
SRC = os.getenv('O55_SOURCE', '/home/models/MiniCPM-o-5_5')
BACKEND = os.getenv('O55_BACKEND', 'http://127.0.0.1:18005')
WEIGHTS = os.getenv('O55_WEIGHTS')
DEVICE = os.getenv('O55_MEDIA_DEVICE', 'cpu')
TTS_DEVICE = os.getenv('O55_TTS_DEVICE', DEVICE)
LIMIT = int(os.getenv('O55_BODY_BYTES', 24 * 1024 * 1024))


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(base_url=BACKEND, timeout=1800, trust_env=False) as client:
        app.state.client = client
        app.state.lock = asyncio.Lock()
        yield


app = FastAPI(lifespan=lifespan)


async def body(req):
    buf = bytearray()
    async for chunk in req.stream():
        if len(buf) + len(chunk) > LIMIT:
            raise HTTPException(413, 'Request too large')
        buf.extend(chunk)
    import json
    try:
        data = json.loads(buf)
    except ValueError:
        raise HTTPException(400, 'Invalid JSON')
    if not isinstance(data, dict):
        raise HTTPException(400, 'Expected a JSON object')
    # Never allow a client to select the private tensor handle.
    data.pop('request_id', None)
    # 310P MRv2 prompt_logprobs/echo triggers unsupported Triton kernels in vLLM.
    if data.get('prompt_logprobs') is not None or data.get('echo'):
        raise HTTPException(400, 'prompt_logprobs and echo are unsupported on Ascend 310P')
    return data


async def proxy(path, data=None):
    client = app.state.client
    request = client.build_request('GET' if data is None else 'POST', path, json=data)
    try:
        upstream = await client.send(request, stream=True)
    except httpx.HTTPError:
        raise HTTPException(503, 'vLLM not ready')
    return StreamingResponse(upstream.aiter_bytes(), status_code=upstream.status_code,
                             media_type=upstream.headers.get('content-type'),
                             background=BackgroundTask(upstream.aclose))


@app.get('/health')
@app.get('/v1/models')
async def health(req: Request):
    return await proxy(req.url.path)


def frontend():
    if not hasattr(app.state, 'media'):
        from minicpm_o55.omni.media_frontend import MediaFrontend
        app.state.media = MediaFrontend(SRC, device=DEVICE, weights_dir=WEIGHTS)
    return app.state.media


def synthesize(ids, hidden, voice, fmt):
    if not hasattr(app.state, 'tts'):
        from minicpm_o55.omni.tts_engine import TTSEngine
        app.state.tts = TTSEngine(SRC, device=TTS_DEVICE, weights_dir=WEIGHTS)
    return app.state.tts.synthesize(ids, hidden, voice=voice, response_format=fmt)


async def infer(prompt, params, capture=None):
    with publish(prompt, capture) as path:
        payload = dict(params, request_id=request_id(path), prompt=prompt.token_ids,
                       add_special_tokens=False, stop_token_ids=[248044, 248046, 248101])
        response = await app.state.client.post('/v1/completions', json=payload)
        if response.status_code >= 400:
            raise HTTPException(response.status_code, response.text[:1000])
        hidden = read_result(path, capture)
        return response.json(), hidden


async def speech(text, voice, fmt):
    if not isinstance(text, str) or not text.strip() or len(text) > 3000:
        raise HTTPException(400, 'Expected 1-3000 characters of speech input')
    if fmt not in ('wav', 'pcm', 'pcm16'):
        raise HTTPException(400, 'Supported speech formats: wav and pcm')
    prompt, start, end = await asyncio.to_thread(lambda: frontend().prepare_speech(text, voice=voice))
    _, hidden = await infer(prompt, {'model': MODEL, 'max_tokens': 1}, (start, end))
    return await asyncio.to_thread(synthesize, prompt.token_ids[start:end], hidden, voice,
                                   'wav' if fmt == 'wav' else 'pcm')


@app.post('/v1/audio/speech')
async def audio_speech(req: Request):
    data = await body(req)
    if data.get('model', MODEL) not in (MODEL, MODEL.split('/')[1]):
        raise HTTPException(404, 'Unknown speech model')
    fmt = data.get('response_format', 'wav')
    async with app.state.lock:
        raw = await speech(data.get('input'), data.get('voice', 'en'), fmt)
    return Response(raw, media_type='audio/wav' if fmt == 'wav' else 'audio/pcm')


def media_request(data):
    for msg in data.get('messages', []):
        if not isinstance(msg, dict):
            raise HTTPException(400, 'Invalid message')
        parts = msg.get('content')
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, dict):
                    raise HTTPException(400, 'Invalid content part')
                if part.get('type') not in ('text', 'input_text'):
                    return True
    return False


@app.post('/v1/chat/completions')
async def chat(req: Request):
    data = await body(req)
    media = media_request(data)
    talk = 'audio' in (data.get('modalities') or [])
    if not media and not talk:
        return await proxy('/v1/chat/completions', data)
    if data.get('stream') or data.get('n', 1) != 1 or data.get('tools'):
        raise HTTPException(400, 'Media requires non-streaming n=1 without tools')
    async with app.state.lock:
        if media:
            thinking = (data.get('chat_template_kwargs') or {}).get('enable_thinking', False)
            prompt = await asyncio.to_thread(lambda: frontend().prepare(data['messages'],
                                                                       enable_thinking=thinking))
            params = {k: data[k] for k in ('model', 'temperature', 'top_p', 'top_k', 'stop', 'seed',
                                           'repetition_penalty', 'presence_penalty') if k in data}
            params['max_tokens'] = data.get('max_completion_tokens') or data.get('max_tokens') or 512
            result, _ = await infer(prompt, params)
            result['object'] = 'chat.completion'
            result['id'] = 'chatcmpl-' + uuid4().hex
            choice = result['choices'][0]
            choice['message'] = {'role': 'assistant', 'content': choice.pop('text')}
        else:
            payload = {k: v for k, v in data.items() if k not in ('audio', 'modalities')}
            response = await app.state.client.post('/v1/chat/completions', json=payload)
            if response.status_code >= 400:
                return Response(response.content, status_code=response.status_code, media_type='application/json')
            result = response.json()
        if talk:
            opts = data.get('audio') or {}
            msg = result['choices'][0]['message']
            raw = await speech(msg['content'], opts.get('voice', 'en'), opts.get('format', 'wav'))
            msg['audio'] = {'id': 'audio-' + uuid4().hex, 'transcript': msg['content'],
                            'data': base64.b64encode(raw).decode('ascii'), 'expires_at': int(time.time()) + 3600}
        return JSONResponse(result)


@app.exception_handler(ValueError)
async def bad_input(req, error):
    return JSONResponse({'error': {'message': str(error), 'type': 'invalid_request_error'}}, status_code=400)
