import base64
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from PIL import Image
from safetensors.torch import save_file

from minicpm_o55.omni._checkpoint import Checkpoint
from minicpm_o55.omni.media_frontend import _messages, canvas_positions, read_audio


class FrontendTests(unittest.TestCase):
    def test_resampling_and_mono(self):
        buf = io.BytesIO()
        sf.write(buf, np.tile([0.125, 0.375], (24000, 1)), 24000, format='WAV')
        buf.seek(0)
        samples = read_audio(buf)
        self.assertEqual(samples.shape, (16000,))
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(float(samples[800:-800].mean()), 0.25, places=4)

    def test_mixed_inline_media(self):
        pic, wav = io.BytesIO(), io.BytesIO()
        Image.new('L', (56, 112)).save(pic, 'PNG')
        sf.write(wav, np.zeros(8000), 16000, format='WAV')
        url = 'data:image/png;base64,' + base64.b64encode(pic.getvalue()).decode()
        blob = base64.b64encode(wav.getvalue()).decode()
        content = [{'type': 'text', 'text': '描述它'}, {'type': 'image_url', 'image_url': {'url': url}},
                   {'type': 'input_audio', 'input_audio': {'format': 'wav', 'data': blob}}]
        msgs, images, audio, turns = _messages([{'role': 'system', 'content': 'S'},
                                               {'role': 'user', 'content': content}])
        self.assertEqual(msgs[-1]['content'], '描述它\n(<image>./</image>)\n<audio>./</audio>')
        self.assertEqual(images[0].mode, 'RGB')
        self.assertEqual(images[0].size, (56, 112))
        self.assertEqual((len(audio[0]), turns), (8000, [1]))

    def test_reject_external_and_nonfinite(self):
        for bad in ({'type': 'image_url', 'image_url': 'http://localhost/'},
                    {'type': 'video_url', 'video_url': 'file:///tmp/private'},
                    np.full(16000, np.nan)):
            with self.assertRaises(ValueError):
                _messages([{'role': 'user', 'content': [bad]}])

    def test_strict_prefixed_load(self):
        with tempfile.TemporaryDirectory() as root:
            ck = Checkpoint.__new__(Checkpoint)
            ck.device, ck.dtype, ck.weights = 'cpu', torch.float16, Path(root)
            ck.index = {'vpm.weight': 'weights', 'llm.unused': 'intentionally_missing'}
            save_file({'vpm.weight': torch.eye(4, dtype=torch.bfloat16)}, Path(root) / 'weights')
            with torch.device('meta'):
                linear = torch.nn.Linear(4, 4, bias=False)
            result = ck.load('vpm', linear)
            torch.testing.assert_close(result.weight, torch.eye(4).half())
            with self.assertRaises(RuntimeError):
                ck.load('vpm', torch.nn.Linear(4, 4, bias=True))

    def test_canvas_bridge(self):
        axes = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 4], [0, 0, 1, 1, 2, 2, 3, 4],
                             [0, 0, 1, 2, 1, 2, 3, 4]])
        full = torch.cat([torch.arange(8).unsqueeze(0), axes]).unsqueeze(1)
        model = SimpleNamespace(_compute_canvas_position_ids=lambda *args: (full, torch.tensor([[-3]])))
        positions, delta = canvas_positions(model, {'input_ids': None, 'image_bound': [], 'tgt_sizes': []})
        torch.testing.assert_close(positions, axes)
        self.assertEqual(delta + positions.shape[1], int(positions.max()) + 1)

    @unittest.skipUnless(os.environ.get('O55_SRC'), 'Set O55_SRC to the trusted local HF model directory')
    def test_upstream_canvas_grid(self):
        path = Path(os.environ['O55_SRC']) / 'mrope_canvas.py'
        spec = importlib.util.spec_from_file_location('o55_canvas_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ids = torch.tensor([[9, 1, 5, 5, 5, 5, 2, 9]])
        tags = dict(im_start_id=1, im_end_id=2, slice_start_id=3, slice_end_id=4, newline_id=6)
        pos, delta = module.get_rope_index(ids, torch.ones_like(ids), [torch.tensor([[2, 6]])],
                                           [torch.tensor([[8, 8]])], tags, mrope_mode='canvas')
        self.assertEqual(pos[:, 0, 2:6].tolist(), [[1] * 4, [1, 1, 2, 2], [1, 2, 1, 2]])
        self.assertEqual(delta.item(), -3)
        self.assertEqual(pos[:, 0, -1].tolist(), [4, 4, 4])
