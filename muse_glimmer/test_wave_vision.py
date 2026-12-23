import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from muse_glimmer.bench_vision import Image
from muse_glimmer.bench_wave_vision import verify_vision
from muse_glimmer.s6 import wave_vision as vv


@dataclass(frozen=True)
class Position:
    offset: int
    length: int
    is_embed: NS


class VisionWaveTest(unittest.TestCase):
    def setUp(self):
        png = Path(__file__).with_name('fixtures') / 'screen.png'
        self.part = Image(png.read_bytes(), '735842').part()
        self.rows = (6656, 6656, 6688)
        self.limits = (6912,) * 3
        self.content = [dict(type='text', text='read'), self.part]
        self.body = dict(messages=[dict(role='user', content=self.content)])
        self.slot = [87] + [vv.IMAGE] * 640 + [89]
        self.ids = [1] * 20000
        self.ids[9713:10355] = self.slot
        self.prefix = self.ids[:13312]
        self.encoded = json.dumps(self.prefix, separators=(',', ':'))
        self.opts = dict(muse_wave='a' * 32, wave_total=20000, wave_tail=6688,
                         wave_ab=hashlib.sha256(self.encoded.encode()).hexdigest())
        self.assertTrue(vv.bind_image(self.part, self.ids, self.rows, self.opts))

    def req(self):
        mask = NS(tolist=lambda: [False] + [True] * 640 + [False])
        feature = NS(modality='image', identifier=self.part['uuid'], mm_position=Position(3, 642, mask))
        return NS(mm_features=[feature], prompt_token_ids=[7, 6, 5] + self.slot + [4, 3, 2, 1],
                  prompt_embeds=None, prompt_is_token_ids=None,
                  sampling_params=NS(extra_args=dict(self.opts, wave_prefix_ids=self.encoded)))

    def test_image_prefix_discards_transport_template_and_keeps_absolute_mask(self):
        req = self.req()
        vv.apply_prefix(req, self.rows)
        self.assertEqual(req.prompt_token_ids, self.prefix)
        self.assertEqual(req.mm_features[0].mm_position.offset, 9713)
        self.assertTrue(vv.admit(req, 'B', self.limits))
        self.assertFalse(vv.admit(req, 'A', self.limits))
        self.assertFalse(vv.admit(req, 'C', self.limits))
        req.mm_features = []
        with self.assertRaises(ValueError):
            vv.admit(req, 'B', self.limits)

    def test_shifted_prefix_preserves_the_same_absolute_image(self):
        from muse_glimmer.s6.layout import split
        shifted = split(20000, self.limits, '2,2')
        self.assertEqual(shifted, (6912, 6912, 6176))
        ids = self.ids[:sum(shifted[:2])]
        encoded = json.dumps(ids, separators=(',', ':'))
        req = self.req()
        req.sampling_params.extra_args.update(wave_shift='2,2', wave_prefix_ids=encoded,
                                               wave_ab=hashlib.sha256(encoded.encode()).hexdigest(),
                                               wave_tail=shifted[-1])
        vv.apply_prefix(req, shifted)
        self.assertTrue(vv.admit(req, 'B', self.limits))
        self.assertEqual(req.mm_features[0].mm_position.offset, 9713)
        self.assertEqual(req.prompt_token_ids, ids)

    def test_bad_prefix_and_image_identity_rejected(self):
        for field in ('token', 'image', 'delimiter', 'mask'):
            req = self.req()
            if field == 'token':
                req.sampling_params.extra_args['wave_prefix_ids'] = json.dumps([0] + self.prefix[1:])
            elif field == 'image':
                req.mm_features[0].identifier = 'different'
            elif field == 'mask':
                req.mm_features[0].mm_position.is_embed.tolist = lambda: [True] * 642
            else:
                req.prompt_token_ids[3] = 88
            with self.subTest(field=field), self.assertRaises(ValueError):
                vv.apply_prefix(req, self.rows)

    def test_full_delimiters_must_be_owned_by_b(self):
        for start, accepted in [(6655, False), (6656, True), (13312 - 642, True), (13312 - 641, False)]:
            ids = [1] * 20000
            ids[start:start + 642] = self.slot
            self.assertEqual(vv.bind_image(self.part, ids, self.rows, self.opts), accepted)
        self.ids[9800] = 42
        self.assertFalse(vv.bind_image(self.part, self.ids, self.rows, self.opts))

    def test_accept_only_one_b_encoder_and_matching_b_c_pixels(self):
        session = self.opts['muse_wave']
        slot = dict(start=9714, end=10354, image_sha256=self.opts['wave_image'].split(':')[0])
        features = dict(pixel_values={'sha256': 'a'}, image_grid_thw={'sha256': 'b'})
        records = ['[Muse vision] ' + json.dumps(dict(session=session, image=self.opts['wave_image'],
                   role=r, features=features)) for r in 'BC']
        obs = '[Muse ViT timing] ' + json.dumps(dict(rank=0, role='B', shapes=[[640, 6656]],
                                                       elapsed_s=0.58, video=False))
        self.assertEqual(verify_vision(records + [obs], session, slot)['vit_s'], 0.58)
        for lines in (records, records + [obs, obs], records + [obs.replace('"B"', '"C"')],
                      [records[0], records[1].replace('"a"', '"c"'), obs]):
            with self.assertRaises(ValueError):
                verify_vision(lines, session, slot)

    def test_no_general_image_relay(self):
        self.assertIs(vv.single_image(self.body), self.part)
        self.assertIsNone(vv.single_image(dict(self.body, tools=[])))
        self.content.append(self.part)
        self.assertIsNone(vv.single_image(self.body))
        for url in ('https://example.org/a.png', vv.PNG + '?', vv.PNG + 'X' * 120000):
            with self.assertRaises(ValueError):
                vv.png_digest(url)
        with self.assertRaisesRegex(ValueError, 'bytes'):
            vv.image_prefix(18004, 'muse', self.prefix, dict(self.opts, wave_image='b' * 64), self.part['image_url'])


if __name__ == '__main__':
    unittest.main()
