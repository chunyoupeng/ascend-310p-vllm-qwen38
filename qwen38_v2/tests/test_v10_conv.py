# SPDX-License-Identifier: Apache-2.0
"""Offline ABI/dispatch checks. Numerical gate: bench_v10_conv.py on 310P3."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import v10_conv as packed


class Buffer:
    """Track views of a single allocation, with offsets measured in halfs."""
    def __init__(self, offsets):
        self.offsets = offsets

    def __getitem__(self, span):
        return Buffer(self.offsets[span])

    def view(self, *shape):
        if shape == (-1,):
            return self
        return self.offsets, shape


def core():
    return NS(cv=NS(launch=Mock(return_value='old')), w='w', idx='slot', conv='state',
              fn='v8', layer=NS(rearrange_mixed_qkv=Mock(return_value=('q', 'k', 'v'))))


class TestPackedConv(unittest.TestCase):
    def test_no_dso_for_disabled_whole_or_non_target(self):
        for path, n in [('', 2048), ('', 1792), ('/v10.so', 4096), ('/v10.so', 3584),
                        ('/v10.so', 8), ('/v10.so', 32), ('/v10.so', 127), ('/v10.so', 2049)]:
            c, x = core(), NS(shape=(n, 2560))
            with patch.dict(os.environ, QWEN38_V10_CONV_LIB=path), patch.object(packed, '_load') as load:
                self.assertEqual(packed.qkv(c, x, False), ('q', 'k', 'v'))
                load.assert_not_called()
            c.cv.launch.assert_called_once_with('v8', x, 'w', 'state', 'slot', False)
            c.layer.rearrange_mixed_qkv.assert_called_once_with('old')

    @patch.dict(os.environ, QWEN38_V10_CONV_LIB='/v10.so')
    @patch.object(packed, '_load', return_value='v10')
    def test_views_and_single_state_update(self, load):
        for n in (2048, 1792):
            c, x = core(), NS(shape=(n, 2560), stride=lambda _: 4096)
            c.cv.launch.return_value = Buffer(range(n * 2560))
            with patch.object(packed, '_HITS', set()), self.assertLogs(packed.__name__, 'WARNING'):
                result = packed.qkv(c, x, True)
                self.assertEqual(packed._HITS, {n})
            expected = tuple((range(n * a, n * b), (1, n, h, 128))
                             for a, b, h in [(0, 512, 4), (512, 1024, 4), (1024, 2560, 12)])
            self.assertEqual(result, expected)
            load.assert_called_with('/v10.so')
            c.cv.launch.assert_called_once_with('v10', x, 'w', 'state', 'slot', True)
            c.layer.rearrange_mixed_qkv.assert_not_called()

    @patch.dict(os.environ, QWEN38_V10_CONV_LIB='/v10.so')
    @patch.object(packed, '_load', return_value='v10')
    def test_no_replay_after_launch_failure(self, _load):
        c = core()
        c.cv.launch.side_effect = RuntimeError('injected')
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            packed.qkv(c, NS(shape=(2048, 2560)), True)
        c.cv.launch.assert_called_once()
        c.layer.rearrange_mixed_qkv.assert_not_called()


if __name__ == '__main__':
    unittest.main()
