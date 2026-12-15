"""Check the TP4 SHM initializer without libascend or a live process affinity change."""
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qwen38_v2.patches import v8_first_touch as first_touch


class FirstTouch(unittest.TestCase):
    def setUp(self):
        self.original = set(range(64))
        self.mask = self.original.copy()
        self.calls = []

    def bind(self, pid, mask):
        self.assertEqual(pid, 0)
        self.calls.append(set(mask))
        self.mask = set(mask)

    def test_ranks_and_restore(self):
        with patch.object(first_touch.os, 'sched_getaffinity', create=True, side_effect=lambda _: self.mask), \
                patch.object(first_touch.os, 'sched_setaffinity', create=True, side_effect=self.bind):
            for rank in range(4):
                mask = set(range(rank * 16 + 2, rank * 16 + 14))
                check = first_touch._wrap_init(lambda *_: self.mask)
                self.assertEqual(check(b'test', 4, rank, 1), mask)
                self.assertEqual(self.mask, self.original)
                self.assertEqual(self.calls[-2:], [mask, self.original])

    def test_error_and_incompatible_cpuset(self):
        fn = Mock(side_effect=ValueError('init'))
        init = first_touch._wrap_init(fn)
        with patch.object(first_touch.os, 'sched_getaffinity', create=True, side_effect=lambda _: self.mask), \
                patch.object(first_touch.os, 'sched_setaffinity', create=True, side_effect=self.bind):
            with self.assertRaisesRegex(ValueError, 'init'):
                init(b'test', 4, 2, 1)
            self.assertEqual(self.mask, self.original)
            self.mask = {0, 1, 2}
            with self.assertRaisesRegex(RuntimeError, 'affinity'):
                init(b'test', 4, 3, 1)
            self.assertEqual(self.mask, {0, 1, 2})
            fn.assert_called_once_with(b'test', 4, 2, 1)

    def test_hook_uses_v5_registry_module_and_is_idempotent(self):
        lib = SimpleNamespace(shm_comm_init=Mock())
        runtime = SimpleNamespace(_SHM_LIB=lib, _load_shm_lib=lambda: lib)
        flat = Mock()
        with patch.dict(os.environ, QWEN38_V8_FIRST_TOUCH='1'), \
                patch.dict(sys.modules, {'runtime_27b_310p': flat,
                                         'qwen38_v2.patches.runtime_27b_310p': runtime}), \
                patch.object(Path, 'read_text', side_effect=['0-31', '32-63']):
            first_touch.install()
            hook = lib.shm_comm_init
            self.assertIs(runtime._load_shm_lib().shm_comm_init, hook)
            flat._load_shm_lib.assert_not_called()

    def test_loader_fails_closed(self):
        entry = Path(__file__).parents[1] / 'experiments/v8/usercustomize.py'
        modules = {name: Mock() for name in ('v8_first_touch', 'v8_pipeline_edges', 'v8_conv')}
        modules['v8_first_touch'].install.side_effect = RuntimeError('simulated mismatch')
        with patch.dict(os.environ, QWEN38_310P_PATCHES='1'), patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(SystemExit, 'simulated mismatch'):
                runpy.run_path(str(entry))
        modules['v8_pipeline_edges'].install.assert_not_called()

    def test_non_tp4_passthrough(self):
        fn = Mock(return_value=7)
        self.assertEqual(first_touch._wrap_init(fn)(b'other', 2, 1, 0), 7)
        fn.assert_called_once_with(b'other', 2, 1, 0)
