# SPDX-License-Identifier: Apache-2.0
"""Pure Python tests for the explicit 310P physical-to-planner budget hook."""

from types import SimpleNamespace as NS
import unittest

from muse_kv_310p import _patch

GiB = 1 << 30


class TestExplicitKV(unittest.TestCase):
    def setUp(self):
        class Worker:
            def __init__(self):
                self.profiled = self.scaled = 0
                self.cache_config = NS(kv_cache_memory_bytes=6 * GiB)
                self.model_config = NS(hf_config=NS(model_type="muse_glimmer"))

            def determine_available_memory(self):
                self.profiled += 1
                self.available_kv_cache_memory_bytes = GiB
                return GiB

            def _scale_kv_cache_memory_for_multi_group(self, value):
                self.scaled += 1
                return value // 4

        _patch(NS(NPUWorker310=Worker))
        self.worker = Worker()

    def test_explicit_replaces_halved_default_and_scales_once(self):
        w = self.worker
        self.assertEqual(w.determine_available_memory(), 3 * GiB // 2)
        self.assertEqual(w.available_kv_cache_memory_bytes, 3 * GiB // 2)
        self.assertEqual((w.profiled, w.scaled), (1, 1))

    def test_other_model_unmodified(self):
        w = self.worker
        w.model_config.hf_config.model_type = "other"
        self.assertEqual(w.determine_available_memory(), GiB)
        self.assertEqual((w.profiled, w.scaled), (1, 0))

    def test_default_keeps_profile(self):
        w = self.worker
        w.cache_config.kv_cache_memory_bytes = None
        self.assertEqual(w.determine_available_memory(), GiB)
        self.assertEqual((w.profiled, w.scaled), (1, 0))

    def test_reject_overcommit(self):
        w = self.worker
        w.cache_config.kv_cache_memory_bytes = 9 * GiB
        with self.assertRaisesRegex(ValueError, "outside the profiled budget"):
            w.determine_available_memory()
        self.assertEqual(w.available_kv_cache_memory_bytes, GiB)
