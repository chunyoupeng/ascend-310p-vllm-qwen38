"""Offline check of the independent DMA probe's offsets and thread protocol."""
import ctypes as ct
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .bench_v8_dma import group, jobs
else:
    from bench_v8_dma import group, jobs


class TestDMA(unittest.TestCase):
    def setUp(self):
        self.transfers = []
        self.barriers = []

    def aclrtMemcpy(self, dst, cap, src, count, kind):
        self.assertEqual(cap, count)
        self.transfers.append((kind, threading.get_ident()))
        ct.memmove(dst, src, count)
        return 0

    def shm_barrier(self, comm):
        self.barriers.append(comm)

    def test_duplex(self):
        src = ct.create_string_buffer(bytes(range(128)))
        host = ct.create_string_buffer(bytes(reversed(range(128))))
        pin, out = ct.create_string_buffer(129), ct.create_string_buffer(129)
        pin[128] = out[128] = b'!'
        d2h = jobs(ct.addressof(pin), ct.addressof(src), 128, 16, 2)
        h2d = jobs(ct.addressof(out), ct.addressof(host), 128, 16, 1)
        with ThreadPoolExecutor(2) as pool:
            group(self, 17, pool, d2h, h2d, 2)
            self.assertEqual(len(self.transfers), 64)
            self.assertEqual(len(set(self.transfers)), 2)
            self.assertEqual(len({tid for _, tid in self.transfers}), 2)
            group(self, 17, pool, [], h2d, 1)
        self.assertEqual(self.barriers, [17] * 4)
        self.assertEqual(len(self.transfers), 80)
        self.assertEqual(pin.raw, src.raw[:128] + b'!')
        self.assertEqual(out.raw, host.raw[:128] + b'!')

    def test_bad_tile(self):
        with self.assertRaises(ValueError):
            jobs(1, 2, 127, 16, 1)
