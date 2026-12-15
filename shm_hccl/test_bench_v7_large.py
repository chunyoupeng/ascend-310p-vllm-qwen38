"""Offline dispatch checks: python3 -m unittest discover -s shm_hccl -p test_bench_v7_large.py"""
import os
import struct
import tempfile
import unittest

if __package__:
    from . import bench_v7_large as bench
else:
    import bench_v7_large as bench


class TestLarge(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryFile()
        self.addCleanup(f.close)
        self.fd = f.fileno()
        self.rank = 3
        self.calls = []
        self.seq = 13
        self.publish()

    def publish(self):
        os.pwrite(self.fd, struct.pack('=Q', self.seq), self.rank * 128 + 8)

    def shm_all_reduce(self, comm, out, src, n, dtype, op, stream, capture):
        self.assertEqual((dtype, op, stream, capture), (0, 0, None, 0))
        self.calls.append((out, src, n))
        self.seq += 2 if comm == 'overlap' and 4 << 20 <= n * 2 <= 40 << 20 else 1
        self.publish()
        return 0

    def test_probe(self):
        bench.check_path(self, 'overlap', 'probe', 128, 256, self.fd, self.rank)
        self.assertEqual(self.calls, [(256, 128, 2 << 20)])
        with self.assertRaisesRegex(RuntimeError, 'steps=1'):
            bench.check_path(self, 'no-worker', 'probe', 128, 256, self.fd, self.rank)
        self.assertEqual(self.calls[-1][2], 2 << 20)

    def test_equal_volume(self):
        half = 4096 * 5120
        pair = [(256, 128, half), (256 + half * 2, 128 + half * 2, half)]
        for mode in 'ABC':
            self.calls.clear()
            comm = 'fallback' if mode == 'C' else 'overlap'
            bench.check_path(self, comm, mode, 128, 256, self.fd, self.rank)
            bench.run(self, comm, mode, 128, 256, iters=2)
            self.assertEqual(self.calls, ([(256, 128, half * 2)] if mode == 'B' else pair) * 3)

    def test_wrong_path(self):
        with self.assertRaisesRegex(RuntimeError, 'expected 4'):
            bench.check_path(self, 'fallback', 'A', 128, 256, self.fd, self.rank)
        with self.assertRaisesRegex(RuntimeError, 'expected 2'):
            bench.check_path(self, 'overlap', 'C', 128, 256, self.fd, self.rank)
