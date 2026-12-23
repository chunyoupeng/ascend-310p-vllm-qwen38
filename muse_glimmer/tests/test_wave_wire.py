"""CPU loopback only: python -B -m unittest muse_glimmer.tests.test_wave_wire"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
import secrets
import socket
import threading
import time
import unittest
from unittest.mock import patch

from muse_glimmer.csrc import wave_wire as wire


_HOSTS = ('127.0.0.1',) * 3
_ROWS = (2176, 2304, 2048)


def _port():
    for _ in range(100):
        base = 20000 + secrets.randbelow(10000)
        try:
            with ExitStack() as stack:
                for p in range(base, base + 8):
                    stack.enter_context(socket.socket()).bind((_HOSTS[0], p))
                return base
        except OSError:
            continue
    raise RuntimeError('no free test ports')


def _length(source, layer):
    return 512 * (_ROWS['ABC'.index(source)] if layer % 4 == 3 else 2048)


def _byte(source, head, layer):
    return 1 + layer + 52 * (head + (2 if source == 'B' else 0))


class TestWaveWire(unittest.TestCase):
    def setUp(self):
        self.args = dict(hosts=_HOSTS, port=_port(), session=secrets.token_hex(16),
                         key=os.urandom(32), rows=_ROWS, timeout=5)

    def tearDown(self):
        self.assertFalse([t.name for t in threading.enumerate() if t.name.startswith('wave-')])

    def test_wave(self):
        # A cannot start until B's local KV has actually arrived on C's followers.
        # A receive-first implementation of B deadlocks here.
        arrived = [threading.Event(), threading.Event()]

        def worker(role, rank):
            head = rank // 2
            channel = wire.WaveWire(role, rank, **self.args)
            self.assertEqual(channel.sender, role in 'AB' and rank % 2 == 0)
            if role == 'A' and channel.sender:
                self.assertTrue(arrived[head].wait(4))
            for layer in range(52):
                sources = '' if role == 'A' else 'A' if role == 'B' else 'AB' if layer % 4 == 3 else 'B'
                payload = None
                if channel.sender:
                    # Read-only multidimensional half-word view, as from a torch buffer.
                    n = _length(role, layer)
                    payload = memoryview(bytes([_byte(role, head, layer)]) * n).cast('H', (2, n // 4))
                buf = {s: bytearray(_length(s, layer) + 2) for s in sources}
                incoming = {s: memoryview(b)[1:-1].cast('H') for s, b in buf.items()}
                channel.exchange(layer, payload, incoming)
                for s, b in buf.items():
                    self.assertEqual(b.count(_byte(s, head, layer)), len(b) - 2)
                    self.assertEqual((b[0], b[-1]), (0, 0))
                if layer == 0 and role == 'C' and rank % 2:
                    arrived[head].set()
            channel.close()
            channel.close()

        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(worker, role, rank) for role in 'CBA' for rank in range(4)]
            for task in futures:
                task.result(timeout=12)

    def test_reject_mismatched_peer(self):
        for change in (dict(key=os.urandom(32)), dict(session='wrong'), dict(rows=_ROWS[::-1])):
            with self.subTest(field=next(iter(change))), ThreadPoolExecutor(2) as pool:
                a = pool.submit(wire.WaveWire, 'A', 0, **self.args)
                b = pool.submit(wire.WaveWire, 'B', 0, **(self.args | change))
                for future in (a, b):
                    with self.assertRaises((OSError, EOFError)):
                        future.result(timeout=6)

    def test_bad_arguments(self):
        for change in (dict(key=b''), dict(hosts=('0.0.0.0',) * 3), dict(session=''),
                       dict(hosts=('10.0.0.1', '10.0.0.2', '8.8.8.8')), dict(rows=(1, 2, 3)),
                       dict(hosts=('10.0.0.1',) * 3), dict(timeout=-1), dict(port=65535)):
            with self.assertRaises(ValueError):
                wire.WaveWire('A', 1, **(self.args | change))
        for args in [(1, None, {}), (0, None, {'A': memoryview(b'')}), (0, memoryview(b''), {})]:
            channel = wire.WaveWire('A', 1, **self.args)
            with self.assertRaises(ValueError):
                channel.exchange(*args)
            with self.assertRaises(ConnectionError):
                channel.close()
        with self.assertRaises(ValueError):
            wire.WaveWire('A', 1, **self.args).close()

    def test_bad_frame_or_buffer(self):
        # Inject malformed frames on a local socketpair to exercise fail-closed
        # parsing independently of SSL, without needing a 12-rank abort race.
        good = wire._FRAME.pack(0, b'A', 2048 * 512)
        for frame in [wire._FRAME.pack(1, b'A', 2048 * 512), wire._FRAME.pack(0, b'B', 2048 * 512),
                      wire._FRAME.pack(0, b'A', 2048), good[:-1], good + b'partial']:
            left, right = socket.socketpair()
            with left, right, patch.object(wire, '_link', return_value=left):
                channel = wire.WaveWire('B', 1, **self.args)
                right.sendall(frame)
                right.shutdown(socket.SHUT_WR)
                with self.assertRaises((ValueError, EOFError)):
                    channel.exchange(0, None, {'A': memoryview(bytearray(2048 * 512))})
                self.assertEqual(left.fileno(), -1)
        for buf in (memoryview(b'0' * 2048 * 512), memoryview(bytearray(8)),
                    memoryview(bytearray(2048 * 1024))[::2]):
            with self.assertRaises(ValueError):
                wire._view(buf, 2048 * 512, True)

    def test_global_order_and_duplicate(self):
        def send(sock, order):
            for s in order:
                length = _length(s, 3)
                sock.sendall(wire._FRAME.pack(3, s.encode('ascii'), length))
                sock.sendall(s.encode('ascii') * length)

        for order in ('AB', 'BA', 'AA'):
            left, right = socket.socketpair()
            with left, right, patch.object(wire, '_link', return_value=left), ThreadPoolExecutor(1) as pool:
                channel = wire.WaveWire('C', 1, **self.args)
                channel._next = 3
                data = {s: memoryview(bytearray(_length(s, 3))) for s in 'AB'}
                task = pool.submit(send, right, order)
                if order == 'AA':
                    with self.assertRaises(ValueError):
                        channel.exchange(3, None, data)
                else:
                    channel.exchange(3, None, data)
                    task.result()
                    for s, buf in data.items():
                        self.assertEqual(bytes(buf), s.encode('ascii') * len(buf))
                    with self.assertRaises(ValueError):
                        channel.close()  # incomplete sequence

    def test_missing_ack(self):
        left, right = socket.socketpair()
        with left, right, patch.object(wire, '_link', return_value=left):
            channel = wire.WaveWire('A', 0, **self.args)
            channel._next = 52
            right.sendall(b'FAIL')
            with self.assertRaises(ConnectionError):
                channel.close()

    def test_timeouts_and_failed_sender(self):
        start = time.monotonic()
        args = self.args | dict(timeout=.12)
        with self.assertRaises(TimeoutError):
            wire.WaveWire('C', 0, **args)
        with self.assertRaises(TimeoutError):
            wire.WaveWire('A', 0, **args)
        left, right = socket.socketpair()
        with left, right, patch.object(wire, '_link', return_value=left):
            channel = wire.WaveWire('A', 0, **args)
            # No reader: the background writer must time out and invalidate close.
            left.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            channel.exchange(0, memoryview(bytes(2048 * 512)), {})
            self.assertTrue(channel._failed.wait(1))
            with self.assertRaises(ConnectionError):
                channel.close()
        self.assertLess(time.monotonic() - start, 2)
