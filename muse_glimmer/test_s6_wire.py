"""Apply s6/wire.patch to a private copy of $MUSE_S6_ROOT and test real TLS on localhost."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import runpy
import secrets
import shutil
import socket
import subprocess
import tempfile
from time import perf_counter
import unittest


LOCAL = '127.0.0.1'


def free_port() -> int:
    # The ABC loopback topology uses eight consecutive ports.
    for _ in range(32):
        base = 20000 + secrets.randbelow(20000)
        try:
            with ExitStack() as stack:
                for offset in range(8):
                    stack.enter_context(socket.socket()).bind((LOCAL, base + offset))
                return base
        except OSError:
            continue
    raise RuntimeError('no free loopback port range')


class WireTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ.get('MUSE_S6_ROOT')
        if not root:
            raise unittest.SkipTest('set MUSE_S6_ROOT to the unpatched s6 prototype root')
        path = Path('muse_glimmer/csrc/wave_wire.py')
        patch = Path(__file__).resolve().parent / 's6/wire.patch'
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / path
            target.parent.mkdir(parents=True)
            shutil.copyfile(Path(root) / path, target)
            subprocess.run(['patch', '-f', '-F', '0', '-p1', '-i', str(patch)], cwd=work,
                           check=True, timeout=5, stdout=subprocess.DEVNULL)
            cls.Wire = runpy.run_path(str(target))['WaveWire']

    def loopback(self, roles: str, rows: tuple[int, ...]) -> float:
        hosts = (LOCAL,) * len(roles)
        port, session, key = free_port(), secrets.token_hex(16), secrets.token_bytes(32)
        # Every layer, source and independent KV head has distinct bytes. Retain
        # all views until close: leaders forward received buffers asynchronously.
        payload = {}
        for index, source in enumerate(roles[:-1]):
            for layer in range(52):
                size = (rows[index] if layer % 4 == 3 else 2048) * 512
                for head in range(2):
                    marker = 1 + index * 104 + layer * 2 + head
                    payload[source, layer, head] = bytes([marker]) * size
        ranks = [(role, rank) for role in roles for rank in range(4)]
        received = {}
        for role, rank in ranks:
            for layer in range(52):
                sources = ()
                if role == 'B' or (role == 'C' and roles == 'AC'):
                    sources = ('A',)
                elif role == 'C':
                    sources = ('A', 'B') if layer % 4 == 3 else ('B',)
                received[role, rank, layer] = {
                    s: bytearray(len(payload[s, layer, rank // 2])) for s in sources}

        def transfer(role: str, rank: int):
            wire = self.Wire(role, rank, hosts, port, session, key, rows)
            try:
                self.assertEqual(wire.sender, role != 'C' and rank in (0, 2))
                for layer in range(52):
                    send = memoryview(payload[role, layer, rank // 2]) if wire.sender else None
                    buffers = received[role, rank, layer]
                    wire.exchange(layer, send, {s: memoryview(b) for s, b in buffers.items()})
            finally:
                wire.close()

        start = perf_counter()
        with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
            tasks = [pool.submit(transfer, role, rank) for role, rank in ranks]
            for task in tasks:
                task.result(timeout=30)
        elapsed = perf_counter() - start
        for (role, rank, layer), buffers in received.items():
            for source, data in buffers.items():
                self.assertTrue(data == payload[source, layer, rank // 2], (role, rank, layer, source))
        return elapsed

    def test_ac(self):
        self.loopback('AC', (3968, 4032))

    def test_abc(self):
        self.loopback('ABC', (4096, 3584, 3328))

    def test_invalid_partition(self):
        hosts = (LOCAL, LOCAL)
        rows = (3968, 4032)
        for role, ips, lengths in [('B', hosts, rows), ('A', hosts, (*rows, 4096)),
                                   ('A', hosts, (2047, 4032)), ('A', hosts, (3968, 0)),
                                   ('A', ('10.0.0.1',) * 2, rows), ('A', hosts * 2, rows * 2)]:
            with self.subTest(role=role, ips=ips, lengths=lengths), self.assertRaises(ValueError):
                self.Wire(role, 1, ips, 20000, 'test', secrets.token_bytes(32), lengths)

    def test_partition_bound_to_authentication(self):
        port, session, key = free_port(), secrets.token_hex(16), secrets.token_bytes(32)

        def connect(role: str, tail: int):
            wire = self.Wire(role, 0, (LOCAL, LOCAL), port, session, key, (3968, tail), timeout=3)
            wire.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            server = pool.submit(connect, 'C', 4032)
            client = pool.submit(connect, 'A', 4000)
            with self.assertRaisesRegex(PermissionError, 'authentication failed'):
                server.result(timeout=5)
            with self.assertRaises((EOFError, ConnectionError)):
                client.result(timeout=5)

    def test_missing_leader_times_out(self):
        with self.assertRaises(TimeoutError):
            self.Wire('C', 1, (LOCAL, LOCAL), free_port(), 'test', secrets.token_bytes(32),
                      (3968, 4032), timeout=0.1)


if __name__ == '__main__':
    unittest.main()
