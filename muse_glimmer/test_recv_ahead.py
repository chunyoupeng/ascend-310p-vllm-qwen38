"""One real TLS head A→C→C twin, CPU sentinels in place of NPU cache writes."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import runpy
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

from muse_glimmer.test_s6_wire import LOCAL, free_port


@unittest.skipUnless(os.getenv('MUSE_S6_ROOT'), 'requires original S6 prototype')
class ReceiveAhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(os.environ['MUSE_S6_ROOT']) / 'muse_glimmer'
        patches = Path(__file__).resolve().parent / 's6'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'muse_glimmer'
            for rel in ('scripts/launch_prod_muse.sh', 'bench/wave_gateway.py', 'csrc/wave_wire.py',
                        'csrc/wave_schedule.py', 'csrc/wave_runtime.py', 'csrc/prefill_pipeline.py'):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / rel, root / rel)
            for name in ('dynamic', 'wire', 'stagger_tail', 'wave_profile', 'recv_ahead', 'stagger_ab'):
                subprocess.run(['git', 'apply', str(patches / (name + '.patch'))], cwd=tmp, check=True, timeout=5)
            cls.Wire = runpy.run_path(str(root / 'csrc/wave_wire.py'))['WaveWire']
            cls.Wave = runpy.run_path(str(root / 'csrc/wave_runtime.py'),
                                      run_name='muse_glimmer.csrc.wave_runtime')['Wave']

    def transfer(self, ahead, stall=False):
        port, session, key = free_port(), secrets.token_hex(16), secrets.token_bytes(32)
        rows = (2048, 3097)
        release = threading.Event()

        def connect(role, rank):
            return self.Wire(role, rank, (LOCAL, LOCAL), port, session, key, rows, timeout=2)

        def send():
            wire = connect('A', 0)
            buffers = []
            for i in range(1 if stall else 52):
                buffers.append(memoryview(bytes([i + 1]) * (2048 * 512)))
                wire.exchange(i, buffers[-1], {})
            if stall:
                self.assertTrue(release.wait(4))
                with self.assertRaises((ValueError, ConnectionError)):
                    wire.close()
            else:
                wire.close()

        class Host(bytearray):
            def numpy(self):
                return self

        def fill(cache, value, buf):
            self.assertIs(cache.owner, threading.current_thread())
            cache.calls += 1
            self.assertEqual(buf, bytes([cache.calls]) * (2048 * 512))

        def receive(rank):
            wire = connect('C', rank)
            opts = dict(wave_recv_ahead=int(ahead), wave_stagger_tail=int(not ahead))
            req = NS(sampling_params=NS(extra_args=opts), prompt_token_ids=range(sum(rows)), block_ids=[range(1, 42)])
            wave = self.Wave(wire, 'C', rows, req, False)
            self.assertEqual(wave.receiver is not None, ahead)
            self.assertEqual(wave.stagger_tail, not ahead)
            wave.buffer = lambda n: Host(n * 512)
            cache = NS(owner=threading.current_thread(), calls=0, device='cpu', shape=(64, 8, 128, 16))
            impl = NS(key_cache=cache, value_cache=None)
            md = NS(num_actual_tokens=rows[1], actual_seq_lengths_q=[rows[1]], seq_lens=[sum(rows)],
                    attn_state=NS(name='ChunkedPrefill'), block_tables=MagicMock())
            md.block_tables.__getitem__.return_value.cpu.return_value.tolist.return_value = list(range(1, 42))
            try:
                for layer in range(1 if stall else 52):
                    impl.sliding_window = None if layer % 4 == 3 else 2048
                    wave.process(impl, None, None, md)
                if stall:
                    with self.assertRaises((TimeoutError, ConnectionError, EOFError)):
                        wave.process(impl, None, None, md)
                    self.assertEqual(cache.calls, 1)
                else:
                    self.assertEqual((wave.layer, cache.calls, len(wave.phases)), (52, 52, 52))
                    self.assertIsNone(wave.pending)
            finally:
                if wave.receiver is not None:
                    wave.receiver.shutdown(wait=True, cancel_futures=True)
                if stall:
                    release.set()
                    with self.assertRaises(ConnectionError):
                        wire.close()
                else:
                    wire.close()

        tokens = NS(TokenPlan=lambda *a, **kw: NS(fill=fill), export_tokens=None)
        with patch.dict(sys.modules, {'muse_glimmer.csrc.wave_tokens': tokens}), ThreadPoolExecutor(3) as pool:
            tasks = [pool.submit(send), pool.submit(receive, 0), pool.submit(receive, 1)]
            for task in tasks:
                task.result(timeout=8)

    def test_same_bytes_and_order(self):
        for enabled in (False, True):
            self.transfer(enabled)

    def test_stalled_upstream_fails_without_second_fill(self):
        self.transfer(True, stall=True)
