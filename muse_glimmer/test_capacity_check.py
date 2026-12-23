import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from muse_glimmer import bench_vision
from muse_glimmer.s6.capacity_check import verify
from muse_glimmer.s6.capacity_probe import check_records


class CapacityCheckTest(unittest.TestCase):
    def test_unmarked_rejection_and_cancel(self):
        rejected = {'kind': 'step', 'status': 'missing-flag'}
        ready = {'kind': 'step', 'status': 'ready', 'total': 8192}
        block = {'kind': 'block', 'start': 0, 'end': 4096, 'total': 8192}
        check_records([rejected], False)
        check_records([ready, block], True)
        for records, cancel in (([rejected, block], False), ([ready, block, ready], True),
                                ([ready, block, block], True), ([ready, dict(block, end=4097)], True)):
            with self.assertRaises(ValueError):
                check_records(records, cancel)

    def test_real_block_boundaries_and_temperature_decisions(self):
        trial = dict(capacity_only=True, capacity_guard=True, total=8192, new=8192,
                     usage=dict(prompt_tokens=8192, completion_tokens=10,
                                prompt_tokens_details=dict(multimodal_tokens={'image': 642})),
                     finish_reason='stop', cached=0, image_slots=[dict(start=3840, end=4480)],
                     mm_cache_hits=0, mm_cache_queries=1, preemptions=0, guarded_wall_s=12)

        def step(done, peak=67, status='ready'):
            row = dict(status=status, done=done, phase='decode' if done == 8192 else 'prefill',
                       total=8192, waited_s=1,
                       temperatures_c=dict(enumerate([55, 56, 57, peak])))
            return '[Muse capacity step] ' + json.dumps(row)

        def block(start, end):
            return '[Muse capacity block] ' + json.dumps(dict(start=start, end=end, total=8192))

        with TemporaryDirectory() as d:
            p = Path(d)
            (p / 'capacity.jsonl').write_text(json.dumps(trial))
            (p / 'vision.log').write_text('[Muse ViT timing] ' + json.dumps(
                dict(rank=0, video=False, shapes=[[640, 6656]])))
            log = p / 'guard.log'
            prefix = [step(0), block(0, 4096)]
            tail = [step(4096), block(4096, 8192), step(8192)]
            log.write_text('\n'.join(prefix + [step(4096, 69, 'cooling')] + tail))
            self.assertEqual(verify(p)['image_blocks'], [[0, 4096], [4096, 8192]])
            for bad in ([block(4096, 8192)], [step(4096, 68), tail[1]],
                        [step(4096, 80, 'cooling'), *tail], [step(4096), block(4097, 8192)],
                        [step(4096), block(4096, 8189)], [step(0), block(0, 4096)]):
                log.write_text('\n'.join(prefix + bad))
                with self.assertRaises(ValueError):
                    verify(p)

    def test_refuse_unprotected_long_post_before_tokenization(self):
        argv = ['bench_vision', '--isolated-host', 'lab', '--port', '18004', '--model', 'muse',
                '--cases', 'single', '--efforts', 'low', '--screenshot', 'a', '--chart', 'b',
                '--ocr', '1', '--label', 'x', '--lengths', '150000', '--capacity-only']
        with patch.object(bench_vision.socket, 'gethostname', return_value='lab'), \
                patch('sys.argv', argv), patch('sys.stderr'), patch.object(bench_vision, 'request') as post, \
                self.assertRaises(SystemExit):
            bench_vision.main()
        post.assert_not_called()
