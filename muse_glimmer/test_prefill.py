import unittest
from dataclasses import replace
from itertools import product

from muse_glimmer.prefill import (LayerSpan, Limits, Segment, Timing, Trial, candidates,
                                   choose, kv_slices, verify_execution)


def layouts(total, helpers=('A', 'B'), limits=Limits(128), **kw):
    return candidates(total, decoder='D', reserved='service', helpers=helpers, limits=limits, **kw)


def trace(layout):
    return [LayerSpan(s.host, rank, layer, s.start, s.end)
            for s, rank, layer in product(layout, range(4), range(52))]


class SplitTest(unittest.TestCase):
    def test_roadmap_lengths_and_boundaries(self):
        for length in (128, 3072, 4000, 6912, 8000, 10000, 13824, 13849, 14000,
                       16000, 16896, 20000, 20080, 20736, 30000):
            for total in range(length - 1, length + 2):
                plans = layouts(total)
                self.assertEqual(plans[0], (Segment('D', 0, total),))
                if total % 32 or total > 3 * 6912:
                    self.assertEqual(len(plans), 1)
                for layout in plans[1:]:
                    self.assertEqual(layout[-1].host, 'D')
                    self.assertEqual(layout[-1].end, total)
                    self.assertEqual(verify_execution(layout, trace(layout)), total)
                    self.assertTrue(all(s.start % 128 == 0 and s.end - s.start <= 6912 for s in layout))
                    self.assertGreaterEqual(layout[-1].end - layout[-1].start, 3072)
                    self.assertNotIn('service', [s.host for s in layout])

    def test_two_helpers_need_four_hosts_including_service(self):
        self.assertEqual([len(x) for x in layouts(8000, ('A',))], [1, 2])
        self.assertEqual([len(x) for x in layouts(20000)], [1, 3, 3])
        for helpers in [('service',), ('A', 'A'), ('D',)]:
            with self.assertRaises(ValueError):
                layouts(8000, helpers)

    def test_no_padding_or_overclaiming_capability(self):
        for total in (13849, 14000, 20000, 20080):
            self.assertEqual(len(layouts(total, ('A',))), 1)
            _, split = layouts(total, ('A',), Limits(128, 12288, tail_alignment=1))
            self.assertEqual(split[-1].end, total)
            self.assertLessEqual(abs(2 * split[0].end - total), 128)

    def test_images_hot_or_uncertified_prefix_stay_local(self):
        self.assertEqual(len(layouts(8000, multimodal=True)), 1)
        self.assertEqual(len(layouts(16000, cached=8000)), 1)
        for hit in (0, 128, 8192):
            plans = layouts(hit + 8000, ('A',), cached=hit)
            self.assertEqual(len(plans), 1 if hit else 2)
        _, pair = layouts(16192, cached=8192, shared_prefix=['B'])
        self.assertEqual(pair[0], Segment('B', 8192, 12160))
        self.assertEqual(verify_execution(pair, trace(pair)), 8000)
        self.assertEqual(len(layouts(16193, cached=8193, shared_prefix=['B'])), 1)
        self.assertEqual(len(layouts(8224, cached=8192, shared_prefix=['B'])), 1)


class KVTest(unittest.TestCase):
    def test_two_and_three_host_paged_causal_history(self):
        # The last 2048 positions may span two helpers. Physical IDs differ on each host.
        layout = (Segment('A', 256, 3072), Segment('B', 3072, 3840), Segment('D', 3840, 8000))
        pages = {h: [(i + offset) % 32 for i in range(32)] for h, offset in zip('ABD', [1, 2, 7])}
        for receiver in layout[1:]:
            for sliding in (False, True):
                spans = kv_slices(layout, receiver.host, page=256, tables=pages, sliding=sliding)
                recovered = []
                for span in spans:
                    source = next(s for s in layout if s.start <= span.position < s.end)
                    self.assertEqual(span.source, source.host)
                    for i in range(span.length):
                        for host, slot in [(source.host, span.source_slot), (receiver.host, span.target_slot)]:
                            physical, offset = divmod(slot + i, 256)
                            pos = pages[host].index(physical) * 256 + offset
                            self.assertEqual(pos, span.position + i)
                        recovered.append(pos)
                start = receiver.start - 2048 if sliding else 256
                self.assertEqual(recovered, list(range(start, receiver.start)))
        pages['D'][10] = -1
        with self.assertRaises(ValueError):
            kv_slices(layout, 'D', page=256, tables=pages, sliding=False)

    def test_tp4_all_layers_and_no_double_count(self):
        layout = layouts(8000, ('A',))[1]
        spans = trace(layout)
        first = spans[0]
        split = [replace(first, end=128), replace(first, start=128), *spans[1:]]
        self.assertEqual(verify_execution(layout, split), 8000)
        for bad in [spans[:-1], spans[1:], spans + [first], split[1:],
                    [replace(first, end=0), *spans[1:]], [*spans, replace(first, layer=52)]]:
            with self.assertRaises(ValueError):
                verify_execution(layout, bad)
        for bad in [(), (layout[0], layout[0]), (layout[0], replace(layout[1], start=4096)),
                    (layout[0], replace(layout[1], start=3840))]:
            with self.assertRaises(ValueError):
                verify_execution(bad, trace(bad))


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.local, self.pair = layouts(8000, ('A',))
        self.single = [Trial('s' + str(i), 'low', self.local, 6, {'D': Timing(0, 5, 0)},
                             trace(self.local)) for i in range(3)]
        self.multi = [Trial('m' + str(i), 'low', self.pair, elapsed,
                            {'A': Timing(0, 2, 0), 'D': Timing(0, 2, 1)}, trace(self.pair))
                      for i, elapsed in enumerate([4, 4, 12])]

    def decide(self, rows, queue=0, wait=1, margin=0, cohort='low'):
        return choose([self.local, self.pair], rows, cohort=cohort, queue_s={'A': queue, 'D': 0},
                      kv_wait_s={self.pair: {'A': 0, 'D': wait}}, min_gain_s=margin)

    def test_requires_three_independent_matched_runs(self):
        for rows in ([], self.multi, self.single, self.single + self.multi[:2] * 2):
            self.assertEqual(self.decide(rows), self.local)
        self.assertEqual(self.decide(self.single + self.multi, cohort='high'), self.local)
        self.assertEqual(self.decide(self.single + self.multi), self.pair)

    def test_load_network_and_margin_can_cancel_gain(self):
        for kwargs in (dict(queue=3), dict(wait=4), dict(margin=2), dict(wait=float('nan'))):
            self.assertEqual(self.decide(self.single + self.multi, **kwargs), self.local)

    def test_incomplete_evidence_not_admitted(self):
        for spans, elapsed in [(trace(self.local)[:-1], 6), (trace(self.local), 1)]:
            with self.assertRaises(ValueError):
                Trial('bad', 'low', self.local, elapsed, {'D': Timing(0, 5, 0)}, spans)


if __name__ == '__main__':
    unittest.main()
