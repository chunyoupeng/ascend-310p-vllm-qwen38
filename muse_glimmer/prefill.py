"""Muse TP4 prefill: generate lab layouts and admit only measured speedups.

All token intervals are absolute and half-open. The last segment owns decode.
This module schedules work; it does not implement the vLLM worker transport.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import InitVar, asdict, dataclass
from itertools import permutations
from statistics import median
from typing import Iterable, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class Segment:
    host: str
    start: int
    end: int


Layout = Tuple[Segment, ...]


@dataclass(frozen=True)
class Limits:
    page: int
    max_segment: int = 6912
    min_tail: int = 3072
    tail_alignment: int = 32
    min_helper: int = 2048
    helper_page_shift: tuple[int, ...] = ()

    def __post_init__(self):
        if min(self.page, self.max_segment, self.min_tail, self.tail_alignment, self.min_helper) <= 0:
            raise ValueError('limits must be positive')
        if self.min_tail > self.max_segment:
            raise ValueError('tail cannot fit in a segment')
        if len(self.helper_page_shift) > 2 or any(type(n) is not int for n in self.helper_page_shift):
            raise ValueError('expected at most two signed whole-page offsets')


def balanced(tokens: int, count: int, limits: Limits) -> tuple[int, ...]:
    """Minimize peak rows, then apply an optional measured load-balance experiment."""
    if count not in (2, 3):
        raise ValueError('expected two or three TP4 participants')
    page = limits.page
    helpers = count - 1
    lower = max(helpers * math.ceil(limits.min_helper / page), math.ceil((tokens - limits.max_segment) / page))
    upper = min(helpers * (limits.max_segment // page), (tokens - limits.min_tail) // page)
    best = ()
    for pages in range(lower, upper + 1):
        tail = tokens - pages * page
        if tail % limits.tail_alignment:
            continue
        # Given the tail, spreading whole pages evenly minimizes the helper peak.
        base, extra = divmod(pages, helpers)
        sizes = tuple((base + (i < extra)) * page for i in range(helpers)) + (tail,)
        if not best or (max(sizes), -min(sizes)) < (max(best), -min(best)):
            best = sizes
    if best and limits.helper_page_shift:
        if len(limits.helper_page_shift) != helpers:
            return ()
        head = tuple(n + delta * page for n, delta in zip(best, limits.helper_page_shift))
        tail = tokens - sum(head)
        if (not all(limits.min_helper <= n <= limits.max_segment for n in head)
                or not limits.min_tail <= tail <= limits.max_segment or tail % limits.tail_alignment):
            return ()
        return (*head, tail)
    return best


def candidates(total: int, *, decoder: str, helpers: Sequence[str], reserved: str,
               limits: Limits, cached: int = 0, multimodal: bool = False,
               shared_prefix: Iterable[str] = ()) -> list[Layout]:
    """Local first, then experimental 2/3-host layouts. Never dispatch these blindly.

    shared_prefix lists helpers independently verified to have the *same* complete
    prefix as the decoder for this request and cache generation, not merely a hit count.
    """
    if not 0 <= cached < total:
        raise ValueError('need at least one fresh token after the verified prefix')
    hosts = (reserved, decoder, *helpers)
    if not all(hosts) or len(set(hosts)) != len(hosts):
        raise ValueError('reserved, decoder and helper host IDs must be distinct')
    result = [(Segment(decoder, cached, total),)]
    if multimodal or cached % limits.page:
        return result
    verified = set(shared_prefix)
    available = [h for h in helpers if not cached or h in verified]
    for n in range(2, min(3, len(available) + 1) + 1):
        sizes = balanced(total - cached, n, limits)
        if not sizes:
            continue
        for order in permutations(available, n - 1):
            start = cached
            layout = []
            for host, size in zip((*order, decoder), sizes):
                layout.append(Segment(host, start, start + size))
                start += size
            result.append(tuple(layout))
    return result


@dataclass(frozen=True)
class KVSlice:
    source: str
    position: int
    source_slot: int
    target_slot: int
    length: int


def kv_slices(layout: Layout, target: str, *, sliding: bool, page: int,
              tables: Mapping[str, Sequence[int]]) -> list[KVSlice]:
    """Map one layer's dependencies using each host's own logical-to-physical pages.

    tables must be pinned for this operation. Positions before layout[0].start
    already exist on every participant. Do not use sliding-window pages as a
    substitute for global history or to publish a complete new prefix.
    """
    receiver = next(s for s in layout if s.host == target)
    floor = receiver.start - 2048 if sliding else 0
    result = []
    for src in layout:
        if src == receiver:
            break
        pos = max(floor, src.start)
        while pos < src.end:
            logical, offset = divmod(pos, page)
            size = min(page - offset, src.end - pos)
            a, b = tables[src.host][logical], tables[target][logical]
            if a < 0 or b < 0:
                raise ValueError('unmapped KV page')
            result.append(KVSlice(src.host, pos, a * page + offset, b * page + offset, size))
            pos += size
    return result


@dataclass(frozen=True)
class LayerSpan:
    host: str
    rank: int
    layer: int
    start: int
    end: int


def verify_execution(layout: Layout, spans: Iterable[LayerSpan]) -> int:
    """Verify actual per-layer computed ranges (not cumulative scheduler lengths)."""
    if (not layout or len({s.host for s in layout}) != len(layout)
            or any(not 0 <= s.start < s.end for s in layout)
            or any(a.end != b.start for a, b in zip(layout, layout[1:]))):
        raise ValueError('non-contiguous or invalid layout')
    expected = {(s.host, rank, layer): s.start for s in layout
                for rank in range(4) for layer in range(52)}
    ends = {s.host: s.end for s in layout}
    for span in spans:
        key = (span.host, span.rank, span.layer)
        if expected.get(key) != span.start or not span.start < span.end <= ends[span.host]:
            raise ValueError(f'unexpected, repeated or non-contiguous span: {span}')
        expected[key] = span.end
    for (host, rank, layer), position in expected.items():
        if position != ends[host]:
            raise ValueError(f'incomplete execution: {host} rank {rank} layer {layer}')
    return layout[-1].end - layout[0].start


@dataclass(frozen=True)
class Timing:
    queue_s: float
    compute_s: float
    kv_wait_s: float

    def __post_init__(self):
        if self.compute_s <= 0 or any(not math.isfinite(x) or x < 0 for x in (
                self.queue_s, self.compute_s, self.kv_wait_s)):
            raise ValueError('invalid segment timing')


@dataclass(frozen=True)
class Trial:
    run_id: str
    cohort: str
    layout: Layout
    first_content_s: float
    timings: Mapping[str, Timing]
    spans: InitVar[Iterable[LayerSpan]]

    def __post_init__(self, spans: Iterable[LayerSpan]):
        verify_execution(self.layout, spans)
        if not self.run_id or not self.cohort:
            raise ValueError('missing trial identity')
        if set(self.timings) != {s.host for s in self.layout}:
            raise ValueError('incomplete segment timings')
        if not math.isfinite(self.first_content_s) or any(
                t.queue_s + t.compute_s + t.kv_wait_s > self.first_content_s
                for t in self.timings.values()):
            raise ValueError('inconsistent first content time')

    def predict(self, queue_s: Mapping[str, float], kv_wait_s: Mapping[str, float]) -> float:
        """Retain measured HTTP and decode overhead; replace only the critical path."""
        measured = max(t.queue_s + t.compute_s + t.kv_wait_s for t in self.timings.values())
        current = max(queue_s[h] + t.compute_s + kv_wait_s[h] for h, t in self.timings.items())
        return self.first_content_s + current - measured


def choose(layouts: Sequence[Layout], trials: Iterable[Trial], *, cohort: str,
           queue_s: Mapping[str, float], kv_wait_s: Mapping[Layout, Mapping[str, float]],
           min_gain_s: float = 0) -> Layout:
    """Use matching validated trials from ONE workload/model/sampling cohort only.

    A missing queue or network estimate makes that layout unavailable. The local
    path needs no network. Ties and insufficient data favor fewer participants.
    """
    local = layouts[0]
    if not math.isfinite(min_gain_s) or min_gain_s < 0:
        raise ValueError('invalid gain threshold')
    scores = {layout: [] for layout in layouts}
    seen = set()
    for trial in trials:
        layout = trial.layout
        if trial.cohort != cohort or layout not in scores or trial.run_id in seen:
            continue
        seen.add(trial.run_id)
        network = {local[0].host: 0.0} if layout == local else kv_wait_s.get(layout, {})
        if all(h in queue_s and h in network and math.isfinite(queue_s[h]) and queue_s[h] >= 0
               and math.isfinite(network[h]) and network[h] >= 0 for h in trial.timings):
            scores[layout].append(trial.predict(queue_s, network))
    if len(scores[local]) < 3:
        return local
    best = local
    for layout, times in scores.items():
        if len(times) < 3:
            continue
        margin = min_gain_s if len(layout) > len(best) else 0
        if median(times) + margin < median(scores[best]):
            best = layout
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description='Print isolated Muse prefill experiments, not dispatch decisions')
    parser.add_argument('tokens', nargs='+', type=int)
    parser.add_argument('--decoder', required=True)
    parser.add_argument('--reserved', required=True)
    parser.add_argument('--helper', action='append', default=[])
    parser.add_argument('--page', required=True, type=int)
    parser.add_argument('--max-segment', type=int, default=6912)
    parser.add_argument('--min-tail', type=int, default=3072)
    parser.add_argument('--tail-alignment', type=int, default=32)
    parser.add_argument('--cached', type=int, default=0)
    parser.add_argument('--multimodal', action='store_true')
    args = parser.parse_args()
    try:
        limits = Limits(args.page, args.max_segment, args.min_tail, args.tail_alignment)
        for total in args.tokens:
            plans = candidates(total, decoder=args.decoder, helpers=args.helper,
                               reserved=args.reserved, limits=limits, cached=args.cached,
                               multimodal=args.multimodal)
            print(json.dumps({'total': total, 'cached': args.cached, 'new': total - args.cached,
                              'trials': [[asdict(s) for s in layout] for layout in plans]}))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
