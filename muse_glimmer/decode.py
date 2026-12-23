"""Request-boundary draft sizing for isolated, fixed-width B1 decode runs."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

WIDTHS = (0, 3, 5, 7)


@dataclass(frozen=True)
class Sample:
    width: int
    steps: int
    by_position: tuple[int, ...]
    advanced: int  # actual completion tokens minus the first (prefill) token
    seconds: float  # server decode time, not POST-to-finish or visible text time

    def __post_init__(self) -> None:
        if self.width not in WIDTHS or len(self.by_position) != self.width:
            raise ValueError('wrong draft width or position count')
        if self.steps <= 0 or not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError('invalid steps or decode time')
        if any(a < b for a, b in zip((self.steps, *self.by_position), (*self.by_position, 0))):
            raise ValueError('inconsistent acceptance counters')
        # A final speculative block can be clipped by stop, never by more than K.
        nominal = self.steps + sum(self.by_position)
        if not self.steps <= self.advanced <= nominal or nominal - self.advanced > self.width:
            raise ValueError('inconsistent decoded token count')

    @property
    def tps(self) -> float:
        return self.advanced / self.seconds

    def stats(self) -> dict:
        return dict(steps=self.steps, accepted_per_position=self.by_position,
                    acceptance_per_position=[n / self.steps for n in self.by_position],
                    advanced=self.advanced, tokens_per_step=self.advanced / self.steps,
                    ms_per_step=1000 * self.seconds / self.steps,
                    decode_s=self.seconds, decode_tps=self.tps)


class DraftPolicy:
    """One instance per matched workload. Only choose among measured, loaded widths.

    Observations come from the benchmark or clean serving windows. The host must
    never resize a captured graph in place. Absent a complete comparison, keep
    the current path. A small relative margin suppresses switching on noise.
    """

    def __init__(self, widths: tuple[int, ...] = WIDTHS, window: int = 3,
                 margin: float = 0.03):
        if not widths or set(widths) - set(WIDTHS) or window < 1 or not 0 <= margin < 1:
            raise ValueError('invalid policy settings')
        self.margin = margin
        self.history: dict[int, deque[Sample]] = {k: deque(maxlen=window) for k in widths}

    def observe(self, sample: Sample) -> None:
        self.history[sample.width].append(sample)

    def rates(self) -> dict[int, float]:
        # Within each observation, TPS = realized progress/step divided by s/step.
        # Measure each width independently: neither acceptance nor cost scales linearly.
        return {k: median(s.tps for s in rows) for k, rows in self.history.items()
                if len(rows) == rows.maxlen}

    def choose(self, current: int) -> int:
        if current not in self.history:
            raise ValueError('current width unavailable')
        rates = self.rates()
        if len(rates) != len(self.history):
            return current
        best = max(rates, key=rates.__getitem__)
        return best if rates[best] > rates[current] * (1 + self.margin) else current
