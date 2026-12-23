"""Shared by the S6 gateway, scheduler and TP4 workers. Lab-only, no NPU imports."""
from __future__ import annotations

import os
import re

from muse_glimmer.prefill import Limits, balanced


def roles(limits: tuple[int, ...]) -> str:
    # One common workspace cap on each TP4. The last TP4 always owns decode.
    if (len(limits) not in (2, 3) or any(type(n) is not int or n % 128
                                       or not 3072 <= n <= 8192 for n in limits)
            or len(set(limits)) != 1):
        raise ValueError('expected two or three identical S6 workspace limits')
    return 'AC' if len(limits) == 2 else 'ABC'


def split(total: int, limits: tuple[int, ...], shift: str = '') -> tuple[int, ...]:
    """An empty plan means relay unchanged to C. Never pad or trim the prompt."""
    # Only A/B export page-aligned KV. C owns the partial final page; its
    # unaligned queries use the normal decoder layer if stagger is ineligible.
    alignment = int(os.environ.get('MUSE_WAVE_TAIL_ALIGNMENT', '32'))
    if alignment not in (1, 32):
        raise ValueError('S6 tail alignment must be 1 or 32')
    if not isinstance(shift, str) or (shift and not re.fullmatch(r'-?[0-9]{1,2}(,-?[0-9]{1,2})?', shift)):
        raise ValueError('invalid helper page offsets')
    offsets = tuple(map(int, shift.split(','))) if shift else ()
    return balanced(total, len(roles(limits)),
                    Limits(page=128, max_segment=limits[0], tail_alignment=alignment,
                           helper_page_shift=offsets))


def packet_rows(opts: dict, limits: tuple[int, ...]) -> tuple[int, ...]:
    total = opts.get('wave_total')
    if type(total) is not int or not 0 < total <= sum(limits):
        raise ValueError('invalid S6 wave token count')
    rows = split(total, limits, opts.get('wave_shift', ''))
    if not rows or type(opts.get('wave_tail')) is not int or rows[-1] != opts['wave_tail']:
        raise ValueError('inconsistent S6 wave tail')
    return rows


def incoming(role: str, rows: tuple[int, ...], layer: int) -> dict[str, tuple[int, int]]:
    """Source -> absolute (start, count); each helper spans at least one SWA window."""
    names = 'AC' if len(rows) == 2 else 'ABC'
    i = names.index(role)
    if not i:
        return {}
    if layer % 4 != 3:
        return {names[i - 1]: (sum(rows[:i]) - 2048, 2048)}
    return {names[j]: (sum(rows[:j]), rows[j]) for j in range(i)}
