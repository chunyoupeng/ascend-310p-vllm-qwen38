# SPDX-License-Identifier: Apache-2.0
"""Offline block verification (Sun et al., 2024); no serving hooks.

python3 qwen38_v2/tests/v6_block_verify.py < trace.jsonl
One proposal per line: {"p":[0.5,1,0,0,0,0,0],"q":[1,0.5,1,1,1,1,1]}.
Record p_i(d_i), q_i(d_i) *after* filtering at every draft position,
even after first rejection. No bonus, token IDs or verification RNG needed.
The averages estimate tokens/step at the recorded contexts, not online TPS.
"""
import json
import sys
from fractions import Fraction


def estimate(p, q):
    """Serial and block yield estimators, averaged over proposals from q.

    w_i conditions on i draft tokens, not the entire proposal. A single
    trace's block estimate need not equal its conditional mean output length.
    """
    serial = w = serial_yield = block_yield = Fraction(1)
    for a, b in zip(p, q, strict=True):
        if not (0 <= a <= 1 and 0 < b <= 1):
            raise ValueError('invalid selected probabilities')
        ratio = Fraction(a) / Fraction(b)
        serial *= min(1, ratio)
        w = min(1, w * ratio)
        serial_yield += serial
        block_yield += w
    return serial_yield, block_yield


def _normalize(row):
    weights = {t: Fraction(v) for t, v in row.items() if v}
    if not weights or min(weights.values()) < 0:
        raise ValueError('invalid sparse row')
    total = sum(weights.values())
    return {t: v / total for t, v in weights.items()}


def block_law(draft, p, q):
    """Exact output tuple -> probability, conditional on the whole draft.

    p, q are lists of sparse token -> weight maps along this path. p includes
    one extra bonus row. q must be the actual conditional proposal law.
    """
    draft = tuple(draft)
    if len(p) != len(draft) + 1 or len(q) != len(draft):
        raise ValueError('incomplete proposal or missing bonus')
    stops = []
    w = Fraction(1)
    for i, token in enumerate(draft):
        target, proposal = _normalize(p[i]), _normalize(q[i])
        if token not in proposal:
            raise ValueError('draft outside proposal support')
        residual = {t: w * a - proposal.get(t, 0) for t, a in target.items()}
        residual = {t: r for t, r in residual.items() if r > 0}
        # Given no longer prefix won, stop with R/(1-w+R), then draw r/R.
        # If w=1 and R=0 a longer prefix wins surely; skip the 0/0 case.
        if residual:
            stops.append((i, residual, 1 - w + sum(residual.values())))
        w = min(1, w * target.get(token, 0) / proposal[token])

    bonus = _normalize(p[-1])
    law = {draft + (t,): w * a for t, a in bonus.items()} if w else {}
    remaining = 1 - w
    for i, residual, denominator in reversed(stops):
        if not remaining:
            break
        scale = remaining / denominator
        for t, r in residual.items():
            law[draft[:i] + (t,)] = scale * r
        remaining -= scale * sum(residual.values())
    return law


def verify(draft, p, q, rng):
    """Sample the reference law exactly with a seeded random.Random."""
    remaining = Fraction(1)
    for output, mass in block_law(draft, p, q).items():
        prob = mass / remaining
        if rng.randrange(prob.denominator) < prob.numerator:
            return output
        remaining -= mass
    raise AssertionError('incomplete block law')


if __name__ == '__main__':
    serial = block = 0.0
    n = 0
    for n, line in enumerate(sys.stdin, 1):
        row = json.loads(line, parse_float=Fraction)
        if len(row['p']) != 7 or len(row['q']) != 7:
            raise SystemExit(f'line {n}: expected all seven draft positions')
        a, b = estimate(row['p'], row['q'])
        serial += float(a)
        block += float(b)
    if not n:
        raise SystemExit('expected JSONL on stdin')
    print(json.dumps(dict(steps=n, serial=serial / n, block=block / n,
                          gain_pct=100 * (block / serial - 1))))
