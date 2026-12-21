"""Exact path enumeration of the adaptive two-cell design, including interior nulls."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
import csv
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.profile import decide, maximum, mass
from src.bounds import SHIP, BLOCK, MORE
from src.race import Cell, next_chunk


def brute(a, b, k, ge):
    return max(
        [
            mass(*a, i) * mass(*b, j)
            for i in range(a[0] + 1)
            for j in range(b[0] + 1)
            if (i + j >= k if ge else i + j <= k)
        ]
        or [0]
    )


def check_modes(upper=5):
    states = [(n, m, x) for n in range(upper + 1) for m in range(n + 1) for x in range(m + 1)]
    comparisons = 0
    for a, b in product(states, repeat=2):
        for k, ge in product(range(a[0] + b[0] + 1), (False, True)):
            if brute(a, b, k, ge) != maximum(a, b, k, ge):
                raise ArithmeticError((a, b, k, ge))
            comparisons += 1
    return comparisons


def enumerate_live(a, b, k, groups, batch, pivot=None):
    # A prefix is a pair of ordered strings. Allocation is predictable, so
    # extending a cell by one batch yields C(batch, hits) distinct children.
    # No sampling distribution or particular truth is assumed here.
    alive = {(0, 0, 0, 0): 1}
    stopped = []
    while alive:
        nxt = defaultdict(int)
        for (m, x, r, y), paths in alive.items():
            cells = [Cell(np.empty(a), m, x), Cell(np.empty(b), r, y)]
            j, size = next_chunk(cells, batch)
            if size == 0:
                raise ArithmeticError("no progress")
            for h in range(size + 1):
                drawn = [m, x, r, y]
                drawn[2 * j] += size
                drawn[2 * j + 1] += h
                i, u, draws_b, v = drawn
                vote = decide((a, i, u), (b, draws_b, v), k, groups, 40, pivot)
                count = paths * comb(size, h)
                if vote == MORE:
                    nxt[tuple(drawn)] += count
                else:
                    stopped.append((vote, count, *drawn))
        alive = nxt
    return stopped


def exact(a, b, k, groups, batch, pivot=None):
    stopped = enumerate_live(a, b, k, groups, batch, pivot)
    worst = {SHIP: Fraction(0), BLOCK: Fraction(0)}
    arg = {SHIP: None, BLOCK: None}
    for f, g in product(range(a + 1), range(b + 1)):
        count = {SHIP: 0, BLOCK: 0}
        for action, paths, m, x, r, y in stopped:
            if f >= x and g >= y:
                count[action] += paths * comb(a - m, f - x) * comb(b - r, g - y)
        total = comb(a, f) * comb(b, g)
        if sum(count.values()) != total:
            raise ArithmeticError("lost paths")
        error = SHIP if f + g >= k else BLOCK
        risk = Fraction(count[error], total)
        if risk > worst[error]:
            worst[error] = risk
            arg[error] = (f, g)
    if worst[SHIP] > Fraction(1, 40) or worst[BLOCK] > Fraction(1, 40 * groups):
        raise ArithmeticError("exceeded risk")
    return dict(
        first=a,
        second=b,
        boundary=k,
        groups=groups,
        batch=batch,
        pivot=pivot,
        allocations=(a + 1) * (b + 1),
        stops=len(stopped),
        false_clear=str(worst[SHIP]),
        clear_at=arg[SHIP],
        false_block=str(worst[BLOCK]),
        block_at=arg[BLOCK],
    )


def main(root):
    rows = []
    for a, b in [(3, 12), (6, 10), (0, 16), (8, 8), (12, 4), (9, 11)]:
        for k in sorted(set([1, 2, 4, 8, 12, a + b])):
            for g, batch in [(1, 1), (8, 3)]:
                rows.append(exact(a, b, k, g, batch))
        if a > 0:
            rows.append(exact(a, b, b + 1, 2, 1, b))
            rows.append(exact(a, b, b + 2, 8, 3, b))
    with (root / "exact.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        "profile comparisons",
        check_modes(),
        "complete populations",
        sum(r["allocations"] for r in rows),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
