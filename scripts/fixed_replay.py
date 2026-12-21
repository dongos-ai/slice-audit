"""Offline six-look replay for the scored-reference checkpoint panel.

The caller reconstructs the random permutations. This module checks the
schedule and verdict from those orders and two archived correctness rows.
"""

from functools import lru_cache
from math import comb

LOOKS = (128, 256, 512, 896, 1280, 1792)
SPEND = 40 * len(LOOKS)


@lru_cache(maxsize=256)
def _budget(n, m, den):
    return comb(n, m) // den


@lru_cache(maxsize=32768)
def _critical(n, k, m, den):
    """Least x with P(X >= x) <= 1/den for m draws from n with k marked.

    Count m-element samples, sweeping down from the most marks possible.
    At x marks there are C(k,x) C(n-k,m-x) samples. The quotient of
    consecutive terms below removes one mark and adds one unmarked item.
    Cache just the crossing for all permutations of the same reference.
    """
    left = _budget(n, m, den)
    high = min(m, k)
    ways = comb(k, high) * comb(n - k, m - high)
    for x in range(high, max(0, m + k - n) - 1, -1):
        if ways > left:
            return x + 1
        left -= ways
        ways = ways * x * (n - k - m + x) // ((k - x + 1) * (m - x + 1))
    raise ArithmeticError("tail failed to cross its budget")


@lru_cache(maxsize=16)
def _span(start, end):
    return frozenset(range(start, end))


def fixed(orders, prior, current):
    """Return (calls, rounds, outcome, reason, task), with -1 for all clear.

    Each task order permutes its contiguous span of absolute indices.
    A byte of one means correct. Every task must be active at the outset.
    """
    if (
        not orders
        or not all(
            isinstance(row, bytes) and row.count(0) + row.count(1) == len(row)
            for row in (prior, current)
        )
        or len(prior) != len(current)
        or sum(map(len, orders)) != len(prior)
    ):
        raise ValueError("expected aligned binary correctness rows and task orders")

    limits = []
    start = 0
    for order in orders:
        n = len(order)
        end = start + n
        if not n or set(map(type, order)) != {int} or set(order) != _span(start, end):
            raise ValueError("expected a permutation of each task span")
        limit = prior.count(0, start, end) + 3 * n // 100 + 1
        if limit > n:
            raise ValueError("inactive task in fixed panel")
        limits.append(limit)
        start = end

    active = range(len(orders))
    wrong = [0] * len(orders)
    calls = previous = 0
    for rounds, depth in enumerate((*LOOKS, max(map(len, orders))), 1):
        # A simultaneous batch is paid in full, even if the first task blocks.
        for g in active:
            batch = orders[g][previous:depth]
            calls += len(batch)
            wrong[g] += len(batch) - sum(map(current.__getitem__, batch))

        keep = []
        for g in active:
            n, limit = len(orders[g]), limits[g]
            m = min(depth, n)
            hits = m - wrong[g]
            if wrong[g] >= limit:
                return calls, rounds, "block", "count", g
            if hits > n - limit:
                continue
            # Turn both tests into upper tails. The failing boundary has
            # n-limit correct items, the passing boundary limit-1 errors.
            if hits >= _critical(n, n - limit, m, SPEND):
                continue
            if wrong[g] >= _critical(n, limit - 1, m, SPEND * len(orders)):
                return calls, rounds, "block", "upper_tail", g
            keep.append(g)
        if not keep:
            return calls, rounds, "ship", "all_clear", -1
        active, previous = keep, depth
    raise ArithmeticError("unresolved task after census")
