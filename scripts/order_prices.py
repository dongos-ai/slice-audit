"""Exhaustive independent pricing of Record task orders on fixed trajectories.

Only rejections depend on order. In a rejection, the edge appending task t
costs its decision prefix if none of the tasks already visited would fail.
This depends on the set visited, so cache the edge bill while still walking
every branch of the permutation tree. No branch is optimized away. Ascending
children give the original task-index lexicographic tie break.

The census here supplies thresholds and identifies failing tasks for offline
pricing. A different sequence of models after disclosing a first failure
would require a separate calculation.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from itertools import accumulate, pairwise
from typing import Callable, NamedTuple


def _depth(bits, hits, misses, batch):
    """Locate the first whole batch meeting both monotone count requirements."""
    n = len(bits)
    left, right = -1, (n + batch - 1) // batch
    while right - left > 1:
        mid = (left + right) // 2
        end = min(n, mid * batch)
        count = bits.count(1, 0, end)
        if count >= hits and end - count >= misses:
            right = mid
        else:
            left = mid
    return min(n, right * batch)


class _Offer(NamedTuple):
    fixed: int
    failures: int
    visits: tuple[int, ...]

    def detail(self, order):
        paid = self.fixed
        if self.failures:
            for t in order:
                paid += self.visits[t]
                if self.failures & (1 << t):
                    return paid, t
        return paid, None


def _trajectory(sizes, spans, rows, batch):
    peak = [0] * len(sizes)
    receipts = []
    initial = 0
    for i, row in enumerate(_iterate(rows)):
        if (
            type(row) is not bytes or len(row) != spans[-1][1]
            or row.count(0) + row.count(1) != len(row)
        ):
            raise ValueError("expected one full row of binary bytes per model")
        scores = [row.count(1, a, b) for a, b in spans]
        hurdles = [max(0, peak[t] - 3 * n // 100) for t, n in enumerate(sizes)]
        mask = sum(1 << t for t, score in enumerate(scores) if score < hurdles[t])
        fixed = initial if i == 1 else 0
        visits = []
        for t, (a, b) in enumerate(spans):
            n, q = sizes[t], hurdles[t]
            bits = row[a:b]
            if mask:
                # To fail, even filling every unread slot with a hit must
                # leave fewer than q. A pass needs q visible hits.
                need = (0, n - q + 1) if scores[t] < q else (q, 0)
                visits.append(_depth(bits, *need, batch))
            else:
                # A strict increase of the clipped threshold requires the
                # exact new count. Otherwise certify both the current pass
                # and an upper count no higher than the prior ceiling.
                ceiling = q + 3 * n // 100
                fixed += n if scores[t] > ceiling else _depth(bits, q, n - ceiling, batch)
                peak[t] = max(peak[t], scores[t])
        if i == 0:
            initial = fixed
        else:
            receipts.append(_Offer(fixed, mask, tuple(visits)))
    if not receipts:
        raise ValueError("each trajectory needs an initial model and at least one offer")
    return tuple(receipts)


def _iterate(values):
    try:
        return iter(values)
    except TypeError as exc:
        raise ValueError("expected an iterable") from exc


@dataclass(frozen=True, slots=True)
class OrderCosts:
    greedy: tuple[int, ...]
    _runs: tuple[tuple[_Offer, ...], ...] = field(repr=False)
    _fixed: int = field(repr=False)
    _edge: Callable[[int, int], int] = field(repr=False)

    def _order(self, order):
        order = tuple(_iterate(order))
        if any(type(t) is not int for t in order) or sorted(order) != list(range(len(self.greedy))):
            raise ValueError("expected a task permutation")
        return order

    def details(self, order):
        """Return (paid, first failing task or None) per offer, grouped by run."""
        order = self._order(order)
        return [[row.detail(order) for row in run] for run in self._runs]

    def price(self, order):
        """Pooled count of paid answers, including all initial work."""
        total, seen = self._fixed, 0
        for t in self._order(order):
            total += self._edge(seen, t)
            seen |= 1 << t
        return total

    def prices(self):
        """Yield (order tuple, bill) for every permutation in lexicographic order."""
        full = (1 << len(self.greedy)) - 1

        def walk(path, seen, paid):
            if seen == full:
                yield path, paid
                return
            todo = full ^ seen
            while todo:
                bit = todo & -todo
                t = bit.bit_length() - 1
                yield from walk(path + (t,), seen | bit, paid + self._edge(seen, t))
                todo ^= bit

        yield from walk((), 0, self._fixed)


def costs(sizes, trajectories, batch=64):
    """Price one common order over runs of flat 0/1 byte strings, initial first."""
    sizes = tuple(_iterate(sizes))
    if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("expected positive task sizes")
    if type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("expected an integer batch in 1..64")
    spans = tuple(pairwise(accumulate(sizes, initial=0)))
    runs = tuple(_trajectory(sizes, spans, rows, batch) for rows in _iterate(trajectories))
    if not runs:
        raise ValueError("expected at least one trajectory")
    fixed = sum(row.fixed for run in runs for row in run)
    rejected = tuple(row for run in runs for row in run if row.failures)

    @cache
    def edge(seen, t):
        return sum(row.visits[t] for row in rejected if not (row.failures & seen))

    def rate_key(t):
        failures = sum(bool(row.failures & (1 << t)) for row in rejected)
        # Include visits that would pass. A zero bill implies no failures.
        return (-Fraction(failures, edge(0, t)) if failures else Fraction(0), t)

    greedy = tuple(sorted(range(len(sizes)), key=rate_key))
    return OrderCosts(greedy, runs, fixed, edge)
