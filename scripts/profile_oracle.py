"""Independent integer check of a scored-reference decision, using only the stdlib.

This checks one look given its two cells and frozen prior. The scheduler must
separately check how the cells, draws and other-task pilot were obtained.
"""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import perm
from operator import index


def _gain(cell, i):
    """Relative likelihood change when unseen error count rises from i-1 to i."""
    n, m, x = cell
    # L(i)/L(i-1) = (1+x/i) * (1-(m-x)/(n-x+1-i)). Both factors decrease
    # weakly, so we can rank the increments of log L by this ratio minus one.
    return Fraction(x * (n - m + 1) - m * i, i * (n - x + 1 - i))


def _boundary(a, b, need):
    """Return the only possible rejection and a maximizing null error pair.

    For a fixed total t of unseen errors, take the strongest t increments
    across both cells. They can always be taken as two prefixes. Find the
    shortest left prefix whose next gain cannot displace the last right gain.
    This partitions the two sorted lists in logarithmically many comparisons.

    At t=need the last selected gain crosses from a passing to a failing
    population. If positive, the best passing likelihood is at t-1 (drop
    that increment). If negative, the best failing one is at t. The opposite
    null contains a global maximum, so its mixture ratio is at most one.
    A zero gain puts a global maximum on both sides.
    """
    lo, hi = max(0, need - (b[0] - b[1])), min(need, a[0] - a[1])
    while lo < hi:
        p = (lo + hi) // 2
        if _gain(a, p + 1) > _gain(b, need - p):
            lo = p + 1
        else:
            hi = p
    i, j = lo, need - lo
    gain, side = min(
        (_gain(cell, count), side)
        for side, (cell, count) in enumerate(((a, i), (b, j)))
        if count
    )
    left, right = a[2] + i, b[2] + j
    if gain < 0:
        return "ship", left, right
    if gain > 0:
        return "block", left - (side == 0), right - (side == 1)
    return None


@lru_cache(maxsize=256)
def _grid(na, nb, pivot, limit, prior_bp, verdict):
    """Count tickets on the specified two-dimensional mixture, retaining ties."""
    # Half-steps from the anchor. Round each shift before adding the anchor.
    steps = (-2, 0, 0, 1) if verdict == "ship" else (3, 5, 8, 16)
    totals = Counter()
    for step in steps:
        shift = round(Fraction((limit - pivot) * step, 2))
        totals[min(na + nb, max(0, pivot + shift))] += 1
    rates = Counter((0, 100, 300, 700, 1500, 3000, 5000))
    if prior_bp is not None:
        rates[prior_bp] += 6
        rates[prior_bp // 2] += 3
        rates[min(2 * prior_bp, 10000)] += 3
    tickets = Counter()
    for rate, copies in rates.items():
        preferred = round(Fraction(na * rate, 10000))
        for total, weight in totals.items():
            # Project onto splits fitting both cells. Uniform sampling has na=0.
            left = min(na, total, max(preferred, total - nb))
            tickets[left, total - left] += copies * weight
    return tuple(tickets.items())


@lru_cache(maxsize=2048)
def _ways(cell, total):
    """Count ordered draws giving the observed sequence. The shared divisor is P(n,m)."""
    n, m, x = cell
    return perm(total, x) * perm(n - total, m - x)


def action(a, b, pivot, limit, prior_bp, den=200, groups=2):
    """Return ship, block or more for two (population, drawn, wrong) tuples.

    In the paired design B consists of reference errors. For a uniform order
    put the entire task in B and use A=(0, 0, 0). Limit is the first failing
    total. Prior rates are basis points or None. All comparisons are inclusive.
    """
    try:
        a, b = tuple(map(index, a)), tuple(map(index, b))
        pivot, limit, den, groups = map(index, (pivot, limit, den, groups))
        if prior_bp is not None:
            prior_bp = index(prior_bp)
    except TypeError as exc:
        raise ValueError("integer scored-reference inputs required") from exc
    if (
        not all(0 <= x <= m <= n for n, m, x in (a, b))
        or not 0 <= pivot < limit <= a[0] + b[0]
        or (a[0] and b[0] != pivot)
        or (prior_bp is not None and not 0 <= prior_bp <= 10000)
        or den < 2
        or groups < 1
    ):
        raise ValueError("invalid scored-reference state")

    need = limit - a[2] - b[2]
    if need <= 0:
        return "block"
    if need > a[0] - a[1] + b[0] - b[1]:
        return "ship"
    peak = _boundary(a, b, need)
    if peak is None:
        return "more"
    verdict, i, j = peak
    grid = _grid(a[0], b[0], pivot, limit, prior_bp, verdict)
    factor = den if verdict == "ship" else groups * den
    target = None
    total = 0
    for (f, g), weight in grid:
        if a[2] <= f <= a[0] - a[1] + a[2] and b[2] <= g <= b[0] - b[1] + b[2]:
            # Late in an audit every ticket can be impossible. Avoid the
            # largest integer products unless the numerator has positive mass.
            if target is None:
                target = factor * sum(w for _, w in grid) * _ways(a, i) * _ways(b, j)
            total += weight * _ways(a, f) * _ways(b, g)
            if total >= target:
                return verdict
    return "more"
