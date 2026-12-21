"""Anytime exact integer likelihood tests on two risk strata.

The numerator is a fixed joint mixture. The denominator profiles the entire
composite null. Allocation may depend on previously returned labels.
"""

from functools import lru_cache
from math import comb
from operator import index

from .bounds import MORE, BLOCK, SHIP, RISK_DEN


@lru_cache(maxsize=65536)
def mass(n, m, x, f):
    """Ordered likelihood, omitting the same 1/C(n,m)/C(m,x) for every f."""
    if not x <= f <= n - m + x:
        return 0
    return comb(f, x) * comb(n - f, m - x)


def ratio(s, f):
    """Numerator and denominator of the likelihood ratio at f+1 versus f."""
    n, m, x = s
    return (f + 1) * (n - f - m + x), (f + 1 - x) * (n - f)


def mode(s):
    n, m, x = s
    return min(n - m + x, (n + 1) * x // m if m else x)


def maximum(a, b, k, at_least):
    """Largest likelihood when the total is >= k (or <= k). O(log n) comparisons."""
    i, j = mode(a), mode(b)
    if (at_least and i + j >= k) or (not at_least and i + j <= k):
        return mass(*a, i) * mass(*b, j)
    # A constrained mode exists on the boundary by coordinate-wise unimodality.
    lo = max(a[2], k - (b[0] - b[1] + b[2]))
    hi = min(a[0] - a[1] + a[2], k - b[2])
    if hi < lo:
        return 0
    while lo < hi:
        mid = (lo + hi) // 2
        u, v = ratio(a, mid)
        p, q = ratio(b, k - mid - 1)
        if u * q > v * p:
            lo = mid + 1
        else:
            hi = mid
    return mass(*a, lo) * mass(*b, k - lo)


@lru_cache(maxsize=8192)
def support(n1, n2, bad, clearing, pivot=None, prior_bp=None):
    """Prior on integer failure counts. Multiplicities give intentional weights."""
    n = n1 + n2
    if pivot is not None:
        # In a net-accuracy audit the reference has pivot errors. In the
        # paired design cell A was correct, cell B incorrect. Under random
        # allocation there is only B and the same priors on the total.
        if not 0 <= pivot < bad <= n or (n1 and n2 != pivot):
            raise ValueError("invalid net-accuracy anchor")
        prior = {}
        distance = bad - pivot
        shifts = (-1, 0, 0, 1 / 2) if clearing else (1.5, 2.5, 4, 8)
        for shift in shifts:
            total = max(0, min(n, pivot + round(shift * distance)))
            rates = (0, 100, 300, 700, 1500, 3000, 5000)
            if prior_bp is not None:
                # Extra mass near the loss rate from *other* groups. At no
                # point does this choose a prior from the tested group's bits.
                q = prior_bp
                rates += tuple([q] * 6 + [q // 2] * 3 + [min(10000, q * 2)] * 3)
            for bp in rates:
                left = max(total - n2, min(n1, total, round(n1 * bp / 10000)))
                key = left, total - left
                prior[key] = prior.get(key, 0) + 1
        return tuple((i, j, w) for (i, j), w in prior.items())
    if clearing:
        totals = [0, 0, bad // 8, bad // 3, (bad * 3) // 5, (bad * 4) // 5]
    else:
        totals = [min(n, max(bad, (bad * q + 5) // 10)) for q in (12, 16, 24, 40, 80, 140)]
    prior = {}
    for total in totals:
        splits = (round(total * n1 / n), round(0.65 * total), round(0.94 * total)) if n1 else (0,)
        for ideal in splits:
            left = max(total - n2, min(n1, ideal))
            key = (left, total - left)
            prior[key] = prior.get(key, 0) + 1
    return tuple((i, j, count) for (i, j), count in prior.items())


def passes(a, b, bad, clearing, den, pivot=None, prior_bp=None):
    alternatives = support(a[0], b[0], bad, clearing, pivot, prior_bp)
    null = maximum(a, b, bad if clearing else bad - 1, clearing)
    threshold = den * sum(w for _, _, w in alternatives) * null
    total = 0
    for i, j, w in alternatives:
        total += w * mass(*a, i) * mass(*b, j)
        if total >= threshold:
            return True
    return False


@lru_cache(maxsize=65536)
def decide(a, b, bad, groups, den=RISK_DEN, pivot=None, prior_bp=None):
    """Each state is (population, drawn, wrong). All calls include every draw."""
    a, b = tuple(map(index, a)), tuple(map(index, b))
    bad, groups, den = map(index, (bad, groups, den))
    if (
        not all(0 <= x <= m <= n for n, m, x in (a, b))
        or not 1 <= bad <= a[0] + b[0]
        or groups < 1
        or den < 2
    ):
        raise ValueError("invalid profile state")
    observed = a[2] + b[2]
    if observed >= bad:
        return BLOCK
    if observed + a[0] - a[1] + b[0] - b[1] < bad:
        return SHIP
    if passes(a, b, bad, True, den, pivot, prior_bp):
        return SHIP
    if passes(a, b, bad, False, den * groups, pivot, prior_bp):
        return BLOCK
    return MORE
