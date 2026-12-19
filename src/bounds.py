"""Exact finite-population tails by counting placements of the marked items."""

from functools import lru_cache
from math import comb

# Per fixed candidate, false-ship and false-block upper bounds are each 1/40.
RISK_DEN = 40
LOOKS = (128, 256, 512, 896, 1280, 1792)
SHIP = "ship"
BLOCK = "block"
MORE = "more"


@lru_cache(maxsize=131072)
def small_tail(n, k, m, x, upper, den):
    """Is P(X >= x) or P(X <= x) <= 1/den for X~Hypergeom(n,k,m)?"""
    if not (0 <= k <= n and 0 <= m <= n and 0 <= x <= m and den >= 1):
        raise ValueError("invalid hypergeometric parameters")
    lo, hi = max(0, k - n + m), min(m, k)
    if upper:
        lo = max(lo, x)
    else:
        hi = min(hi, x)
    if lo > hi:
        return True
    # Favor counting failure locations when failures are rare. All integers.
    total = comb(n, k)
    ways = comb(m, lo) * comb(n - m, k - lo)
    count = ways
    for j in range(lo, hi):
        if den * count > total:
            return False
        ways = ways * (m - j) * (k - j) // ((j + 1) * (n - m - k + j + 1))
        count += ways
    return den * count <= total


def decision(n, bad, m, x, groups, looks=LOOKS):
    """Given a uniform suffix prefix, test whether the suffix has >=bad failures."""
    if n < 0 or m < 0 or m > n or x < 0 or x > m or groups < 1:
        raise ValueError("invalid audit state")
    if x >= bad:
        return BLOCK
    if x + n - m < bad:
        return SHIP
    if not m or m not in looks:
        return MORE
    # At a nonterminal look, n >= bad > 0. There are at most len(looks) looks.
    if small_tail(n, bad, m, x, False, RISK_DEN * len(looks)):
        return SHIP
    if small_tail(n, bad - 1, m, x, True, RISK_DEN * groups * len(looks)):
        return BLOCK
    return MORE
