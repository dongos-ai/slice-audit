"""A constructive upper bound for repeated disclosures with variable minima.

One initially uncached model. All groups have equal size, with no residual.
Exact prices at the infinite horizon, conservative prices at finite horizons.
The menu is constructed on sorted count profiles. See docs/ANCHOR-MENU.md.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
from math import comb

if __package__:
    from . import anchor_floor, anchor_integer, anchor_price
else:
    import anchor_floor
    import anchor_integer
    import anchor_price


def menu(profile):
    """A feasible count vector per possible mark, before random relabeling.

    Each row has the same sum. Rows 0..g-2 have the original sorted counts
    (up to permutation). Row g-1 transfers one from the maximum to the minimum.
    """
    x = tuple(profile)
    if (
        len(x) < 3
        or any(type(v) is not int or v < 0 for v in x)
        or x != tuple(sorted(x))
        or x[0] == x[1]
        or x[-2] == x[-1]
        or x[-1] - x[0] < 3
    ):
        raise ValueError("need sorted counts with unique extremes separated by at least three")
    low, high = x[0], x[-1]
    rows = []
    for i in range(len(x) - 1):
        row = list(x)
        row[0], row[i] = row[i], row[0]
        rows.append(tuple(row))
    rows.append((high - 1, *x[1:-1], low + 1))
    return tuple(rows)


@lru_cache(maxsize=4096)
def _subsets(s, n, total, lo, hi):
    """Count labeled draws with each of n group counts inside [lo, hi].

    For P(z)=sum_j C(s,lo+j)z^j and Q=P^n, use PQ' = nP'Q.
    """
    if not n:
        return int(total == 0)
    if total < n * lo or total > n * hi:
        return 0
    target = total - n * lo
    if target > n * hi - total:
        return _subsets(s, n, n * s - total, s - hi, s - lo)
    p = [comb(s, j) for j in range(lo, hi + 1)]
    q = [p[0] ** n]
    for k in range(1, target + 1):
        v = sum(((n + 1) * j - k) * p[j] * q[k - j] for j in range(1, min(k, hi - lo) + 1))
        coeff, rem = divmod(v, k * p[0])
        if rem or coeff < 0:
            raise ArithmeticError("invalid coefficient")
        q.append(coeff)
    return q[-1]


def _mass(g, s, b, m, h):
    """Weight of all menus with extrema m,h, in units of 1/C(gs,b).

    Start with all ordered subsets with unique extrema m,h. Cap the
    weight of each sorted shape x by g times that of its image y.
    The cap matters only when y has many tied extrema. Enumerate their
    multiplicities only where it can bind. No count-vector enumeration.
    """
    n = g - 2
    draws = b - m - h
    middle = _subsets(s, n, draws, m + 1, h - 1)
    if not middle:
        return Fraction()
    base = g * (g - 1) * comb(s, m) * comb(s, h)
    weight = Fraction(middle)
    num = g * (s - m) * h
    den = (m + 1) * (s - h + 1)
    if num >= den * (g**2 // 4):
        return weight * base
    # Exactly i and j interior counts are equal to m+1 and h-1.
    for i in range(n + 1):
        for j in range(n - i + 1):
            divisor = den * (i + 1) * (j + 1)
            if num >= divisor:
                continue
            inner = _subsets(s, n - i - j, draws - i * (m + 1) - j * (h - 1), m + 2, h - 2)
            if inner:
                repetitions = comb(n, i) * comb(n - i, j)
                pairs = repetitions * comb(s, m + 1) ** i * comb(s, h - 1) ** j
                weight -= inner * pairs * Fraction(divisor - num, divisor)
    if not 0 < weight <= middle:
        raise ArithmeticError("bad menu weight")
    return weight * base


@lru_cache(maxsize=8)
def masses(g=32, s=64, b=256):
    """Return (minimum, maximum, probability) rows for the menu component."""
    anchor_price.price(g, s, b, turns=1)
    size = comb(g * s, b)
    if g < 3:
        return ()
    rows = []
    for m in range(b // g + 1):
        for h in range(max(m + 3, (b + g - 1) // g), min(s, b) + 1):
            raw = _mass(g, s, b, m, h)
            if raw:
                rows.append((m, h, raw / size))
    if sum((w for _, _, w in rows), Fraction()) > 1:
        raise ArithmeticError("overcommitted menu mass")
    return tuple(rows)


def reduction(g, s, b, turns):
    """Guaranteed reduction vs the original-plan policy, averaged over shapes.

    At the limit the value is exact. For finite T one can choose menus only
    for extrema with a positive lower bound on the improvement. Selection is
    fixed before sampling. Unused mass returns to the original-plan policy.
    """
    anchor_price.price(g, s, b, turns=turns)
    if g < 3 or turns == 1:
        return Fraction()
    rate = Fraction(g - 2, g)
    if turns is None:
        return rate * sum((w for _, _, w in masses(g, s, b)), Fraction())
    scale = g**turns
    latest = max(j ** (turns - 1) * (g - j) for j in range(1, g))
    gain = Fraction()
    for m, h, w in masses(g, s, b):
        loss = (g - 1) ** turns - (b - g * m) + (h - 1 - m) * latest
        gain += w * max(Fraction(), rate - Fraction(loss, scale))
    return gain


def bounds(g=32, s=64, b=256, turns=None):
    """Certified interval on additional items, independent of any model answers."""
    floors = anchor_floor.bounds(g, s, b, turns=turns)
    integer = anchor_integer.price(g, s, b, turns=turns)
    delta = reduction(g, s, b, turns)
    lower = max(floors["lower"], integer)
    upper = floors["upper"] - delta
    if lower > upper:
        raise ArithmeticError("contradictory bounds")
    return dict(lower=lower, upper=upper, integer=integer, anchor=floors["upper"], gain=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", action="store_true", help="show full rational numbers")
    args = parser.parse_args()

    def display(x):
        return str(x) if args.exact else f"{float(x):.9f}"

    mass = sum(w for _, _, w in masses())
    print("One model, 256-item prefixes, 32 groups of 64, no residual")
    print(f"Menu probability at the limit: {display(mass)}")
    print("Prefixes    Lower total    Upper total     Original     Min saving")
    for t in anchor_price.TURNS:
        r = bounds(turns=t)
        label = "limit" if t is None else str(t)
        print(
            f"{label:>8} {display(256 + r['lower']):>14} {display(256 + r['upper']):>14}"
            f" {display(256 + r['anchor']):>14} {display(r['gain']):>14}"
        )


if __name__ == "__main__":
    main()
