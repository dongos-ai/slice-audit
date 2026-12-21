"""An integer lower bound for repeated prefixes with a variable minimum.

One uncached model, T equal prefixes and no other purchases. Each order is
uniform given earlier marks. Given its word and earlier marks, each report
is uniform over eligible minimizers. The minimum may change. This computes
an exact expectation of a lower bound, not the optimum over joint laws.
Run python -S scripts/anchor_integer.py, optionally with --exact.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
from math import comb

if __package__:
    from . import anchor_price as anchor
else:
    import anchor_price as anchor


def pointwise(counts, high):
    """Minimum integer d satisfying sum((high-d-x)_+ for x in counts) <= d.

    Let D be the union size minus b and L the smallest eligible union count.
    The final counts are x, excluding the residual. H is their largest value
    among earlier marks. An earlier marked count cannot exceed L. Comparing
    that prefix with the last gives D >= H-L. The final prefix must also be
    extended to at least L in every eligible group. Hence D >= sum(L-x)_+
    and D satisfies the displayed inequality. Its smallest possible value
    under these two inequalities is H minus the greatest integer l with
    T_l = l + sum(l-x)_+ <= H.
    """
    counts = tuple(counts)
    if not counts or any(type(x) is not int or x < 0 for x in (*counts, high)):
        raise ValueError("expected nonnegative integer counts and maximum")
    low, upper = 0, high + 1
    while upper - low > 1:
        level = (low + upper) // 2
        if level + sum(max(0, level - x) for x in counts) <= high:
            low = level
        else:
            upper = level
    return high - low


def _multiply(a, b, limit):
    """Multiply integer coefficient arrays, keeping degrees 0 through limit."""
    out = [0] * min(limit + 1, len(a) + len(b) - 1)
    for i, x in enumerate(a[: len(out)]):
        if x:
            for j in range(min(len(b), len(out) - i)):
                out[i + j] += x * b[j]
    return out


def _coefficient(a, b, degree):
    """A single coefficient of a product, without constructing that product."""
    left = max(0, degree + 1 - len(b))
    right = min(degree + 1, len(a))
    return sum(a[j] * b[degree - j] for j in range(left, right))


def _outside(g, b, residual, weights, level):
    """Separate low labels by deficit and all other labels by surplus."""
    limit = b - g * level
    top = len(weights) - 1
    below = [0] + weights[:level][::-1]
    above = weights[level:]
    low = [[1]]
    rest = [[comb(residual, j) for j in range(min(residual, limit) + 1)]]
    for _ in range(g - 1):
        low.append(_multiply(low[-1], below, top - level))
        rest.append(_multiply(rest[-1], above, limit))
    return low, rest


def threshold_totals(g, s, b, residual=0):
    """Count contributing (subset, h) pairs for exactly m high labels, 1 <= m < g.

    The T_l in pointwise() are strictly increasing. Consequently the bound
    increases by one at every positive level h except those with T_l = h.
    The increment contributes iff a prior mark reaches a count >= h.
    Count all subsets for i specified high labels, removing the exceptional
    levels. Binomial inversion then recovers the number for exactly m high
    labels. This table is independent of the number of earlier marks.
    """
    anchor._validate(g, s, b, residual, 1)
    return _totals(g, s, b, residual)


@lru_cache(maxsize=8)
def _totals(g, s, b, residual):
    if g == 1 or b in (0, g * s + residual):
        return (0,) * (g - 1)
    top = min(s, b)
    weights = [comb(s, j) for j in range(top + 1)]
    outside = {
        level: _outside(g, b, residual, weights, level) for level in range(1, min(top, b // g) + 1)
    }
    available = {
        i: [comb((g - i) * s + residual, j) for j in range(b + 1)]
        for i in range(1, min(g - 1, b) + 1)
    }
    choose = [[comb(n, j) for j in range(n + 1)] for n in range(g)]
    moments = [0] * (g + 1)
    for h in range(1, top + 1):
        high = [1]
        for i in range(1, min(g - 1, b // h) + 1):
            left = b - i * h
            high = _multiply(high, weights[h:], left)
            term = _coefficient(high, available[i], left)
            # Skip T_l = h. The i specified labels have no deficit below l.
            # If a others are low, they contribute exactly a*l - (h-l)
            # items. After shifting all nonlow labels by their minima, the
            # remaining degree is b - g*l - (i-1)*(h-l), independent of a.
            for level in range(1, min(h, len(outside)) + 1):
                deficit = h - level
                degree = b - g * level - (i - 1) * deficit
                if degree < 0:
                    break
                low, rest = outside[level]
                first = (deficit + level - 1) // level
                for a in range(first, min(g - i, deficit) + 1):
                    ways = choose[g - i][a] * low[a][deficit]
                    term -= ways * _coefficient(high, rest[g - i - a], degree)
            moments[i] += comb(g, i) * term
    # When all g labels are high, T_h=h and the increment vanishes.
    return tuple(
        sum((-1) ** (i - m) * comb(i, m) * moments[i] for i in range(m, g)) for m in range(1, g)
    )


def price(g=32, s=64, b=256, residual=0, turns=2):
    """Expected pointwise lower bound on additional purchases as a Fraction."""
    anchor._validate(g, s, b, residual, turns)
    if turns == 1:
        return Fraction()
    # The final word is independent of the iid uniform earlier marks.
    # A set of m high labels is missed by exactly (g-m)^(T-1) histories.
    histories = 1 if turns is None else g ** (turns - 1)
    numerator = 0
    for m, pairs in enumerate(threshold_totals(g, s, b, residual), 1):
        unseen = 0 if turns is None else (g - m) ** (turns - 1)
        numerator += pairs * (histories - unseen)
    return Fraction(numerator, histories * comb(g * s + residual, b))


def curve(g=32, s=64, b=256, residual=0, turns=anchor.TURNS):
    return {t: price(g, s, b, residual, t) for t in turns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", action="store_true", help="print full rational numbers")
    args = parser.parse_args()
    print("Lower bound on expected extra scores beyond 256, one model, 32 groups of 64")
    print("Prefixes   Integer bound")
    for t, extra in curve().items():
        label = "limit" if t is None else str(t)
        value = str(extra) if args.exact else f"{float(extra):.9f}"
        print(f"{label:>8}  {value:>14}")


if __name__ == "__main__":
    main()
