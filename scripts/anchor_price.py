"""Exact distinct-item costs of anchored and successive exchanges.

One model, g exchangeable labels of size s, residual unmarked items, and
T prefixes of the same fixed depth b. The anchor is uniform among the
least represented eligible labels in the original prefix. Each later
label is independent and uniform over all g labels, including the anchor.
Anchored swaps start from the original word. Successive swaps start from
the most recent word and mark. Both retain the same private queues.
This counts distinct scores across all prefixes. It does not model stopping.

Run from the project root with python -S scripts/anchor_price.py.
"""

from fractions import Fraction
from functools import lru_cache
from math import comb


TURNS = (1, 2, 3, 4, 8, 16, 32, 64, 128, None)


def distinct_counts(g, draws):
    """Count ordered draw sequences by the number of distinct labels used."""
    if type(g) is not int or g < 1 or type(draws) is not int or draws < 0:
        raise ValueError("expected a positive label count and nonnegative draws")
    counts = [1] + [0] * g
    for step in range(1, draws + 1):
        # Either repeat one of d labels or add a previously unseen label.
        for d in range(min(step, g), 0, -1):
            counts[d] = d * counts[d] + (g - d + 1) * counts[d - 1]
        counts[0] = 0
    return tuple(counts)


@lru_cache(maxsize=8)
def _minimum_totals(g, s, b, residual):
    """Sum the minimum of i specified counts over all b-subsets, 1 <= i <= g.

    For a threshold k write P(z) = sum_{j=k}^s C(s,j) z^j. The number
    of subsets in which all i counts reach k is the coefficient of z^b in
    P(z)^i (1+z)^(n-is). The final factor includes *all* residual items.
    Sum over k for the minimum. Accumulate integers until the final ratio.
    """
    n = g * s + residual
    if b == 0:
        return (0,) * (g + 1)
    if b == n:
        return (0,) + (s,) * g
    minima = [0] * (g + 1)
    minima[1] = s * comb(n - 1, b - 1)
    if g == 1:
        return tuple(minima)
    outside = {i: [comb(n - i * s, j) for j in range(b + 1)] for i in range(2, min(g, b) + 1)}
    for k in range(1, min(s, b // 2) + 1):
        # Store P^i shifted down by i*k and discard degrees above b.
        kernel = [comb(s, j) for j in range(k, min(s, b) + 1)]
        power = kernel
        for i in range(2, min(g, b // k) + 1):
            left = b - i * k
            size = 1 + min(left, i * (s - k))
            updated = [0] * size
            for u, coefficient in enumerate(power[:size]):
                for v in range(min(size - u, len(kernel))):
                    updated[u + v] += coefficient * kernel[v]
            power = updated
            rest = outside[i]
            minima[i] += sum(c * rest[left - u] for u, c in enumerate(power))
    return tuple(minima)


@lru_cache(maxsize=8)
def _extra_totals(g, s, b, residual):
    """Sum max(X_1,...,X_d) - min(X_1,...,X_g) over all b-subsets, for each d.

    The maximum of d counts reaches k when at least one count reaches k.
    Inclusion-exclusion over these d events reduces every maximum to
    minima over i specified labels. By exchangeability only i matters.
    """
    minima = _minimum_totals(g, s, b, residual)
    totals = [0]
    for d in range(1, g + 1):
        maximum = sum((-1) ** (i + 1) * comb(d, i) * minima[i] for i in range(1, d + 1))
        totals.append(maximum - minima[g])
    return tuple(totals)


@lru_cache(maxsize=8)
def _threshold_totals(g, s, b, residual):
    """Count (subset, k) pairs with exactly m labels reaching k, 0 < m < g.

    Each pair with m labels contributes C(m,i) to the total number of
    choices of i labels reaching k. That total is C(g,i) * minima[i].
    Binomial inversion recovers the counts for each m. Neither zero
    nor g labels reaching k can yield any additional items at level k.
    """
    minima = _minimum_totals(g, s, b, residual)
    moments = [comb(g, i) * minima[i] for i in range(g + 1)]
    return tuple(
        sum((-1) ** (i - m) * comb(i, m) * moments[i] for i in range(m, g + 1)) for m in range(1, g)
    )


def _validate(g, s, b, residual, turns):
    if (
        any(type(x) is not int for x in (g, s, b, residual))
        or min(g, s) < 1
        or residual < 0
        or not 0 <= b <= g * s + residual
    ):
        raise ValueError("invalid population or prefix")
    if turns is not None and (type(turns) is not int or turns < 1):
        raise ValueError("expected a positive prefix count or None")


def price(g=32, s=64, b=256, residual=0, turns=2):
    """Expected additional distinct items beyond b, as a Fraction.

    Only the anchor's queue can grow beyond its original prefix. Its
    longest use across all swaps is the largest original count among
    redrawn labels. Every other queue stays within its original prefix.
    Ties for the anchor have identical costs. Conditional on d distinct
    redrawn labels, their set is uniform and independent of the counts.
    turns=None gives the limit when every label has been drawn.
    """
    _validate(g, s, b, residual, turns)
    if turns == 1:
        return Fraction()
    totals = _extra_totals(g, s, b, residual)
    subsets = comb(g * s + residual, b)
    if turns is None:
        return Fraction(totals[g], subsets)
    counts = distinct_counts(g, turns - 1)
    numerator = sum(a * c for a, c in zip(totals, counts, strict=True))
    return Fraction(numerator, subsets * g ** (turns - 1))


def curve(g=32, s=64, b=256, residual=0, turns=TURNS):
    """Map each requested prefix count to its exact expected extra cost."""
    return {t: price(g, s, b, residual, t) for t in turns}


def successive_price(g=32, s=64, b=256, residual=0, turns=2):
    """Expected extra items when each exchange acts on the current word.

    Fix a queue position k reached by m labels, 0 < m < g. The mark
    always carries a minimum count below k. A label is unseen at k if
    it has never reached k. Track unseen marked and unmarked counts,
    summed over all redraw histories. For each unseen label exactly
    one of g choices makes it marked. An unseen unmarked label stays
    unmarked and unseen for g-1 choices. An unseen marked label can
    become unmarked and stay unseen only for the g-m-1 other low choices.

    Divide those counts by the number of histories to get expectations
    a and u. Put p=m/g and h=g-m-1. Then u' - h*a' = p*u >= 0, with
    u=h*a initially. Thus a' >= (1-p)*a. The next expected increment
    p*a is at least the anchored p*(1-p)^(t-1) after t prefixes. The
    costs coincide through prefix three. At four the gap is p^2*h/g.

    With turns=None all initially unseen labels eventually reach k.
    Each has probability at least m/g^2 of doing so within two draws
    by being marked first and then exchanging with a high label.
    """
    _validate(g, s, b, residual, turns)
    if turns == 1:
        return Fraction()
    histories = 1 if turns is None else g ** (turns - 1)
    numerator = 0
    for m, pairs in enumerate(_threshold_totals(g, s, b, residual), 1):
        if not pairs:
            continue
        missing = g - m
        added = missing * histories
        if turns is not None:
            marked, unmarked = 1, missing - 1
            for _ in range(turns - 1):
                marked, unmarked = (
                    marked + unmarked,
                    marked * (missing - 1) + unmarked * (g - 1),
                )
            added -= marked + unmarked
        numerator += pairs * added
    return Fraction(numerator, comb(g * s + residual, b) * histories)


def successive_curve(g=32, s=64, b=256, residual=0, turns=TURNS):
    """Map each requested prefix count to exact successive-exchange extras."""
    return {t: successive_price(g, s, b, residual, t) for t in turns}


def main():
    print("One model, 32 labels of 64, fixed 256-item prefixes, no residual items")
    print("Expected additional items and total distinct items across all prefixes")
    print("Prefixes     Anchor extra   Successive extra     Anchor total   Successive total")
    successive = successive_curve()
    for t, extra in curve().items():
        label = "limit" if t is None else str(t)
        other = successive[t]
        print(
            f"{label:>8} {float(extra):16.9f} {float(other):18.9f}"
            f" {float(256 + extra):16.9f} {float(256 + other):18.9f}"
        )


if __name__ == "__main__":
    main()
