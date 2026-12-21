"""Bounds on expected extra items when the minimum count can vary.

Fix one uncached model and T prespecified prefixes of b items. Conditional
on previous marks, the current order is uniform. Given the current word
and previous marks, the mark is uniform among minimizing eligible labels.
Thus the marks are iid uniform. No other purchases or disclosures enter.

Run python -S scripts/anchor_floor.py, optionally with --exact.
"""

import argparse
from fractions import Fraction
from math import comb

if __package__:
    from . import anchor_price as anchor
else:
    import anchor_price as anchor


def smallest(g, s, b, residual=0):
    """Entry k is the expected sum of the k smallest eligible counts.

    For each (subset, threshold) pair let m be the number reaching the
    threshold. Exactly max(0, m-g+k) of the k smallest counts reach it.
    The first cumulative sum below counts pairs reaching rank k from
    the bottom. The second sums those counts for ranks 1 through k.
    """
    anchor._validate(g, s, b, residual, 1)
    partial = anchor._threshold_totals(g, s, b, residual)
    all_high = anchor._minimum_totals(g, s, b, residual)[g]
    subsets = comb(g * s + residual, b)
    rank = total = 0
    values = [Fraction()]
    for pairs in reversed((*partial, all_high)):
        rank += pairs
        total += rank
        values.append(Fraction(total, subsets))
    return tuple(values)


def _ordered(sums, high):
    """Best ordered-count floor and its smallest maximizing index."""
    floors = [(k * high - sums[k]) / (k + 1) for k in range(1, len(sums))]
    value = max(floors)
    return value, floors.index(value) + 1


def _ranked(sums, draws):
    """Optimize k separately at each possible maximum rank of earlier marks.

    Sort the final counts increasingly, breaking ties by eligible label ID.
    Given that final word the ranks of the earlier marks are iid uniform.
    Their largest rank R is thus independent of the word. For R=i, H is
    the ith order statistic. The smallest-k sums retain their original
    distribution. There are i^draws - (i-1)^draws histories of rank i.
    """
    g = len(sums) - 1
    total = Fraction()
    previous = 0
    for i in range(1, g + 1):
        count = i**draws
        floor, _ = _ordered(sums, sums[i] - sums[i - 1])
        total += (count - previous) * floor
        previous = count
    return total / g**draws


def bounds(g=32, s=64, b=256, residual=0, turns=2):
    """Return three floors and the feasible anchor price, all beyond b.

    Let D be union size minus b, U the per-group distinct purchases,
    L the least eligible U, and x the final counts. Each earlier mark j
    had count at most L when marked, so D >= x[j] - L. For the groups
    with the k smallest final counts, k*L <= sum(x_small) + D because
    U dominates x and all excess purchases together sum to D.

    Write H for the largest final count among the earlier marks. Then
    (k+1)*D >= k*H - sum(x_small). The final word is uniform given
    those marks. Hence E[H] is exactly anchor price plus E[min x].
    The field k maximizes the ordered bound using a single k throughout.
    The ranked bound instead maximizes conditional on the largest rank
    among earlier marks. In the limit this is always the top rank.

    Alternatively compare the original mark's count at the first different
    report before the last prefix, or at the last prefix if none differed.
    At a different mark its mean is (g*mu - E[min x])/(g-1) by symmetry.
    The fallback has mean mu. Subtract the initial minimum only after
    averaging, since future marks can depend on earlier hidden counts.

    turns=None takes limits in these inequalities. The upper bound is a
    feasible construction and need not be optimal for changing minima.
    """
    upper = anchor.price(g, s, b, residual, turns)
    if turns == 1:
        zero = Fraction()
        return dict(lower=zero, upper=upper, geometric=zero, ordered=zero, ranked=zero, k=0)

    sums = smallest(g, s, b, residual)
    high = upper + sums[1]
    ordered, k = _ordered(sums, high)
    ranked = ordered if turns is None else _ranked(sums, turns - 1)

    geometric = Fraction()
    if g > 1:
        fallback = Fraction() if turns is None else Fraction(1, g ** (turns - 2))
        mu = Fraction(b * s, g * s + residual)
        geometric = (g - fallback) * (mu - sums[1]) / (g - 1)

    return dict(
        lower=max(geometric, ordered, ranked),
        upper=upper,
        geometric=geometric,
        ordered=ordered,
        ranked=ranked,
        k=k,
    )


def curve(g=32, s=64, b=256, residual=0, turns=anchor.TURNS):
    """Map horizons to exact certificates for the three lower bounds."""
    return {t: bounds(g, s, b, residual, t) for t in turns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", action="store_true", help="print full rational numbers")
    args = parser.parse_args()

    def display(x):
        return str(x) if args.exact else f"{float(x):.9f}"

    print("Expected extra items beyond 256, one model, 32 groups of 64")
    print("Prefixes   First change   k      Ordered       Ranked     Best lower   Anchor upper")
    for t, row in curve().items():
        label = "limit" if t is None else str(t)
        k = row["k"] or "-"
        print(
            f"{label:>8} {display(row['geometric']):>14} {k:>3}"
            f" {display(row['ordered']):>12} {display(row['ranked']):>12}"
            f" {display(row['lower']):>14}"
            f" {display(row['upper']):>14}"
        )


if __name__ == "__main__":
    main()
