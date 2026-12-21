"""Exact price of a least-group report for two prespecified fixed prefixes.

Pure Python. Exhaustive checking uses a separate small example with residuals.
No early-stop bills enter the expectation.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations
from math import comb, factorial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.five_bits import DEPTH, GROUPS, WIDTH, bound, minimum_tail
from scripts.group_overlap import overlap


def expected_minimum(g, s, b, residual=0):
    """Condition on how many residual items occur in the prefix."""
    n = g * s + residual
    if min(g, s) < 1 or residual < 0 or not 0 <= b <= n:
        raise ValueError("invalid population or prefix")
    answer = Fraction()
    for r in range(max(0, b - g*s), min(b, residual)+1):
        p = Fraction(comb(residual,r)*comb(g*s,b-r),comb(n,b))
        answer += p * sum(minimum_tail(g, s, b-r, i) for i in range(1, (b-r)//g + 1))
    return answer


def price(g=GROUPS, s=WIDTH, b=DEPTH, residual=0):
    m = expected_minimum(g, s, b, residual)
    n = g*s + residual
    sizes = [s]*g + ([residual] if residual else [])
    return dict(minimum=m, exchange=b - Fraction(s*b,n) + m,
                words=overlap(sizes,b,b), fresh=Fraction(b*b,n))


def enumerate_small(g=2, s=2, b=2, residual=1):
    """Exhaust words, hidden queues and all consecutive pairs of marked indices.

    Check exact mass at every output permutation separately after every
    public first mark. Use no sampling, NumPy or audit implementation.
    """
    n = g*s + residual
    if n > 8:
        raise ValueError("enumerate only small examples")
    offered = price(g,s,b,residual)
    conditional = defaultdict(Counter)
    spent = Fraction()
    for order in permutations(range(n)):
        labels = tuple(min(x//s,g) for x in order)
        counts = [labels[:b].count(j) for j in range(g)]
        tied = [j for j,num in enumerate(counts) if num == min(counts)]
        by_label = [[i for i in order if min(i//s,g)==j] for j in range(g+1)]
        for old in tied:
            for new in range(g):
                p = Fraction(1, factorial(n) * len(tied) * g)
                switch = {old:new, new:old}
                queues = [iter(items) for items in by_label]
                after = tuple(next(queues[switch.get(x,x)]) for x in labels)
                bought = len(set(after[:b]) - set(order[:b]))
                if bought != counts[new]-counts[old]:
                    raise ArithmeticError("non-nested group cost")
                conditional[old][after] += p
                spent += p * bought
    for old in range(g):
        if len(conditional[old])!=factorial(n) or set(conditional[old].values())!={Fraction(1,g*factorial(n))}:
            raise ArithmeticError("not uniform given the first mark")
    if offered["exchange"] != b-spent:
        raise ArithmeticError("pair bound not attained")
    return spent


def main():
    spent = enumerate_small()
    print(f"Five items, one residual. Every conditional permutation matched. Extra cost {spent}.")
    stats=price()
    print(f"Expected minimum {float(stats['minimum']):.9f}")
    print("Two fixed 256-item prefixes on one model, 32 groups of 64")
    for method in ("fresh", "words", "exchange"):
        hits = stats[method]
        print(f"{method:9} {float(hits):12.8f} reused   {float(DEPTH-hits):12.8f} additional")
    _, single, unsafe = bound()
    # Same lower-bound event as five_bits.bound. Given a random tie coin,
    # the selected group still has the minimum count with uniform positions.
    n, d, k = GROUPS*WIDTH, DEPTH, 62
    zero = comb(n-k,d)
    one = k * comb(n-k,d-1)
    safe_lower = (zero + single*one) / comb(n,d)
    if not (0 < safe_lower <= Fraction(1,80) < Fraction(1,40) < unsafe):
        raise ArithmeticError("constructed example or comparison changed")
    print(f"Unchanged order, randomized ties, false pass at least {float(unsafe):.9%}.")
    print(f"Exchange, false pass between {float(safe_lower):.9%} and {1/80:.2%}.")
    print("Only the second offer can err on this constructed menu.")


if __name__ == "__main__":
    main()
