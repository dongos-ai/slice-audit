"""Expected reuse for two independently scheduled prefixes with common group orders.

This is an exact fixed-depth calculation, separate from the stopping-time
replays. Requires only the standard library. No sampled outcomes are used.
"""

from fractions import Fraction
from functools import lru_cache
from math import comb


def overlap(sizes, first, second):
    """E[sum_j min(X_j,Y_j)] for a fixed partition, without independence across j."""
    sizes = tuple(sizes)
    n = sum(sizes)
    if (
        not sizes
        or any(type(s) is not int or s <= 0 for s in sizes)
        or any(type(d) is not int or not 0 <= d <= n for d in (first, second))
    ):
        raise ValueError("expected positive group sizes and two valid prefix lengths")

    @lru_cache(maxsize=None)
    def tails(s, d):
        # Entry j counts d-subsets containing at least j+1 members of this group.
        count = comb(n, d)
        result = []
        for j in range(min(s, d)):
            count -= comb(s, j) * comb(n - s, d - j)
            result.append(count)
        return result

    products = 0
    for s in sizes:
        products += sum(a * b for a, b in zip(tails(s, first), tails(s, second)))
    return Fraction(products, comb(n, first) * comb(n, second))


def main():
    n, d = 2048, 256
    print(f"Two fixed prefixes of {d} on a common model with {n} questions")
    print("Groups       Expected hits       Expected distinct scores")
    for g in (1, 8, 32, 128, 512, n):
        x = overlap([n // g] * g, d, d)
        print(f"{g:6d}{float(x):20.6f}{float(2 * d - x):31.6f}")
    assert overlap([n], d, d) == d
    assert overlap([1] * n, d, d) == Fraction(d * d, n)


if __name__ == "__main__":
    main()
