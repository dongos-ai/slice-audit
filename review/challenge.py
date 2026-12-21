"""Exact counterexample for pilot selection and owner exercise. Standard library only."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb
from random import Random


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def counterexample():
    # All 80 answers were correct before the update. Three new errors exceed
    # the 3 percentage point limit. Each triple of positions is equally likely.
    n, bad, first, second = 80, 3, 56, 73
    total = comb(n, bad)
    early = late = both = 0
    for errors in combinations(range(n), bad):
        a = sum(i < first for i in errors) == 0
        b = sum(i < second for i in errors) <= 1
        early += a
        late += b
        both += a and b
    # Separate closed forms check that the permutation counter did the
    # right thing at the look boundaries.
    require(early == comb(24, 3), "early count changed")
    require(late == comb(7, 3) + 73 * comb(7, 2), "late count changed")
    require(both == comb(7, 3) + 17 * comb(7, 2), "intersection changed")
    selected = early + late - both
    coin = Fraction(early + late, 2 * total)
    require(max(early, late) * 40 <= total < selected * 40, "selection should fail")
    for name, count in (("Early alone", early), ("Late alone", late), ("Try both", selected)):
        print(f"{name:<13} {count:>5} / {total} false clears = {count / total:.3%}")
    print(f"Independent fair coin chooses one look = {float(coin):.3%}")
    print("The separate 2.5% limits do not cover trying both tests on the same task.")


def tiny_judge(n, bad, first, second, weights, den):
    """All bit strings, all cut pairs and every possible number of errors."""
    # The two observations are cumulative, using the same item order.
    counts = [Counter() for _ in range(n + 1)]
    for bits in product((0, 1), repeat=n):
        counts[sum(bits)][sum(bits[:first]), sum(bits[:second])] += 1
    plans = []
    for c, d in product(range(-1, min(first + 1, bad)), range(-1, min(second + 1, bad))):
        worst = expected = Fraction(0)
        for failures, hist in enumerate(counts):
            calls = wrong = 0
            for (x, y), freq in hist.items():
                if x <= c or x >= bad:
                    stop, clear = first, x <= c
                elif y <= d or y >= bad:
                    stop, clear = second, y <= d
                else:
                    stop, clear = n, failures < bad
                calls += freq * stop
                wrong += freq * int(clear and failures >= bad)
            size = comb(n, failures)
            expected += weights[failures] * Fraction(calls, size)
            worst = max(worst, Fraction(wrong, size))
        if den * worst <= 1:
            plans.append((expected, worst, c, d))
    return min(plans)[2:]


def cases(seed):
    rng = Random(seed)
    # Very small tasks make full enumeration possible. Less stringent budgets
    # exercise both exits, including exact threshold equalities.
    for n in range(4, 11):
        for _ in range(10):
            first, second = sorted(rng.sample(range(1, n), 2))
            bad = rng.randint(1, n)
            weights = [rng.randint(0, 4) for _ in range(n + 1)]
            weights[rng.randrange(n + 1)] += 1
            den = rng.choice((2, 3, 5, 10, 40))
            args = (n, bad, first, second, tuple(weights), den)
            yield args, tiny_judge(*args)

    # One-error boundary. At 390/400 the chance of missing the only
    # error is exactly 1/40. At 389/400 that first exit becomes invalid.
    for first, expected in [(390, (0, -1)), (389, (-1, 0))]:
        yield (400, 1, first, 395, (1, 1) + (0,) * 399, 40), expected
    # A prior supported on zero through five errors. To stop everyone
    # at 1,500 requires c >= 5. At the 20-error boundary, missing at least
    # 15 of them is bounded by C(20,15)*(1/4)^15, below 1/40.
    yield (2000, 20, 1500, 1920, (1,) * 6 + (0,) * 1995, 40), (5, -1)


def check(solve, seed):
    for index, (args, expected) in enumerate(cases(seed), start=1):
        result = solve(*args)
        tag = f"case {index}, seed {seed}"
        require(
            isinstance(result, tuple) and len(result) == 2 and all(type(x) is int for x in result),
            f"{tag} needs two integer cutoffs",
        )
        require(result == expected, f"{tag} expected {expected}, got {result}")
    print(f"Owner implementation passed {index} cases with seed {seed}.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run your own implementation")
    parser.add_argument("--seed", type=int, default=24001)
    args = parser.parse_args()
    if not args.check:
        counterexample()
        return
    from owner import choose_cuts

    try:
        check(choose_cuts, args.seed)
    except NotImplementedError:
        parser.error("The independent exercise is blank. Implement review/owner.py first.")


if __name__ == "__main__":
    main()
