"""Enumerate subsets and prior reports without using the polynomial calculation."""

from fractions import Fraction
from itertools import combinations, product
from math import ceil, comb
import unittest

from scripts import anchor_floor
from scripts.anchor_integer import curve, pointwise, price, threshold_totals


def subsets(g, s, b, residual):
    for sample in combinations(range(g * s + residual), b):
        yield tuple(sum(q // s == j for q in sample) for j in range(g))


def direct(counts, high):
    """Try every possible smallest eligible union count, including zero."""
    return min(
        max(high - level, sum(max(0, level - x) for x in counts)) for level in range(high + 1)
    )


def enumerate_price(g, s, b, residual, turns):
    histories = [tuple(range(g))] if turns is None else list(product(range(g), repeat=turns - 1))
    total = 0
    for x in subsets(g, s, b, residual):
        for past in histories:
            high = max(x[j] for j in past)
            total += direct(x, high)
    return Fraction(total, len(histories) * comb(g * s + residual, b))


class IntegerFloor(unittest.TestCase):
    def test_pointwise_rank_inequalities_before_averaging(self):
        for x in product(range(4), repeat=4):
            for high in range(4):
                candidates = [0]
                for k in range(1, len(x) + 1):
                    gap = k * high - sum(sorted(x)[:k])
                    candidates.append(ceil(Fraction(gap, k + 1)))
                self.assertEqual(pointwise(x, high), max(candidates))
                self.assertEqual(pointwise(x, high), direct(x, high))

    def test_every_threshold_with_nonempty_low_and_residual_groups(self):
        for g, s, r in ((1, 3, 2), (2, 4, 3), (3, 3, 2), (4, 1, 1), (4, 2, 1)):
            for b in range(g * s + r + 1):
                counts = [0] * (g - 1)
                for x in subsets(g, s, b, r):
                    for h in range(1, s + 1):
                        high = sum(a >= h for a in x)
                        if 0 < high < g:
                            counts[high - 1] += direct(x, h) - direct(x, h - 1)
                with self.subTest(groups=g, size=s, depth=b, residual=r):
                    self.assertEqual(threshold_totals(g, s, b, r), tuple(counts))

    def test_exhaustive_prior_marks_and_expected_bounds(self):
        for g, s, r in ((1, 2, 1), (2, 2, 2), (3, 2, 1), (4, 1, 2)):
            for b in range(g * s + r + 1):
                self.assertEqual(price(g, s, b, r, 1), 0)
                for t in (2, 3, 4, None):
                    with self.subTest(groups=g, size=s, depth=b, residual=r, turns=t):
                        value = price(g, s, b, r, t)
                        self.assertEqual(value, enumerate_price(g, s, b, r, t))
                        earlier = anchor_floor.bounds(g, s, b, r, t)
                        self.assertGreaterEqual(value, earlier["ranked"])
                        self.assertLessEqual(value, earlier["upper"])

    def test_six_items_first_change_can_win_but_integer_limit_is_sharp(self):
        # Twelve subsets have counts (2,1,1) up to permutation. The other
        # three have (2,2,0). Either can force one extra purchase at most.
        self.assertEqual(threshold_totals(3, 2, 4), (12, 3))
        values = curve(3, 2, 4, turns=(1, 2, 3, None))
        self.assertEqual(values, {1: 0, 2: Fraction(2, 5), 3: Fraction(28, 45), None: 1})
        self.assertLess(values[3], anchor_floor.bounds(3, 2, 4, turns=3)["geometric"])
        self.assertGreater(values[None], anchor_floor.bounds(3, 2, 4, turns=None)["ranked"])
        self.assertEqual(4 + values[None], 5)

    def test_invalid_inputs_fail_even_after_cache_hits(self):
        threshold_totals(1, 1, 1, 0)
        for args in ((True, 1, 1, 0), (2, 0, 0, 0), (2, 1, 4, 1), (2, 1, 0, -1)):
            with self.assertRaises(ValueError):
                threshold_totals(*args)
        for turns in (0, True, -1, 1.5):
            with self.assertRaises(ValueError):
                price(3, 2, 4, turns=turns)
        for x, high in (((), 0), ((False, 1), 1), ((-1,), 0), ((0,), True), ((1,), -1)):
            with self.assertRaises(ValueError):
                pointwise(x, high)


if __name__ == "__main__":
    unittest.main()
