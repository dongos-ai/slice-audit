import unittest
from itertools import combinations
from math import comb
from fractions import Fraction
from collections import defaultdict
from src.bounds import small_tail, decision, RISK_DEN, BLOCK, SHIP, MORE


def exact_paths(n, f, bad, looks, groups):
    # A separate probability calculation. Stop paths once, including early passes.
    active = {0: Fraction(1)}
    outcomes = {BLOCK: Fraction(), SHIP: Fraction()}
    m = 0
    for nxt in (*looks, n):
        carry = defaultdict(Fraction)
        for x, p in active.items():
            for k in range(nxt - m + 1):
                if k > f - x or nxt - m - k > n - m - f + x:
                    continue
                q = Fraction(
                    comb(f - x, k) * comb(n - m - f + x, nxt - m - k), comb(n - m, nxt - m)
                )
                action = decision(n, bad, nxt, x + k, groups, looks)
                if action == MORE:
                    carry[x + k] += p * q
                else:
                    outcomes[action] += p * q
        active = carry
        m = nxt
    assert sum(outcomes.values()) == 1 and not active
    return outcomes


class BoundsTests(unittest.TestCase):
    def test_integer_tails_against_enumeration(self):
        for n in range(1, 11):
            for f in range(n + 1):
                sets = list(combinations(range(n), f))
                for m in range(n + 1):
                    counts = [sum(j < m for j in ids) for ids in sets]
                    for x in range(m + 1):
                        for den in (2, 40):
                            self.assertEqual(
                                small_tail(n, f, m, x, True, den),
                                den * sum(c >= x for c in counts) <= len(counts),
                            )
                            self.assertEqual(
                                small_tail(n, f, m, x, False, den),
                                den * sum(c <= x for c in counts) <= len(counts),
                            )

    def test_any_look_error_by_exact_path_count(self):
        # All true numbers, all thresholds, all paths compressed by their hit count.
        nonzero = False
        for bad in range(1, 31):
            for f in range(31):
                out = exact_paths(30, f, bad, (6, 12, 18, 24), 3)
                err = out[SHIP] if f >= bad else out[BLOCK]
                cap = Fraction(1, RISK_DEN * (1 if f >= bad else 3))
                self.assertLessEqual(err, cap)
                nonzero |= err > 0
        self.assertTrue(nonzero)

    def test_complete_and_degenerate(self):
        self.assertEqual(decision(0, 0, 0, 0, 8), BLOCK)
        self.assertEqual(decision(0, 1, 0, 0, 8), SHIP)
        self.assertEqual(decision(100, 7, 100, 6, 2), SHIP)
        self.assertEqual(decision(100, 7, 100, 7, 2), BLOCK)
        self.assertRaises(ValueError, decision, 1, 1, 2, 1, 1)
