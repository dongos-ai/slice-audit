"""Exhaust actual permutations, private queues, tie coins and redraws."""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial
import unittest

from scripts.anchor_price import curve, distinct_counts, price, successive_curve, successive_price
from scripts.least_bound import expected_minimum


def enumerate_queues(g, s, b, residual, turns, *, successive=False):
    """Build every swapped prefix from scratch and count the union of IDs."""
    if successive and turns is None:
        raise ValueError("one pass over all labels only gives the anchored limit")
    n = g * s + residual
    total = Fraction()
    redraws = [tuple(range(g))] if turns is None else list(product(range(g), repeat=turns - 1))
    for order in permutations(range(n)):
        word = [min(item // s, g) for item in order]
        counts = [word[:b].count(j) for j in range(g)]
        tied = [j for j in range(g) if counts[j] == min(counts)]
        queues = [[item for item in order if min(item // s, g) == j] for j in range(g + 1)]
        subtotal = 0
        for anchor in tied:
            for draws in redraws:
                seen = set(order[:b])
                current, mark = word[:b], anchor
                for target in draws:
                    swap = {target: mark, mark: target}
                    after = [swap.get(j, j) for j in current]
                    private = [iter(q) for q in queues]
                    seen.update(next(private[j]) for j in after)
                    if successive:
                        current, mark = after, target
                subtotal += len(seen) - b
        total += Fraction(subtotal, len(tied))
    return total / (factorial(n) * len(redraws))


class AnchorPrice(unittest.TestCase):
    def test_every_order_mark_and_redraw(self):
        for g, s, b, r in ((2, 2, 2, 1), (3, 2, 2, 0), (3, 1, 2, 2), (1, 2, 2, 1)):
            for t in (1, 2, 3, 4, None):
                with self.subTest(g=g, s=s, b=b, residual=r, turns=t):
                    self.assertEqual(price(g, s, b, r, t), enumerate_queues(g, s, b, r, t))
                    if t is not None:
                        self.assertEqual(
                            successive_price(g, s, b, r, t),
                            enumerate_queues(g, s, b, r, t, successive=True),
                        )

    def test_first_strict_difference(self):
        four = successive_price(3, 2, 4, turns=4)
        self.assertEqual(4 + four, Fraction(224, 45))
        self.assertEqual(four, enumerate_queues(3, 2, 4, 0, 4, successive=True))
        self.assertGreater(four, price(3, 2, 4, turns=4))

    def test_sequence_multiplicities(self):
        for g in range(1, 5):
            for draws in range(6):
                observed = [0] * (g + 1)
                for row in product(range(g), repeat=draws):
                    observed[len(set(row))] += 1
                self.assertEqual(distinct_counts(g, draws), tuple(observed))

    def test_two_prefix_identity_and_all_label_limit(self):
        for g, s, r in ((3, 2, 1), (2, 4, 0), (4, 1, 3), (1, 2, 2)):
            n = g * s + r
            for b in range(n + 1):
                span = fill = fourth = 0
                for row in combinations(range(n), b):
                    x = [sum(item // s == j for item in row) for j in range(g)]
                    span += max(x) - min(x)
                    fill += g * max(x) - sum(x)
                    for k in range(1, s + 1):
                        m = sum(count >= k for count in x)
                        if 0 < m < g:
                            fourth += m * m * (g - m - 1)
                costs = curve(g, s, b, r)
                successive = successive_curve(g, s, b, r)
                self.assertEqual(costs[1], 0)
                self.assertEqual(costs[2], Fraction(s * b, n) - expected_minimum(g, s, b, r))
                self.assertEqual(costs[None], Fraction(span, comb(n, b)))
                self.assertEqual(list(costs.values()), sorted(costs.values()))
                for t in (1, 2, 3):
                    self.assertEqual(successive[t], costs[t])
                self.assertEqual(successive[4] - costs[4], Fraction(fourth, g**3 * comb(n, b)))
                for t in costs:
                    self.assertGreaterEqual(successive[t], costs[t])
                self.assertEqual(successive[None], Fraction(fill, comb(n, b)))
                self.assertEqual(list(successive.values()), sorted(successive.values()))

    def test_repeated_draws_do_not_accumulate_new_queues(self):
        # Two labels with one item each. The extra item appears once the
        # originally represented label is drawn, then stays in the cache.
        for turns in (1, 2, 3, 4, 128):
            self.assertEqual(price(2, 1, 1, 0, turns), 1 - Fraction(1, 2 ** (turns - 1)))
        self.assertEqual(price(2, 1, 1, turns=None), 1)

    def test_invalid_design(self):
        for args in (
            (0, 2, 0),
            (2, 0, 0),
            (1, 2, -1),
            (1, 2, 4, 1),
            (2, 1, 0, -1),
            (2, 1, 1, 0, 0),
            (2, 1, 1, 0, True),
            (2, 1, 1.0),
        ):
            for method in (price, successive_price):
                with self.subTest(args=args, method=method), self.assertRaises(ValueError):
                    method(*args)
        with self.assertRaises(ValueError):
            distinct_counts(2, -1)
