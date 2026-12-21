"""Independent enumeration of final subsets, mark histories and tiny laws."""

from fractions import Fraction
from itertools import combinations, product
import unittest

from scripts import anchor_exception as six
from scripts.anchor_floor import bounds, curve, smallest


def enumerate_inputs(g, s, b, residual, turns):
    """Average the comparison statistics directly over all possible inputs."""
    n = g * s + residual
    samples = [
        tuple(sum(item // s == j for item in subset) for j in range(g))
        for subset in combinations(range(n), b)
    ]
    ordered = tuple(
        Fraction(sum(sum(sorted(x)[:k]) for x in samples), len(samples)) for k in range(g + 1)
    )
    # In the limit every name occurs and the first different mark is
    # uniform among other names. By symmetry any fixed ordering suffices.
    earlier = [tuple(range(g))] if turns is None else list(product(range(g), repeat=turns - 1))
    high = 0
    chosen = Fraction()
    by_rank = [[0] * g for _ in range(g)]
    for past in earlier:
        first = past[0]
        target = next((j for j in past if j != first), None)
        for x in samples:
            largest = max(x[j] for j in past)
            high += largest
            # Bin the actual histories by rank, including tied counts.
            # Sum each k's numerator before choosing a k for that bin.
            labels = sorted(range(g), key=x.__getitem__)
            rank = max(labels.index(j) for j in past)
            subtotal = 0
            for i, label in enumerate(labels):
                subtotal += x[label]
                by_rank[rank][i] += (i + 1) * largest - subtotal
            if target is None:
                chosen += x[first]
            elif x[target] == min(x):
                # Condition a uniform subset and uniform tie coin on this
                # specific report, whose unconditional probability is 1/g.
                chosen += Fraction(x[first] * g, x.count(min(x)))
    size = len(earlier) * len(samples)
    ranked = sum(max(Fraction(v, i + 2) for i, v in enumerate(row)) for row in by_rank)
    return ordered, Fraction(high, size), chosen / size, ranked / size


class AnchorFloor(unittest.TestCase):
    def test_enumerated_subsets_and_earlier_reports(self):
        for g, s, r in ((1, 2, 1), (2, 2, 2), (3, 2, 1), (4, 1, 0)):
            for b in range(g * s + r + 1):
                for t in (2, 3, 4, None):
                    with self.subTest(g=g, s=s, residual=r, b=b, turns=t):
                        ordered, high, chosen, ranked = enumerate_inputs(g, s, b, r, t)
                        self.assertEqual(smallest(g, s, b, r), ordered)
                        row = bounds(g, s, b, r, t)
                        self.assertEqual(row["upper"], high - ordered[1])
                        self.assertEqual(row["geometric"], chosen - ordered[1])
                        floors = {k: (k * high - ordered[k]) / (k + 1) for k in range(1, g + 1)}
                        self.assertEqual(row["k"], max(floors, key=floors.get))
                        self.assertEqual(row["ordered"], max(floors.values()))
                        self.assertEqual(row["ranked"], ranked)
                        self.assertGreaterEqual(ranked, row["ordered"])
                        if t is None:
                            self.assertEqual(ranked, row["ordered"])
                        self.assertEqual(row["lower"], max(ranked, row["geometric"]))
                        self.assertLessEqual(row["lower"], row["upper"])
                        if t == 2 or g <= 2:
                            self.assertEqual(row["lower"], row["upper"])

    def test_changing_minimum_and_known_optimum(self):
        three = bounds(3, 2, 4, turns=3)
        self.assertEqual(three["lower"], Fraction(32, 45))
        self.assertEqual(three["ordered"], Fraction(2, 5))
        self.assertEqual(three["ranked"], Fraction(59, 135))
        self.assertGreater(three["ranked"], three["ordered"])
        self.assertEqual(three["upper"], Fraction(4, 5))
        self.assertEqual(six.check(six.optimal(), 3)[0] - 4, three["lower"])
        for t in (2, 3, 4):
            law = six.common(t)
            self.assertGreaterEqual(six.check(law, t)[0] - 4, bounds(3, 2, 4, turns=t)["lower"])
            for path in law:
                bought = [max(x[j] for x, _ in path) for j in range(3)]
                extra = sum(bought) - 4
                final = path[-1][0]
                high = max(final[j] for _, j in path[:-1])
                self.assertGreaterEqual(extra, high - min(bought))
                for k in (1, 2, 3):
                    self.assertGreaterEqual((k + 1) * extra, k * high - sum(sorted(final)[:k]))

    def test_ordered_bound_can_improve_first_change(self):
        rows = curve(4, 1, 1)
        self.assertEqual(rows[1]["lower"], rows[1]["upper"])
        self.assertEqual(rows[1]["ranked"], 0)
        self.assertEqual(rows[1]["k"], 0)
        for t in (4, 8, 16, 32, 64, 128, None):
            self.assertEqual(rows[t]["k"], 3)
            self.assertGreater(rows[t]["ordered"], rows[t]["geometric"])
            self.assertIsInstance(rows[t]["lower"], Fraction)
        self.assertEqual(rows[None]["lower"], Fraction(3, 4))
        self.assertEqual(rows[None]["upper"], 1)

    def test_invalid_inputs(self):
        for args in ((0, 2, 0), (3, 2, 7), (3, 2, 1, -1), (3, 2, 1, 0, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bounds(*args)
