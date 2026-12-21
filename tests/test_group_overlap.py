import unittest
from fractions import Fraction
from itertools import combinations

from scripts.group_overlap import overlap


class GroupOverlap(unittest.TestCase):
    def test_all_pairs_of_fixed_prefixes(self):
        for labels in ((0, 0, 0, 1, 1, 1), (0, 1, 0, 2, 0), (0, 1, 2, 3), (0, 0)):
            sizes = tuple(labels.count(g) for g in sorted(set(labels)))
            n = len(labels)
            for d in range(n + 1):
                for e in range(n + 1):
                    total = 0
                    pairs = 0
                    for x in combinations(labels, d):
                        for y in combinations(labels, e):
                            total += sum(min(x.count(g), y.count(g)) for g in set(labels))
                            pairs += 1
                    self.assertEqual(overlap(sizes, d, e), Fraction(total, pairs))

    def test_extreme_calibrations(self):
        self.assertEqual(overlap([2048], 256, 256), 256)
        self.assertEqual(overlap([1] * 2048, 256, 256), 32)
        self.assertTrue(32 < overlap([64] * 32, 256, 256) < 256)

    def test_invalid_partition_and_prefix(self):
        for values in (
            ([], 0, 0),
            ([0], 0, 0),
            ([2], -1, 1),
            ([1], 0, 2),
            ([True], 1, 1),
            ([7], True, 5),
        ):
            with self.assertRaises(ValueError):
                overlap(*values)
