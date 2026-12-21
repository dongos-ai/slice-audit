"""Exact arithmetic independent of early stopping on the archive."""

from fractions import Fraction
from itertools import combinations
from math import comb
import unittest

from scripts.least_bound import enumerate_small, expected_minimum, price


class LeastBound(unittest.TestCase):
    def test_tiny_uniformity(self):
        self.assertEqual(enumerate_small(2,2,2,0),Fraction(1,3))
        for config in ((2,2,2,1),(3,1,2,0),(2,1,1,3),(1,2,3,1),(3,2,4,0)):
            with self.subTest(config=config):
                spent=enumerate_small(*config)
                self.assertLessEqual(spent,config[2]-price(*config)["fresh"])

    def test_minimum_tail_counts_all_subsets(self):
        for g,s,r in ((1,2,1),(3,2,2),(2,4,1)):
            n=g*s+r
            for b in range(n+1):
                count=sum(min(sum(i//s==j for i in row) for j in range(g)) for row in combinations(range(n),b))
                self.assertEqual(expected_minimum(g,s,b,r),Fraction(count,comb(n,b)))

    def test_invalid_design(self):
        for args in ((2,1,3,0),(0,5,0,0),(2,1,0,-1),(4,2,-1,1)):
            with self.assertRaises(ValueError):
                price(*args)
        with self.assertRaises(ValueError):
            enumerate_small(4,4,3,0)
