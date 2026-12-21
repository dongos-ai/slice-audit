"""Independent subset counts and two real adaptive audit transcripts."""

from fractions import Fraction
from itertools import combinations
from math import comb
import unittest

import numpy as np

from scripts import eleven_bits as witness
from src.difference import audit_pair


class MessageTests(unittest.TestCase):
    def test_every_subset_of_small_circles(self):
        # No marked root or compositions. Walk directly from every possible
        # start, stopping at the first seen item. Include wraparound and ties.
        for n in range(1, 10):
            for size in range(1, n + 1):
                maxima = []
                for subset in combinations(range(n), size):
                    runs = [
                        next(j for j in range(n) if (start + j) % n in subset) for start in range(n)
                    ]
                    maxima.append(max(runs))
                    self.assertEqual(
                        witness.longest_gap_start(reversed(subset), n), runs.index(max(runs))
                    )
                for k in range(1, n + 2):
                    exact = Fraction(sum(length >= k for length in maxima), len(maxima))
                    self.assertEqual(witness.gap_tail(n, size, k), exact, (n, size, k))

    def test_integer_wealth_and_exact_budget_comparison(self):
        self.assertEqual(
            witness.zero_path(),
            [
                (64, 59, 1752599290845),
                (128, 181, 7601094079480),
                (192, 230, 51994222560527),
                (256, 230, 380975253248825),
            ],
        )
        p = witness.gap_tail(2048, 256, 62)
        self.assertGreater(p, Fraction(1, 40))
        self.assertEqual(float(p), 0.05728261194887488)

    def test_menu_intersections_and_bonferroni_bound(self):
        entries = [witness.menu_error_ids(m) for m in range(128)]
        for entry in entries:
            self.assertEqual(len(entry), 62)
            self.assertTrue(entry <= set(range(2048)))
        self.assertEqual(max(len(a & b) for a, b in combinations(entries, 2)), 4)
        # Count by placing an error set into the unsampled complement.
        one = Fraction(comb(1792, 62), comb(2048, 62))
        both = Fraction(comb(1792, 120), comb(2048, 120))
        seven, six = witness.menu_bounds(256)
        self.assertEqual((seven, six), (128 * one - 8128 * both, 64 * one))
        self.assertLess(six, Fraction(1, 40))
        self.assertGreater(seven, Fraction(1, 40))
        self.assertEqual(witness.menu_message([]), 0)
        self.assertEqual(witness.menu_message(range(2048)), 0)

    def test_fixed_integer_selects_the_whole_second_model(self):
        cases = [
            (16, witness.longest_gap_start, witness.error_ids, 2040),
            (26, witness.menu_message, witness.menu_error_ids, 92),
        ]
        for seed, encode, decode, expected in cases:
            seen = []

            def first(ids):
                seen.extend(map(int, ids))
                return np.ones((2, len(ids)), dtype=bool)

            verdict = audit_pair([2048], first, seed, den=80)
            self.assertEqual(
                (verdict.outcome, verdict.calls, verdict.reason), ("ship", 256, "wealth")
            )
            message = encode(seen)
            self.assertEqual(message, expected)
            # Materialize every answer from only the integer before any
            # second query. The 2040 example crosses ID 2047 and wraps to 0.
            errors = decode(message)
            answers = np.ones((2, 2048), dtype=bool)
            answers[1, list(errors)] = False
            answers.flags.writeable = False
            self.assertEqual(int(answers[0].sum() - answers[1].sum()), 62)
            self.assertTrue(errors.isdisjoint(seen))
            reused = audit_pair([2048], lambda ids: answers[:, ids], seed, den=80)
            self.assertEqual(reused, verdict)
        self.assertEqual(witness.error_ids(2040), {*range(2040, 2048), *range(54)})

    def test_invalid_or_extra_message_rejected(self):
        for decode, limit in ((witness.error_ids, 2048), (witness.menu_error_ids, 128)):
            for value in (-1, True, (0, 1), limit):
                with self.assertRaises(ValueError):
                    decode(value)
