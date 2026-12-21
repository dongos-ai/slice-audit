"""Concrete opposite completions of a real RecordSession transcript."""

import unittest

from scripts.censored_witness import witness


class CensoredWitness(unittest.TestCase):
    def test_initial_rejection_free_task_and_partial_final_batches(self):
        # Four tasks, thresholds [2, 1, 3, 0]. The first offer costs eleven
        # initial answers and two misses on task 0. The next costs eleven
        # more to establish new thresholds on an approved offer.
        sizes = (2, 5, 3, 1)
        models = ("start", "reject", "approve")
        hits = [bytes([1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0]), bytes(11), b"\1" * 11]
        rows = [(13, (2, 1, 3, 0), (2, 0, 0, 0), 0), (11, sizes, sizes, None)]
        plans = {
            "logger": (0, 1, 2, 3),
            "free": (3, 0, 1, 2),
            "later": (3, 1, 2, 0),
            "first": (2, 0, 3, 1),
        }
        result = witness(sizes, plans["logger"], 2, models, hits, rows, plans)
        self.assertEqual(result["logger"], [24, 24, 0])
        self.assertEqual(result["free"], [24, 24, 0])
        # Fail on task 1 for five or pass there and fail on task 2 for four.
        # Passing both on the final bit buys the short tails on both tasks.
        self.assertEqual(result["later"], [26, 32, 1])
        self.assertEqual(result["first"], [24, 27, 1])
        self.assertEqual(hits[1], bytes(11))
        # Preserve the bill and blocker but forge the initial thresholds.
        tampered = [(13, sizes, (2, 0, 0, 0), 0), rows[1]]
        with self.assertRaisesRegex(ValueError, "partial log"):
            witness(sizes, plans["logger"], 2, models, hits, tampered, plans)
