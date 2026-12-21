"""Exact sample counts, scheduling witnesses and production differentials."""

from importlib.util import find_spec
from itertools import combinations
from math import comb
from random import Random
import unittest

from scripts.fixed_replay import _critical, fixed


def spans(*sizes):
    start = 0
    rows = []
    for n in sizes:
        rows.append(list(range(start, start + n)))
        start += n
    return tuple(rows)


class Tail(unittest.TestCase):
    def test_every_tiny_subset_in_both_extreme_populations(self):
        for n in range(1, 9):
            for m in range(n + 1):
                samples = list(combinations(range(n), m))
                for k in range(n + 1):
                    marks = [sum(i < k for i in sample) for sample in samples]
                    for den in (2, 3, 7, 240, 1920):
                        cutoff = _critical(n, k, m, den)
                        for x in range(m + 2):
                            tail = sum(y >= x for y in marks)
                            self.assertEqual(x >= cutoff, den * tail <= len(samples))

    def test_inclusive_cutoff_at_exact_equality(self):
        self.assertEqual(_critical(240, 1, 1, 240), 1)
        self.assertEqual(_critical(240, 1, 1, 241), 2)


class Schedule(unittest.TestCase):
    def test_first_blocker_and_full_charge_in_a_mixed_round(self):
        # The first task blocks by inference, the second by raw count.
        old = bytes(240) + b"\1" * 272
        hits = b"\1" * 5
        self.assertEqual(
            fixed(spans(512, 5), old + hits, bytes(517)),
            (133, 1, "block", "upper_tail", 0),
        )
        self.assertEqual(
            fixed(spans(5, 5, 512), 2 * hits + old, hits + bytes(517)),
            (138, 1, "block", "count", 1),
        )

    def test_cleared_task_still_counts_toward_multiplicity(self):
        # Limit 256. The second look has 144 errors. At the largest safe
        # population of 255 errors its tail lies strictly between budgets.
        count = sum(comb(255, i) * comb(257, 256 - i) for i in range(144, 256))
        self.assertLess(240 * count, comb(512, 256))
        self.assertGreater(480 * count, comb(512, 256))
        old = bytes(240) + b"\1" * 272
        now = bytes(64) + b"\1" * 64 + bytes(80) + b"\1" * 304
        self.assertEqual(fixed(spans(512), old, now), (256, 2, "block", "upper_tail", 0))
        # Task zero clears by the lower tail and is never charged again.
        self.assertEqual(
            fixed(spans(512, 512), old * 2, b"\1" * 512 + now),
            (640, 3, "ship", "all_clear", -1),
        )

    def test_six_unresolved_looks_then_last_eight_decide(self):
        # Fifty-four errors are exactly three points. Add a 55th at the
        # first position beyond the last scheduled statistical test.
        n = 1800
        old = b"\1" * n
        now = bytes((i + 1) * 54 // n == i * 54 // n for i in range(n))
        fail = now[:1792] + b"\0" + now[1793:]
        self.assertEqual(fixed(spans(n), old, now), (n, 7, "ship", "all_clear", -1))
        self.assertEqual(fixed(spans(n), old, fail), (n, 7, "block", "count", 0))

    def test_reject_invalid_rows_and_misassigned_indices(self):
        old = b"\1" * 4
        for orders in ((), spans(0, 4), ([0, 1], [1, 3]), ([0, 2], [1, 3]), ([0, 1, 2, -1],)):
            with self.assertRaises(ValueError):
                fixed(orders, old, old)
        for a, b in ((old, old[1:]), (b"0123", old), (old, bytes([0, 1, 2, 0])), (bytes(4), old)):
            with self.assertRaises(ValueError):
                fixed(spans(4), a, b)

    @unittest.skipUnless(find_spec("numpy"), "production differential requires NumPy")
    def test_production_differential_with_absolute_shuffled_indices(self):
        import numpy as np

        from src.releases import target_sets

        rng = Random(917)
        for sizes in ((6, 129, 312), (1172, 2376, 3270, 1221, 500, 1838, 1954, 1267)):
            n = sum(sizes)
            old = bytes(i % 5 < 3 for i in range(n))
            rule = target_sets(sizes, np.frombuffer(old, dtype=bool))
            for seed in (0, 3931):
                orders = tuple(
                    np.random.default_rng([seed, g]).permutation(row).tolist()
                    for g, row in enumerate(rule.groups)
                )
                for rate in (0, 20, 57, 64, 100):
                    now = bytes(rng.randrange(100) < rate for _ in range(n))
                    wrong = ~np.frombuffer(now, dtype=bool)
                    r = rule.run("fixed", wrong.__getitem__, seed)
                    self.assertEqual(
                        fixed(orders, old, now),
                        (r.calls, r.rounds, r.outcome, r.reason, r.group),
                        (sizes, seed, rate),
                    )


if __name__ == "__main__":
    unittest.main()
