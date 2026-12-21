"""Hindsight pricing on small constructed histories with no archive dependencies."""

from collections import defaultdict
from itertools import permutations
from random import Random
import unittest

from scripts.order_prices import costs
from scripts.shift_flex import bounds


def run(name, mix, size, rows):
    return name, mix, size, list(range(1, len(rows) + 1)), rows, None


def exhaustive(pricer, runs):
    """Bill every offer in every permutation, then minimize each group separately."""
    levels = ("global", "size", "mixture", "cell", "run", "offer")
    minima = {level: {} for level in levels}
    for order in permutations(range(len(pricer.greedy))):
        bills = {level: defaultdict(int) for level in levels}
        for meta, offers in zip(runs, pricer.details(order), strict=True):
            name, mix, size = meta[:3]
            for i, (paid, _) in enumerate(offers):
                keys = (None, size, mix, (mix, size), name, (name, i))
                for level, key in zip(levels, keys, strict=True):
                    bills[level][key] += paid
        for level, group in bills.items():
            for key, paid in group.items():
                minima[level][key] = min(minima[level].get(key, paid), paid)
    return {level: sum(group.values()) for level, group in minima.items()}


class ShiftFlexTests(unittest.TestCase):
    def check_prices(self, sizes, runs, batch=64):
        pricer = costs(sizes, (r[4] for r in runs), batch)
        result = bounds(pricer, runs)
        self.assertEqual(result, exhaustive(pricer, runs))
        self.assertEqual(result["global"], min(bill for _, bill in pricer.prices()))
        self.assertLessEqual(result["offer"], result["run"])
        self.assertLessEqual(result["run"], result["cell"])
        for key in ("size", "mixture"):
            self.assertLessEqual(result["cell"], result[key])
            self.assertLessEqual(result[key], result["global"])
        return result

    def test_incomparable_size_and_mixture_choices(self):
        # Each run starts perfect. Every offer fails exactly one task.
        # One answer per rejection suffices if the failing task goes first.
        # A common order also pays one per minority failure in its group.
        a, b = bytes([0, 1]), bytes([1, 0])
        rows = [
            ("x", "s", [a, b]),
            ("x", "s", [a] * 4),
            ("x", "s", [b] * 2),
            ("y", "s", [b]),
            ("x", "l", [b] * 6),
            ("y", "l", [a] * 3),
        ]
        for transpose in (False, True):
            runs = [
                run(
                    str(i),
                    size if transpose else mix,
                    mix if transpose else size,
                    [bytes([1, 1]), *offers],
                )
                for i, (mix, size, offers) in enumerate(rows)
            ]
            result = self.check_prices((1, 1), runs)
            expected = {"global": 38, "size": 37, "mixture": 36, "cell": 33, "run": 31, "offer": 30}
            if transpose:
                expected["size"], expected["mixture"] = 36, 37
            self.assertEqual(result, expected)

    def test_cheapest_failure_is_a_decisive_prefix_even_on_first_rejection(self):
        perfect = bytes([1]) * 10
        # Both tasks fail. The first needs its final short batch. The
        # second can block after two purchases even though it has more items.
        failed = bytes([1, 1, 0]) + bytes(7)
        runs = [run("a", "x", "s", [perfect, failed, perfect])]
        self.assertEqual(set(self.check_prices((3, 7), runs, 2).values()), {10 + 2 + 10})

    def test_a_free_pass_cannot_pay_for_a_rejection(self):
        rows = [bytes([0, 1]), bytes([0, 0])]
        runs = [run("one", "x", "s", rows)]
        self.assertEqual(set(self.check_prices((1, 1), runs).values()), {2 + 1})

    def test_keep_cleanup_on_final_promotion_and_allow_no_failures(self):
        # The initial threshold is zero. The approval itself is free but
        # readiness for another model still requires the full final score.
        rows = [bytes(34), bytes([1]) * 34]
        runs = [run("u", "m", "s", rows)]
        self.assertEqual(set(self.check_prices((34,), runs, 1).values()), {33 + 34})

    def test_all_permutations_with_irregular_lengths_and_partial_batches(self):
        rng = Random(321)
        sizes = (34, 6, 3, 8)
        runs = []
        for i in range(9):
            rows = [bytes(rng.getrandbits(1) for _ in range(sum(sizes))) for _ in range(i + 2)]
            runs.append(run(str(i), f"mix{i % 3}", f"size{i % 2}", rows))
        for batch in (1, 3, 8, 64):
            with self.subTest(batch=batch):
                self.check_prices(sizes, runs, batch)

    def test_reject_mismatched_run_lists(self):
        rows = [bytes([1]), bytes([0])]
        pricer = costs((1,), [rows, rows])
        first = run("a", "x", "s", rows)
        for runs in (
            [first],
            [first, first],
            [first, run("b", "", "s", rows)],
            [first, run("b", "y", "s", rows + rows)],
        ):
            with self.assertRaises(ValueError):
                bounds(pricer, runs)
