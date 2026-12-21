"""Check strict local thresholds and history on the fixed census path."""

from fractions import Fraction
import unittest

from scripts.drift import check, replay


class CensusDrift(unittest.TestCase):
    def test_two_exact_three_point_drops_count_one_release(self):
        scores = [(70, 150), (67, 144), (64, 138)]
        rows, totals, worst = replay("toy", [1, 3, 7], scores, {"a": 100, "b": 200})
        self.assertEqual([r["truth"] for r in rows], ["ship", "ship"])
        self.assertEqual(totals, (2, 1, 1))
        self.assertEqual(worst["drop"], Fraction(6, 100))

    def test_rejection_cannot_raise_a_task_peak_or_change_the_reference(self):
        # Step 2 has a veto on a. Step 3 improves b, whose peak then holds
        # across a tie. Step 6 drops below that peak while beating the initial.
        scores = [(60, 40), (56, 99), (60, 50), (60, 50), (60, 47), (60, 44)]
        rows, totals, w = replay("toy", range(1, 7), scores, {"a": 100, "b": 100})
        self.assertEqual([r["ref"] for r in rows], [1, 1, 3, 4, 5])
        self.assertEqual(totals, (4, 0, 1))
        self.assertEqual((w["task"], w["peak"], w["ref"], w["step"]), ("b", 3, 5, 6))

    def test_original_panel_and_largest_drop(self):
        runs, w = check()
        self.assertEqual(tuple(map(sum, zip(*runs.values()))), (332, 13, 44))
        self.assertEqual(tuple(sum(map(bool, col)) for col in zip(*runs.values())), (18, 3, 14))
        self.assertTrue(all(a <= b <= n for n, a, b in runs.values()))
        self.assertEqual((w["run"], w["task"]), ("falcon-with-cc-750M-2", "boolq"))
        self.assertEqual((w["peak"], w["ref"], w["step"]), (12500, 58750, 60000))
        self.assertEqual(w["drop"], Fraction(251, 3270))
        self.assertEqual(w["local"] - w["now"], 67)
