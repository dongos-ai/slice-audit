"""Price each tiny permutation using the public online Record auditor."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import permutations, product
import unittest

import numpy as np

from src.peak import audit_peaks
from src.task_order import MAX_TASKS, OrderPlan, fit_order


def replay(sizes, matrix, order, batch):
    def choose(incumbent, decisions):
        return str(1 + len(decisions))

    def score(name, ids):
        return matrix[int(name), ids]

    return audit_peaks(
        sizes, "0", len(matrix) - 1, choose, score, policy="record", task_order=order, batch=batch
    )


class TaskOrder(unittest.TestCase):
    def check_all_orders(self, sizes, runs, batch):
        plan = fit_order(sizes, iter(runs), batch=batch)
        tasks = range(len(sizes))
        bills, rates = {}, {}
        for order in permutations(tasks):
            receipts = [replay(sizes, rows, order, batch) for rows in runs]
            self.assertEqual(len(receipts), plan.trajectories)
            offers = [r for records in receipts for r in records]
            self.assertEqual(len(offers), plan.offers)
            # Initial and promoted models are never revisited. The candidate
            # row at each promotion includes every cleanup charge.
            initial = sum(sum(records[0].depths[0]) for records in receipts)
            promoted = sum(sum(r.depths[-1]) for r in offers if r.decision == "ship")
            self.assertEqual(plan.base, initial + promoted)
            bills[order] = sum(r.paid for r in offers)

            # Putting each task first observes its unconditional stop cost
            # even when another permutation would have skipped it.
            i = order[0]
            blocked = [r for r in offers if r.decision == "block"]
            bad = sum(r.failed_task == i for r in blocked)
            work = sum(r.depths[-1][i] for r in blocked)
            rate = Fraction(bad, work) if work else Fraction(0)
            self.assertEqual(rates.setdefault(i, rate), rate)
        self.assertEqual((plan.total, plan.order), min((v, k) for k, v in bills.items()))
        self.assertEqual(plan.greedy, tuple(sorted(tasks, key=lambda i: (-rates[i], i))))
        self.assertEqual(plan.greedy_total, bills[plan.greedy])
        return plan

    def test_every_two_offer_history_in_three_bits(self):
        for bits in product((False, True), repeat=9):
            rows = np.array(bits, dtype=bool).reshape(3, 3)
            for batch in (1, 2):
                with self.subTest(bits=bits, batch=batch):
                    self.check_all_orders((1, 2), [rows], batch)

    def test_costly_passing_tasks_count_in_greedy_denominator(self):
        rows = np.ones((4, 22), dtype=bool)
        rows[1:3, 0] = False
        rows[3, -1] = False
        # Task 0 fails twice for one answer apiece but costs twenty to pass.
        # Task 1 costs two on all three trials. Its rate is 1/6 versus 2/22.
        plan = self.check_all_orders((20, 2), [rows], 1)
        self.assertEqual(plan, OrderPlan((1, 0), (1, 0), 30, 30, 22, 1, 3))

    def test_correlated_failures_and_lexicographic_tie(self):
        history = np.array([[1, 1, 1], [0, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=bool)
        history.flags.writeable = False
        sizes = (1, 1, 1)
        plan = self.check_all_orders(sizes, [history], 64)
        self.assertEqual(plan, OrderPlan((0, 2, 1), (0, 1, 2), 7, 8, 3, 1, 3))
        with self.assertRaises(FrozenInstanceError):
            plan.order = plan.greedy

        # The fitted order can lose on a genuinely different history.
        new = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)
        fitted, greedy = [replay(sizes, new, order, 64) for order in (plan.order, plan.greedy)]
        self.assertEqual([r.decision for r in fitted], [r.decision for r in greedy])
        self.assertEqual([sum(r.paid for r in path) for path in (fitted, greedy)], [9, 8])

    def test_mixed_promotions_with_distinct_records_and_partial_batches(self):
        sizes = (3, 5, 35, 67)
        scores = [
            (2, 1, 30, 59), (2, 2, 29, 57), (3, 1, 35, 66), (2, 2, 29, 57),
            (2, 2, 35, 66), (2, 2, 33, 63), (1, 4, 10, 67),
        ]
        rows = np.array([
            [((k + j * 7) % n) < c for n, c in zip(sizes, totals, strict=True) for k in range(n)]
            for j, totals in enumerate(scores)
        ], dtype=bool)
        for batch in (1, 7, 64):
            self.check_all_orders(sizes, [rows, rows[::-1]], batch)

    def test_absolute_pooling_resets_references(self):
        long = np.array([[1, 1], [0, 1], [0, 1], [0, 1]], dtype=bool)
        short = np.array([[1, 1], [1, 0]], dtype=bool)
        plan = self.check_all_orders((1, 1), [long, short, short], 1)
        # Three failures on task 0 outweigh two on task 1, even though
        # the latter happen on more trajectories.
        self.assertEqual(plan, OrderPlan((0, 1), (0, 1), 13, 13, 6, 3, 5))

    def test_unneeded_tasks_and_promotion_only_cleanup(self):
        zeros = np.zeros((2, 34), dtype=bool)
        zeros[1, -1] = True
        plan = self.check_all_orders((34,), [zeros], 1)
        self.assertEqual(plan.base, 66)
        self.assertEqual(plan.total, plan.base)
        rows = np.array([[0, 1, 1], [0, 1, 0]], dtype=bool)
        plan = self.check_all_orders((1, 1, 1), [rows], 1)
        self.assertEqual(plan.greedy, (2, 0, 1))
        # Task 0 costs nothing before the first failure, so it can go first.
        self.assertEqual(plan.order, (0, 2, 1))
        self.assertEqual(plan.total, 4)
        sizes = (1,) * MAX_TASKS
        self.assertEqual(
            fit_order(sizes, [np.ones((2, MAX_TASKS), dtype=bool)]).order, tuple(range(MAX_TASKS))
        )

    def test_invalid_inputs_fail_closed(self):
        rows = np.ones((2, 3), dtype=bool)
        for sizes in ((), (0, 3), (4, -1), (1., 2), (True, 2), {1, 2}, (1, 1), (2**63,)):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                fit_order(sizes, [rows])
        with self.assertRaises(ValueError):
            fit_order((1,) * (MAX_TASKS + 1), [np.ones((2, MAX_TASKS + 1), dtype=bool)])
        for batch in (False, np.bool_(True), 0, -1, 1.5, 65):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                fit_order((1, 2), [rows], batch=batch)
        masked = np.ma.array(rows, mask=[[False, True, False], [False] * 3])
        for data in (
            None, (), rows, [rows[:1]], [rows[0]], [rows[None]], [rows.tolist()],
            [rows.astype(np.int8)], [rows.astype(object)], [rows, masked], [rows, rows[:, :2]],
        ):
            with self.assertRaises(ValueError):
                fit_order((1, 2), data)


if __name__ == "__main__":
    unittest.main()
