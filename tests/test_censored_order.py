"""Compare a log-only fit with the full set of compatible Record histories."""

from dataclasses import replace
from itertools import permutations, product
import unittest

import numpy as np

from src.censored_order import CensoredOrder
from src.peak import audit_peaks
from src.record_session import RecordOffer, RecordSession


def logged(sizes, order, batch, bits):
    session = RecordSession(sizes, "0", suite="toy", task_order=order, batch=batch)
    entries = []
    for i in range(1, len(bits)):
        row = session.offer(str(i), lambda key, ids: bits[int(key), ids])
        entries.append((row, session.thresholds))
    return tuple(entries)


class CensoredOrders(unittest.TestCase):
    def exhaustive(self, sizes, order, batch, models):
        # Histories sharing exactly the same visible log cannot be distinguished
        # by the fitter. Compute the true price range in each equivalence class.
        classes = {}
        for answers in product((False, True), repeat=models * sum(sizes)):
            bits = np.array(answers, dtype=bool).reshape(models, -1)
            entries = logged(sizes, order, batch, bits)
            group = classes.setdefault(entries, {})
            for visit in permutations(range(len(sizes))):
                actual = audit_peaks(
                    sizes,
                    "0",
                    models - 1,
                    lambda _, history: str(len(history) + 1),
                    lambda key, ids: bits[int(key), ids],
                    policy="record",
                    task_order=visit,
                    batch=batch,
                )
                bill = sum(row.paid for row in actual)
                changed = 0
                for row, (old, _) in zip(actual, entries, strict=True):
                    self.assertEqual(row.decision, old.decision)
                    changed += int(row.failed_task != old.failed_task)
                lo, hi, count = group.get(visit, (bill, bill, 0))
                group[visit] = min(lo, bill), max(hi, bill), max(count, changed)

        for entries, truth in classes.items():
            fit = CensoredOrder(sizes, order, batch=batch)
            for row, thresholds in entries:
                fit.add(row, thresholds)
            for visit, prices in truth.items():
                self.assertEqual(fit.price(visit), prices)
            for preserve in (False, True):
                expected = min(
                    (high, visit)
                    for visit, (_, high, changes) in truth.items()
                    if not preserve or not changes
                )
                chosen = fit.fit(preserve=preserve)
                self.assertEqual((fit.price(chosen)[1], chosen), expected)
                self.assertLessEqual(expected[0], sum(row.paid for row, _ in entries))

    def test_every_three_model_three_task_history(self):
        self.exhaustive((1, 1, 1), (2, 0, 1), 1, 3)

    def test_every_one_offer_history_with_interior_stops_and_partial_batches(self):
        for batch in (1, 2):
            self.exhaustive((1, 3), (0, 1), batch, 2)

    def test_unseen_tasks_allow_several_ways_to_stop(self):
        fit = CensoredOrder((1, 10, 5), (0, 1, 2), batch=4)
        # The log has exactly one challenger answer and no hidden labels.
        fit.add(RecordOffer("b", "block", "a", 0, 17, (1, 0, 0)), (1, 1, 5))
        self.assertEqual(fit.price((0, 1, 2)), (17, 17, 0))
        # Task 1 can pass for 4 or fail for 10. Task 2 can fail for 4.
        # Cheapest is a hidden pass and then a hidden failure.
        self.assertEqual(fit.price((1, 2, 0)), (24, 32, 1))
        self.assertEqual(fit.price((2, 1, 0)), (20, 32, 1))
        self.assertEqual(fit.price((1, 0, 2)), (21, 27, 1))

    def test_minimax_preserve_and_pooled_initialization(self):
        fit = CensoredOrder((1, 1, 1), (0, 1, 2))
        for i in range(2):
            # Positive initialization charges separate runs with reused names.
            fit.add(RecordOffer("a", "block", "base", 0, 4, (1, 0, 0)), (1, 1, 1))
            for key in ("b", "c", "d"):
                fit.add(RecordOffer(key, "block", "base", 2, 3, (1, 1, 1)), (1, 1, 1))
            self.assertEqual(fit.fit(), (2, 0, 1))
            self.assertEqual(fit.fit(preserve=True), (0, 2, 1))
            self.assertEqual(fit.price((0, 1, 2)), (13 * (i + 1), 13 * (i + 1), 0))
            self.assertEqual(fit.price(fit.fit()), (7 * (i + 1), 8 * (i + 1), i + 1))
            self.assertEqual(fit.price(fit.fit(preserve=True)), (10 * (i + 1), 10 * (i + 1), 0))

    def test_clipped_zero_is_free_and_cannot_change_a_failure(self):
        sizes, order = [34, 1], [1, 0]
        fit = CensoredOrder(sizes, order, batch=1)
        sizes.reverse()
        order.reverse()
        threshold = [0, 1]
        fit.add(RecordOffer("b", "block", "a", 1, 35, (0, 1)), threshold)
        threshold[0] = 1
        self.assertEqual(fit.fit(preserve=True), (0, 1))
        self.assertEqual(fit.price((0, 1)), (35, 35, 0))
        fit.add(RecordOffer("c", "ship", "c", None, 35, (34, 1)), (1, 1))
        fit.add(RecordOffer("d", "block", "c", 1, 1, (0, 1)), (1, 1))
        self.assertEqual(fit.price((0, 1)), (72, 105, 1))
        self.assertEqual(fit.fit(preserve=True), (1, 0))

    def test_clipped_initial_costs_and_record_cleanup_must_be_attainable(self):
        fit = CensoredOrder((102, 102), (0, 1), batch=5)
        # Each initialization depth is 100 or 102. Odd totals are impossible.
        first = RecordOffer("b", "ship", "b", None, 401, (100, 100))
        with self.assertRaises(ValueError):
            fit.add(first, (0, 0))
        with self.assertRaises(ValueError):
            fit.add(replace(first, paid=400), (1, 0))
        fit.add(replace(first, paid=402), (1, 0))
        for thresholds in ((0, 0), (2, 0)):
            with self.assertRaises(ValueError):
                fit.add(RecordOffer("c", "ship", "c", None, 200, (100, 100)), thresholds)
        fit.add(RecordOffer("c", "ship", "c", None, 202, (102, 100)), (2, 0))
        self.assertEqual(fit.price((1, 0)), (604, 604, 0))

    def test_invalid_records_do_not_change_the_fit(self):
        fit = CensoredOrder((4, 3, 2), (1, 2, 0), batch=2)
        first = RecordOffer("b", "block", "a", 2, 13, (0, 2, 2))
        q = (2, 2, 1)
        fit.add(first, q)
        before = fit.price((0, 1, 2))
        current = replace(first, challenger="c", paid=4)
        for changes in (
            dict(decision="ship"),
            dict(decision="accept"),
            dict(challenger="b"),
            dict(challenger="a"),
            dict(challenger=" "),
            dict(next_incumbent="x"),
            dict(failed_task=None),
            dict(failed_task=True),
            dict(failed_task=3),
            dict(paid=False),
            dict(paid=3),
            dict(paid=5),
            dict(depths=(0, 0, 2)),
            dict(depths=(2, 2, 2), paid=6),
            dict(depths=(0, 2, 0)),
            dict(depths=(0, 1, 2)),
            dict(depths=(0, 2, False)),
            dict(depths=(0, 2)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                fit.add(replace(current, **changes), q)
        for invalid in (None, (2, 2), (2, 2, 0), (2, -1, 1), (2, 2, True), (2, 2, 3), {1, 2, 3}):
            with self.assertRaises(ValueError):
                fit.add(current, invalid)
        self.assertEqual(fit.price((0, 1, 2)), before)
        fit.add(current, q)
        self.assertEqual(fit.price((1, 2, 0)), (17, 17, 0))

    def test_invalid_configuration_and_missing_history(self):
        for sizes in ((), (0,), (1.5,), (True,), {1, 2}, (2**63,), (1,) * 17):
            with self.assertRaises(ValueError):
                CensoredOrder(sizes, range(len(sizes)))
        for batch in (0, False, np.bool_(True), 1.5, 65):
            with self.assertRaises(ValueError):
                CensoredOrder((1,), (0,), batch=batch)
        fit = CensoredOrder((1, 1), (1, 0))
        for call in (
            fit.fit,
            lambda: fit.price((1, 0)),
            lambda: fit.add(None, (1, 1)),
            lambda: fit.add(RecordOffer("b", "ship", "b", None, 2, (1, 1)), (1, 1)),
        ):
            with self.assertRaises(ValueError):
                call()
        fit.add(RecordOffer("b", "ship", "b", None, 4, (1, 1)), (1, 1))
        self.assertEqual(fit.fit(), (0, 1))
        for order in (None, {1, 0}, (False, 1), (0, 0), (0,), (1, 2), (0, 1.0)):
            with self.assertRaises(ValueError):
                CensoredOrder((1, 1), order)
            with self.assertRaises(ValueError):
                fit.price(order)
        with self.assertRaises(ValueError):
            fit.fit(preserve=1)
