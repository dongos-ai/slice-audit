"""Try every adaptive prefix query on tiny logs, paying for whole batches."""

from dataclasses import replace
from functools import cache
from itertools import permutations, product
import unittest

import numpy as np

from src.acquisition import acquire
from src.record_session import RecordOffer, RecordSession


def _tree(worlds, targets, batch):
    """Cheapest path to certainty in each world over all correct decision trees.

    A leaf only needs agreement on the vector of POOLED permutation bills.
    Never ask whether a task is decided or require a particular query.
    """

    @cache
    def solve(active, paid):
        if len({targets[i] for i in active}) == 1:
            return {i: 0 for i in active}
        cheapest = {}
        for t, start in enumerate(paid):
            end = min(start + batch, len(worlds[0][t]))
            if end == start:
                continue
            branches = {}
            for i in active:
                reply = worlds[i][t][start:end]
                branches.setdefault(reply, []).append(i)
            updated = paid[:t] + (end,) + paid[t + 1 :]
            for branch in branches.values():
                for i, tail in solve(tuple(branch), updated).items():
                    cost = end - start + tail
                    cheapest[i] = min(cheapest.get(i, cost), cost)
        if len(cheapest) != len(active):
            raise AssertionError("different prices after every reply was observed")
        return cheapest

    return solve(tuple(range(len(worlds))), (0,) * len(worlds[0]))


def _log(sizes, order, batch, bits):
    session = RecordSession(sizes, "0", suite="tiny", task_order=order, batch=batch)
    rows = []
    for i in range(1, len(bits)):
        offer = session.offer(str(i), lambda model, ids: bits[int(model), ids])
        rows.append((offer, session.thresholds))
    return tuple(rows)


class AcquisitionTests(unittest.TestCase):
    def _exhaust(self, sizes, thresholds, batch, offers):
        # Every offer fails the one-question first task. Enumerate all bits
        # beyond that stop, including every skipped zero-threshold answer.
        logged = tuple(range(len(sizes)))
        orders = tuple(permutations(logged))
        base = [i < q for n, q in zip(sizes, thresholds, strict=True) for i in range(n)]
        widths = sizes[1:] * offers
        worlds = list(product(*(tuple(product((0, 1), repeat=n)) for n in widths)))
        targets = []
        payments = {}
        rows = None
        for i, world in enumerate(worlds):
            suffix = np.asarray([b for cell in world for b in cell]).reshape(offers, -1)
            bits = np.asarray([base] + [[0, *row] for row in suffix], dtype=bool)
            seen = _log(sizes, logged, batch, bits)
            if rows is None:
                rows = seen
            self.assertEqual(rows, seen)
            costs = [
                acquire(sizes, logged, offer, q, lambda m, ids: bits[int(m), ids], batch=batch)
                for offer, q in seen
            ]
            payments[i] = sum(row.actual for row in costs)
            bills = tuple(
                sum(row.paid for row, _ in _log(sizes, order, batch, bits)) for order in orders
            )
            targets.append(bills)
            self.assertEqual(bills, tuple(sum(row.price(o) for row in costs) for o in orders))
        self.assertEqual(payments, _tree(worlds, targets, batch))
        estimates = [acquire(sizes, logged, row, q, batch=batch) for row, q in rows]
        self.assertEqual(sum(r.best for r in estimates), min(payments.values()))
        self.assertEqual(sum(r.worst for r in estimates), max(payments.values()))

    def test_adaptive_tree_pooled_over_two_rejections(self):
        self._exhaust((1, 3), (1, 2), 1, 2)

    def test_adaptive_tree_two_hidden_tasks_and_a_short_final_batch(self):
        self._exhaust((1, 3, 2), (1, 1, 2), 2, 1)
        self._exhaust((1, 2, 2), (1, 0, 1), 1, 1)

    def test_exact_cost_can_be_known_before_the_failure_mask(self):
        offer = RecordOffer("b", "block", "a", 0, 5, (1, 0))
        args = (1, 3), (0, 1), offer, (1, 2)
        plan = acquire(*args)
        self.assertEqual((plan.cells, plan.best, plan.worst), (1, 3, 3))
        self.assertEqual((plan.actual, plan.failed, plan.depths), (None, None, None))
        with self.assertRaises(ValueError):
            plan.price((1, 0))
        # Last item alone differs. Both completions cost three extra answers.
        passes = acquire(*args, lambda m, ids: np.array([1, 0, 1], dtype=bool))
        fails = acquire(*args, lambda m, ids: np.array([1, 0, 0], dtype=bool))
        self.assertEqual((passes.actual, fails.actual), (3, 3))
        self.assertEqual((passes.price((1, 0)), fails.price((1, 0))), (8, 7))
        self.assertEqual((passes.price((0, 1)), fails.price((0, 1))), (5, 5))

    def test_rejection_promotion_and_new_hurdles(self):
        sizes, logged = (34, 1, 5, 4), (1, 3, 0, 2)
        bits = np.asarray(
            [
                [0] * 34 + [1] + [1, 1, 0, 0, 0] + [1, 1, 1, 0],
                [1] * 34 + [0] + [1, 0, 0, 0, 0] + [1, 1, 0, 1],
                [1] * 44,
                [1] * 35 + [0] * 9,
            ],
            dtype=bool,
        )
        calls = []

        def score(model, ids):
            self.assertFalse(ids.flags.writeable)
            calls.append((model, tuple(ids)))
            return bits[int(model), ids]

        rows = _log(sizes, logged, 3, bits)
        costs = [acquire(sizes, logged, row, q, score, batch=3) for row, q in rows]
        first, promotion, last = costs
        self.assertEqual((first.fixed, first.cells, first.failed), (43, 2, 6))
        self.assertEqual((first.best, first.actual, first.worst), (6, 9, 9))
        self.assertEqual(first.depths, (0, 1, 5, 4))
        self.assertEqual((promotion.fixed, promotion.cells, promotion.actual), (44, 0, 0))
        self.assertEqual((last.fixed, last.cells, last.actual), (0, 2, 36))
        self.assertEqual(
            calls[:4],
            [("1", (40, 41, 42)), ("1", (43,)), ("1", (35, 36, 37)), ("1", (38, 39))],
        )
        expected = [("3", tuple(range(i, i + 3))) for i in range(0, 33, 3)]
        self.assertEqual(calls[4:], expected + [("3", (35, 36, 37))])
        for order in permutations(logged):
            oracle = _log(sizes, order, 3, bits)
            self.assertEqual([row.price(order) for row in costs], [r.paid for r, _ in oracle])

    def test_zero_hurdle_or_last_blocker_needs_no_callback(self):
        def forbidden(*args):
            raise AssertionError("unnecessary purchase")

        for offer, q in (
            (RecordOffer("b", "block", "a", 0, 1, (1, 0)), (1, 0)),
            (RecordOffer("b", "block", "a", 1, 2, (1, 1)), (1, 1)),
            (RecordOffer("b", "ship", "b", None, 2, (1, 1)), (1, 1)),
        ):
            item = acquire((1, 1), (0, 1), offer, q, forbidden)
            self.assertEqual(item, acquire((1, 1), (0, 1), offer, q))
            self.assertEqual((item.cells, item.best, item.worst, item.actual), (0, 0, 0, 0))
            self.assertEqual(item.price((0, 1)), offer.paid)
            with self.assertRaises(ValueError):
                item.price((1, 1))

    def test_invalid_rows_fail_before_purchase(self):
        offer = RecordOffer("b", "block", "a", 0, 5, (1, 0))
        args = dict(sizes=(1, 3), logging_order=(0, 1), offer=offer, thresholds=(1, 2))

        def forbidden(*args):
            raise AssertionError("invalid request reached scorer")

        for changes in (
            dict(sizes=(True, 3)),
            dict(sizes=(1, 0)),
            dict(batch=65),
            dict(logging_order=(1, 1)),
            dict(logging_order=(1, 0)),
            dict(thresholds=(0, 1)),
            dict(thresholds=(1, 4)),
            dict(thresholds=(1,)),
            dict(offer=replace(offer, paid=4)),
            dict(offer=replace(offer, failed_task=False)),
            dict(offer=replace(offer, decision="ship")),
            dict(offer=replace(offer, paid=8, depths=(1, 3))),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                acquire(**(args | changes), score=forbidden)
        with self.assertRaises(ValueError):
            acquire(**args, score=lambda m, ids: np.ones(len(ids), dtype=np.int8))
