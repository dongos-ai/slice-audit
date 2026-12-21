"""Compare the adaptive search with actual Record bills in every small world."""

from dataclasses import FrozenInstanceError, replace
from itertools import permutations, product
import unittest

import numpy as np

from src.learn_order import LearnResult, learn_order
from src.record_session import RecordOffer, RecordSession


def _history(sizes, order, batch, bits):
    session = RecordSession(sizes, "0", suite="toy", task_order=order, batch=batch)
    log = []
    for i in range(1, len(bits)):
        offer = session.offer(str(i), lambda model, ids: bits[int(model), ids])
        log.append((offer, session.thresholds))
    return tuple(log)


class LearnOrderTests(unittest.TestCase):
    def _exhaust(self, sizes, logged, batch, initial, offers):
        # Group complete histories by exactly what the learner will see.
        groups = {}
        width = sum(sizes)
        orders = tuple(permutations(range(len(sizes))))
        for answers in product((0, 1), repeat=offers * width):
            bits = np.asarray(initial + answers, dtype=bool).reshape(-1, width)
            log = _history(sizes, logged, batch, bits)
            truth = {
                order: sum(r.paid for r, _ in _history(sizes, order, batch, bits))
                for order in orders
            }
            groups.setdefault(log, []).append((bits, truth))

        for log, worlds in groups.items():
            allowed = set()
            for row, q in log:
                if row.failed_task is not None:
                    for t in logged[logged.index(row.failed_task) + 1 :]:
                        if q[t]:
                            start = sum(sizes[:t])
                            for j in range(start, start + sizes[t]):
                                allowed.add((int(row.challenger), j))
            for bits, bills in worlds:
                replies = []

                def score(run, model, ids):
                    self.assertEqual(run, 0)
                    replies.extend((int(model), j) for j in ids)
                    return bits[int(model), ids]

                result = learn_order(sizes, logged, [log], score, batch=batch)
                self.assertEqual(
                    (result.total, result.order), min((p, o) for o, p in bills.items())
                )
                self.assertEqual(result.extra, len(replies))
                self.assertEqual(len(set(replies)), len(replies))
                self.assertTrue(set(replies) <= allowed)
                # Reconstruct the exact information state at each round by
                # eliminating worlds only when a paid answer rules them out.
                possible = worlds
                offset = 0
                for i, (order, lower, bill, paid) in enumerate(result.rounds):
                    best = min((min(cost[o] for _, cost in possible), o) for o in orders)
                    self.assertEqual((lower, order), best)
                    self.assertEqual(bill, bills[order])
                    self.assertEqual(lower == bill, i == len(result.rounds) - 1)
                    ids = replies[offset : offset + paid]
                    offset += paid
                    possible = [
                        (other, costs)
                        for other, costs in possible
                        if all(other[key] == bits[key] for key in ids)
                    ]
                    self.assertEqual({c[order] for _, c in possible}, {bill})
                self.assertEqual(offset, result.extra)

    def test_all_completions_at_every_round(self):
        self._exhaust((1, 2, 1), (2, 1, 0), 1, (1, 1, 1, 1), 2)
        self._exhaust((1, 1, 1), (2, 0, 1), 1, (1, 0, 1), 2)
        self._exhaust((3, 2), (1, 0), 2, (1, 0, 1, 1, 0), 1)

    def test_pooled_rounds_reuse_answers_and_stop_at_the_first_failure(self):
        sizes, logged = (1, 1, 1), (2, 1, 0)
        panels = [
            np.array([[1, 1, 1], [0, 1, 0], [1, 1, 0]], bool),
            np.array([[1, 1, 1], [1, 0, 1]], bool),
        ]
        histories = [_history(sizes, logged, 64, panel) for panel in panels]
        calls = []

        def score(run, model, ids):
            calls.append((run, model, ids.item()))
            return panels[run][int(model), ids]

        answer = learn_order(sizes, logged, histories, score)
        self.assertEqual(calls, [(0, "1", 0), (0, "2", 0), (0, "2", 1), (1, "1", 0), (0, "1", 1)])
        ledger = (((0, 1, 2), 9, 12, 4), ((1, 2, 0), 10, 11, 1), (logged, 10, 10, 0))
        self.assertEqual(answer, LearnResult(logged, 10, 5, ledger))
        with self.assertRaises(FrozenInstanceError):
            answer.extra = 0

    def test_tie_can_be_certified_after_only_one_of_two_skipped_answers(self):
        row = RecordOffer("b", "block", "a", 2, 4, (0, 0, 1))

        def score(run, model, ids):
            self.assertEqual((run, model, ids.tolist()), (0, "b", [0]))
            return np.zeros(1, dtype=bool)

        got = learn_order((1, 1, 1), (2, 1, 0), [[(row, (1, 1, 1))]], score)
        self.assertEqual(got.rounds, (((0, 1, 2), 4, 4, 1),))
        self.assertEqual(got.extra, 1)

    def test_short_final_batch_and_clipped_hurdle(self):
        sizes, logged = (3, 34, 5), (2, 1, 0)
        bits = np.array([[1, 0, 0] + [0] * 34 + [1, 0, 0, 0, 0], [0, 0, 1] + [0] * 39], bool)
        log = _history(sizes, logged, 2, bits)
        self.assertEqual(log[0][1], (1, 0, 1))
        calls = []

        def score(run, model, ids):
            self.assertEqual(ids.dtype, np.int64)
            self.assertFalse(ids.flags.writeable)
            calls.append(tuple(ids))
            return bits[int(model), ids]

        result = learn_order(sizes, logged, [log], score, batch=2)
        self.assertEqual(calls, [(0, 1), (2,)])
        self.assertEqual(result.rounds, (((0, 1, 2), 45, 50, 3), ((1, 2, 0), 47, 47, 0)))

    def test_all_approvals_pay_initialization_and_cleanup_once(self):
        bits = np.ones((3, 4), dtype=bool)
        log = _history((2, 2), (1, 0), 2, bits)
        got = learn_order((2, 2), (1, 0), [log], self.fail, batch=2)
        self.assertEqual(got, LearnResult((0, 1), 12, 0, (((0, 1), 12, 12, 0),)))

    def test_validate_entire_history_before_scoring(self):
        first = RecordOffer("b", "block", "a", 1, 3, (0, 1))
        later = replace(first, challenger="c", paid=1)
        q = (1, 1)
        log = [(first, q)]
        config = dict(sizes=(1, 1), logging_order=(1, 0), histories=[log])

        def forbidden(*args):
            raise AssertionError("invalid input reached scorer")

        for changes in (
            dict(sizes=(1,) * 9, logging_order=range(9)),
            dict(sizes=(2**63, 1)),
            dict(sizes=(False, 1)),
            dict(sizes=()),
            dict(logging_order=(1, 1)),
            dict(logging_order={0, 1}),
            dict(batch=0),
            dict(batch=65),
            dict(histories=[]),
            dict(histories=[log, []]),
            dict(histories=[log, [(later, q)]]),
            dict(histories=[log + log]),
            dict(histories=[log + [(later, (0, 1))]]),
            dict(histories=[log + [(later,)]]),
            dict(histories=[[(first, (1, 0))]]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                learn_order(**(config | changes), score=forbidden)
        n = 2**62
        huge = RecordOffer("b", "block", "a", 0, 2 * n, (n,))
        with self.assertRaisesRegex(ValueError, "int64"):
            learn_order((n,), (0,), [[(huge, (1,))]], forbidden)

    def test_malformed_replies(self):
        row = RecordOffer("b", "block", "a", 1, 3, (0, 1))
        args = (1, 1), (1, 0), [[(row, (1, 1))]]
        for bad in (None, np.ones(1), np.ones(2, bool), np.ma.array([True], mask=True)):
            with self.assertRaises(ValueError):
                learn_order(*args, lambda *_, value=bad: value)
        with self.assertRaises(ValueError):
            learn_order(*args, None)
