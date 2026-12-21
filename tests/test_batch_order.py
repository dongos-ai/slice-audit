"""Use complete tiny histories to check the next paid batch at every step."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import permutations, product
import unittest

import numpy as np

from src.batch_order import BatchResult, _Choice, _extend, learn_batches
from src.learn_order import _read, learn_order
from src.peak import _Prefix
from src.record_session import RecordOffer, RecordSession


def _log(bits, sizes, order, batch):
    session = RecordSession(sizes, "0", suite="toy", task_order=order, batch=batch)
    rows = []
    for i in range(1, len(bits)):
        row = session.offer(str(i), lambda model, ids: bits[int(model), ids])
        rows.append((row, session.thresholds))
    return tuple(rows)


def _next(worlds, orders, sizes, depths):
    """Find the optimistic leader and its priority directly from compatible worlds."""
    lower, leader = min(
        (min(sum(row.paid for row in logs[o]) for _, logs in worlds), o) for o in orders
    )
    choices = []
    for i in range(len(worlds[0][1][leader])):
        outcomes = [logs[leader][i] for _, logs in worlds]
        blockers = {row.failed_task for row in outcomes}
        if len(blockers) > 1:
            # Earliest possible blocker is the first task still in doubt.
            t = next(t for t in leader if t in blockers)
            costs = [row.paid for row in outcomes]
            gap = max(costs) - min(costs)
            remaining = sizes[t] - depths.get((i, t), 0)
            choices.append((-Fraction(gap, remaining), -gap, i, t))
    return lower, leader, min(choices)[2:] if choices else None


class BatchOrderTests(unittest.TestCase):
    def _exhaust(self, sizes, logged, batch, initial, offers):
        orders = tuple(permutations(range(len(sizes))))
        groups = {}
        width = sum(sizes)
        for suffix in product((0, 1), repeat=offers * width):
            bits = np.asarray(initial + suffix, dtype=bool).reshape(-1, width)
            runs = {o: _log(bits, sizes, o, batch) for o in orders}
            logs = {o: tuple(row for row, _ in log) for o, log in runs.items()}
            groups.setdefault(runs[logged], []).append((bits, logs))

        for log, worlds in groups.items():
            for bits, truth in worlds:
                possible = worlds
                depths = {}
                rounds = 0

                def score(run, model, ids):
                    nonlocal possible, rounds
                    _, _, pick = _next(possible, orders, sizes, depths)
                    self.assertIsNotNone(pick)
                    i, t = pick
                    self.assertEqual((run, model), (0, str(i + 1)))
                    start = depths.get(pick, 0)
                    end = min(sizes[t], start + batch)
                    offset = sum(sizes[:t])
                    self.assertEqual(ids.tolist(), list(range(offset + start, offset + end)))
                    self.assertEqual(ids.dtype, np.int64)
                    self.assertFalse(ids.flags.writeable)
                    reply = bits[i + 1, ids]
                    possible = [
                        (other, logs)
                        for other, logs in possible
                        if np.array_equal(other[i + 1, ids], reply)
                    ]
                    depths[pick] = end
                    rounds += 1
                    return reply

                result = learn_batches(sizes, logged, [log], score, batch=batch)
                lower, leader, pick = _next(possible, orders, sizes, depths)
                self.assertIsNone(pick)
                self.assertEqual(result, BatchResult(leader, lower, sum(depths.values()), rounds))
                oracle = min((sum(r.paid for r in rows), o) for o, rows in truth.items())
                self.assertEqual((result.total, result.order), oracle)

    def test_every_small_world_and_intermediate_purchase(self):
        self._exhaust((1, 2, 1), (2, 1, 0), 1, (1, 1, 1, 1), 2)
        self._exhaust((3, 2, 1), (2, 1, 0), 1, (1, 1, 1, 1, 1, 1), 1)
        self._exhaust((3, 1, 2), (2, 0, 1), 2, (1, 0, 1, 0, 1, 0), 1)

    def test_each_partial_lower_vector_against_compatible_bill_minima(self):
        # Force all prefixes, even ones a change of leader would leave unread.
        sizes = (5, 1)
        orders = ((0, 1), (1, 0))
        columns = np.asarray(orders, dtype=np.intp).T
        for q in range(1, 6):
            initial = [1] * q + [0] * (5 - q) + [1]
            bills = {}
            for word in product((0, 1), repeat=5):
                bits = np.array([initial, [*word, 0]], dtype=bool)
                bills[word] = [_log(bits, sizes, o, 2)[0][0].paid for o in orders]
            log = [(RecordOffer("b", "block", "a", 1, 7, (0, 1)), (q, 1))]
            for word in bills:
                fixed, (row,) = _read(sizes, orders[1], [log], 2)
                cell = _Prefix("b", 5)

                def score(run, model, ids):
                    return np.asarray(word, dtype=bool)[ids]

                while row.hidden:
                    row.depth[0], row.stop[0] = _extend(row, 0, cell, score, 0, 2, 6)
                    d = cell.depth
                    possible = [v for w, v in bills.items() if w[:d] == word[:d]]
                    actual = fixed + row.lower(columns)
                    self.assertEqual(actual.tolist(), np.min(possible, axis=0).tolist())

    def test_one_batch_instead_of_thirty_two(self):
        row = RecordOffer("b", "block", "a", 1, 2228, (0, 64))
        args = (2100, 64), (1, 0), [[(row, (2037, 1))]]

        def hits(run, model, ids):
            return np.ones(len(ids), dtype=bool)

        old = learn_order(*args, hits)
        self.assertEqual((old.order, old.total, old.extra), ((1, 0), 2228, 2048))
        result = learn_batches(*args, hits)
        self.assertEqual(result, BatchResult((1, 0), 2228, 64, 1))
        for priority in ("width", "chronological"):
            vote = learn_batches(*args, hits, priority=priority, reconsider="vote")
            self.assertEqual(vote, BatchResult((1, 0), 2228, 2048, 32))
        for bad in ({"priority": "free"}, {"reconsider": "never"}):
            with self.assertRaises(ValueError):
                learn_batches(*args, hits, **bad)
        with self.assertRaises(FrozenInstanceError):
            result.rounds = 32
        tie = learn_batches(*args, lambda r, m, ids: np.zeros(len(ids), dtype=bool))
        self.assertEqual(tie, BatchResult((0, 1), 2228, 64, 1))

    def test_resume_two_partial_cells_and_pay_each_id_once(self):
        # A first hit increases the possible failure depth from 5 to 6.
        # Its priority falls from 5/6 to 4/5, yielding to the other row.
        q = (2, 1)
        log = [
            (RecordOffer("x", "block", "a", 1, 14, (0, 4)), q),
            (RecordOffer("y", "block", "a", 1, 4, (0, 4)), q),
            (RecordOffer("z", "block", "a", 0, 9, (5, 4)), q),
        ]
        calls = []

        def score(run, model, ids):
            calls.append((model, ids.item()))
            return np.ones(1, dtype=bool)

        result = learn_batches((6, 4), (1, 0), [log], score, batch=1)
        self.assertEqual(calls, [("x", 0), ("y", 0), ("x", 1), ("y", 1)])
        self.assertEqual(result, BatchResult((0, 1), 27, 4, 4))

    def test_ratio_ties_larger_gap_then_earliest_row(self):
        row = RecordOffer("b", "block", "a", 2, 5, (0, 0, 1))
        runs = [[(row, q)] for q in ((1, 0, 1), (0, 2, 1), (0, 2, 1))]
        calls = []

        def score(run, model, ids):
            calls.append((run, ids.item()))
            return np.zeros(1, dtype=bool)

        result = learn_batches((1, 2, 1), (2, 1, 0), runs, score, batch=1)
        self.assertEqual(calls, [(1, 1), (2, 1), (0, 0)])
        self.assertEqual(result, BatchResult((0, 1, 2), 15, 3, 3))
        # Cross products differ by one, beyond floating-point precision.
        n = 1 << 60
        self.assertLess(_Choice(1, 0, n, n - 1), _Choice(0, 0, n + 1, n))

    def test_unresolved_until_short_last_batch(self):
        log = [(RecordOffer("b", "block", "a", 1, 13, (0, 5)), (1, 1))]
        calls = []

        def score(run, model, ids):
            calls.append(ids.tolist())
            return ids == 2

        result = learn_batches((3, 5), (1, 0), [log], score, batch=2)
        self.assertEqual(calls, [[0, 1], [2]])
        self.assertEqual(result, BatchResult((1, 0), 13, 3, 2))

    def test_all_promotions_no_purchases(self):
        row = RecordOffer("b", "ship", "b", None, 8, (1, 3))
        result = learn_batches((1, 3), (1, 0), [[(row, (1, 2))]], self.fail)
        self.assertEqual(result, BatchResult((0, 1), 8, 0, 0))

    def test_invalid_history_and_bad_reply(self):
        row = RecordOffer("b", "block", "a", 1, 3, (0, 1))
        run = [(row, (1, 1))]
        config = dict(sizes=(1, 1), logging_order=(1, 0), histories=[run])
        for changed in (
            dict(sizes=(1,) * 9),
            dict(sizes=(2**63, 1)),
            dict(logging_order=(1, 1)),
            dict(batch=True),
            dict(batch=65),
            dict(histories=[run, []]),
            dict(histories=[run, [(row, (1, 0))]]),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                learn_batches(**(config | changed), score=self.fail)
        for bad in (None, np.ones(1), np.ones(2, bool), np.ma.array([True], mask=True)):
            with self.assertRaises(ValueError):
                learn_batches(**config, score=lambda *_, value=bad: value)
