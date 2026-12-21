"""Exact high-water decisions, universal prefix certificates and nested costs."""

from bisect import bisect_right
from dataclasses import FrozenInstanceError
from functools import lru_cache
from itertools import accumulate, product
import unittest

import numpy as np

from src.peak import PeakOffer, audit_peaks


POLICIES = ("lazy", "commit", "eager", "complete")


def census(rows, sizes, order):
    """Compare each challenger directly against every earlier admitted model."""
    offsets = tuple(accumulate(sizes, initial=0))
    scores = [
        [sum(bits[offsets[g] : offsets[g + 1]]) for g in range(len(sizes))]
        for bits in rows
    ]
    admitted = [0]
    answer = []
    for i in range(1, len(rows)):
        failed = next(
            (
                g for g in order
                if any(100 * (scores[j][g] - scores[i][g]) > 3 * sizes[g] for j in admitted)
            ),
            None,
        )
        if failed is None:
            admitted.append(i)
        answer.append(("ship" if failed is None else "block", failed, str(admitted[-1])))
    return tuple(answer)


@lru_cache(maxsize=4096)
def completions(visible, sizes, order):
    """Recompute the full decision path under every assignment of unread bits."""
    paths = set()
    width = sum(sizes)
    for assignment in product((0, 1), repeat=visible.count(None)):
        free = iter(assignment)
        row = tuple(next(free) if x is None else x for x in visible)
        rows = [row[i : i + width] for i in range(0, len(row), width)]
        paths.add(census(rows, sizes, order))
    return paths


class Peak(unittest.TestCase):
    def compare(self, rows, sizes, batch, task_order=None, *, exhaust=False):
        order = task_order or tuple(sorted(range(len(sizes)), key=sizes.__getitem__))
        oracle = census(rows, sizes, order)
        offsets = tuple(accumulate(sizes, initial=0))
        arrays = np.asarray(rows, dtype=bool)
        histories = {}
        snapshots = {}
        for policy in POLICIES:
            seen = [[0] * len(sizes) for _ in rows]
            calls = []

            def choose(incumbent, prior):
                i = len(calls)
                self.assertEqual(prior, tuple(x[0] for x in oracle[:i]))
                self.assertEqual(incumbent, oracle[i - 1][2] if i else "0")
                calls.append([])
                return str(i + 1)

            def score(model, ids):
                i = int(model)
                self.assertLessEqual(i, len(calls))
                self.assertEqual(ids.dtype, np.int64)
                self.assertFalse(ids.flags.writeable)
                g = bisect_right(offsets, int(ids[0])) - 1
                start = offsets[g] + seen[i][g]
                stop = min(start + batch, offsets[g + 1])
                self.assertEqual(ids.tolist(), list(range(start, stop)))
                seen[i][g] += len(ids)
                calls[-1].append((i, g, len(ids)))
                return arrays[i, ids]

            records = audit_peaks(
                sizes, "0", len(rows) - 1, choose, score,
                policy=policy, task_order=task_order, batch=batch,
            )
            self.assertIsInstance(records, tuple)
            self.assertEqual(len(records), len(oracle))
            paid = [[0] * len(sizes) for _ in rows]
            for t, (record, requests) in enumerate(zip(records, calls, strict=True), 1):
                self.assertIsInstance(record, PeakOffer)
                self.assertEqual(record.challenger, str(t))
                vote = record.decision, record.failed_task, record.next_incumbent
                self.assertEqual(vote, oracle[t - 1])
                self.assertEqual(record.paid, sum(n for _, _, n in requests))
                for i, g, n in requests:
                    paid[i][g] += n
                self.assertEqual(record.depths, tuple(map(tuple, paid[: t + 1])))
                if exhaust:
                    visible = tuple(
                        rows[i][offsets[g] + k] if k < paid[i][g] else None
                        for i in range(t + 1)
                        for g, n in enumerate(sizes)
                        for k in range(n)
                    )
                    self.assertEqual(completions(visible, sizes, order), {oracle[:t]})
            histories[policy] = records
            snapshots[policy] = calls
        # All item sequences are natural prefixes by construction above.
        # Compare the actual acquired sets at each offer, not just bill totals.
        for lo, hi in zip(POLICIES, POLICIES[1:]):
            for a, b in zip(histories[lo], histories[hi], strict=True):
                for x, y in zip(a.depths, b.depths, strict=True):
                    self.assertTrue(all(m <= n for m, n in zip(x, y, strict=True)))
        return histories, snapshots

    def test_all_three_model_two_task_tables_and_unobserved_completions(self):
        for bits in product((0, 1), repeat=9):
            rows = (bits[:3], bits[3:6], bits[6:])
            self.compare(rows, (2, 1), 1, exhaust=True)
            self.compare(rows, (2, 1), 2, (0, 1), exhaust=True)

    def test_different_historical_leaders_and_three_percent_equality(self):
        # Both later challengers fit the latest incumbent on one task but
        # miss the peak for the other. One lost answer is allowed at N=34.
        def task(k):
            return [1] * k + [0] * (34 - k)

        rows = [task(x) + task(y) for x, y in ((34, 30), (33, 34), (32, 33), (34, 32), (33, 33))]
        for batch in (1, 7, 64):
            records, _ = self.compare(rows, (34, 34), batch)
            self.assertEqual([r.failed_task for r in records["lazy"]], [None, 0, 1, None])
            self.assertEqual([r.next_incumbent for r in records["lazy"]], ["1", "1", "1", "4"])

    def test_rejected_improvement_cannot_raise_a_peak(self):
        rows = [(1, 0, 1, 1), (1, 1, 0, 0), (1, 0, 1, 1)]
        records, _ = self.compare(rows, (2, 2), 1)
        for path in records.values():
            self.assertEqual([r.decision for r in path], ["block", "ship"])
            self.assertEqual(path[0].depths[1], path[1].depths[1])

    def test_commit_defers_earlier_tail_until_every_task_passes(self):
        rows = [(1, 0, 0, 0, 1, 1, 1, 0), (1,) * 4 + (0,) * 4, (1,) * 8]
        paths, log = self.compare(rows, (4, 4), 1)
        self.assertEqual(paths["complete"][0].depths[1], (4, 4))
        self.assertEqual(paths["eager"][0].depths[1], (4, 2))
        self.assertEqual(paths["commit"][0].depths[1], (1, 2))
        self.assertEqual(paths["commit"][0].paid, 11)
        self.assertEqual([g for _, g, _ in log["commit"][1]], [0, 1, 1, 1, 0, 0, 0, 1])
        self.assertEqual(paths["commit"][1].depths[2], (4, 4))

    def test_stale_ties_refine_oldest_unfinished_leader_only(self):
        # After two promotions both older models have [2,3]. The third
        # challenger forces the newer incumbent down to that same interval.
        # The first leader loses its last bit, the second reaches 3 exactly.
        a = (1, 1) + (0,) * 33
        b = a[:-1] + (1,)
        d = (1, 0, 1) + (0,) * 32
        paths, log = self.compare([a, b, a, d], (35,), 2)
        self.assertEqual(paths["lazy"][1].depths, ((34,), (34,), (2,)))
        self.assertEqual(log["lazy"][2][-3:], [(0, 0, 1), (1, 0, 1), (3, 0, 2)])
        self.assertEqual(paths["lazy"][2].depths, ((35,), (35,), (34,), (4,)))

    def test_task_order_zero_threshold_and_mutation_isolation(self):
        paths, _ = self.compare([(1, 1, 1), (0, 0, 0)], (2, 1), 1)
        self.assertTrue(all(path[0].failed_task == 1 for path in paths.values()))
        sizes, order = [2, 1], [0, 1]

        def choose(incumbent, past):
            sizes.clear()
            order.clear()
            return "b" if not past else ("c" if incumbent == "b" else "d")

        def score(model, ids):
            with self.assertRaises(ValueError):
                ids.flags.writeable = True
            return np.zeros(len(ids), dtype=bool)

        path = audit_peaks(sizes, "a", 2, choose, score, task_order=order)
        self.assertEqual([row.challenger for row in path], ["b", "c"])
        self.assertEqual([row.paid for row in path], [3, 3])
        self.assertEqual(path[-1].depths[-1], (0, 0))
        with self.assertRaises(FrozenInstanceError):
            path[0].decision = "block"

    def test_invalid_inputs_and_reused_names(self):
        args = dict(
            sizes=(1, 1), initial="a", offers=2, choose=lambda *_: "b",
            score=lambda _, ids: np.ones(len(ids), dtype=bool),
        )
        for invalid in (
            dict(sizes=()), dict(sizes=(0,)), dict(sizes=(True,)), dict(sizes=(2**63,)),
            dict(initial=" "), dict(offers=False), dict(offers=0), dict(batch=0), dict(batch=65),
            dict(batch=1.0), dict(task_order=[1, 1]), dict(task_order=[1]), dict(task_order=[0, 2]),
            dict(task_order=[0, True]), dict(task_order={0, 1}), dict(policy="auto"),
            dict(score=None), dict(choose=None),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                audit_peaks(**(args | invalid | {"offers": invalid.get("offers", 1)}))
        for bad in (None, 3, " ", "a", "b"):
            with self.assertRaisesRegex(ValueError, "identity"):
                audit_peaks(**(args | dict(choose=lambda _, past: bad if past else "b")))

    def test_invalid_scorer_aborts_without_retry(self):
        for response in (
            None, [True], np.array([1]), np.array([[True]]),
            np.array([], dtype=bool), np.ma.array([True], mask=[True]),
        ):
            calls = []

            def score(name, ids):
                calls.append(name)
                return response

            with self.assertRaisesRegex(ValueError, "Boolean"):
                audit_peaks([1], "a", 1, lambda *_: "b", score)
            self.assertEqual(calls, ["a"])
