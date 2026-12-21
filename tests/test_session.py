from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np

from scripts.missed import walk
from src.session import AuditPlan, UNRESOLVED


class Service(unittest.TestCase):
    def setUp(self):
        self.old = np.arange(2000) % 3 == 1
        self.plan = AuditPlan({"a": 800, "b": 1200}, self.old, attempts=4)

    def test_immutable_scoring_and_replay(self):
        old = self.old.copy()
        self.old[:] = False
        np.testing.assert_array_equal(self.plan.reference, old)
        ids = []

        def ask(batch):
            ids.extend(batch)
            return {k: not old[k] for k in reversed(batch)}

        r = self.plan.run(ask, seed=100)
        self.assertEqual(self.plan.kwargs["den"], 160)
        self.assertEqual(r.decision, "ship")
        self.assertEqual(r.requested, len(set(ids)))
        self.assertEqual(r.completed, len(ids))
        self.assertEqual(self.plan.replay(r), r)
        for damaged in (
            replace(r, requested=r.requested + 1),
            replace(r, transcript=r.transcript[1:]),
            replace(r, decision="block"),
            replace(r, seed=9),
        ):
            with self.assertRaises(ValueError):
                self.plan.replay(damaged)

    def test_unresolved_no_free_retries(self):
        blocked = self.plan.run(self.fail, max_items=127)
        self.assertEqual((blocked.decision, blocked.requested), (UNRESOLVED, 0))

        def fail(_):
            raise TimeoutError

        for ask in [
            fail,
            lambda ids: {i: 0 for i in ids},
            lambda ids: {i: True for i in ids[1:]},
            lambda ids: {str(i): True for i in ids},
        ]:
            r = self.plan.run(ask, seed=100)
            self.assertEqual((r.decision, r.requested, r.completed), (UNRESOLVED, 128, 0))
            with self.assertRaises(ValueError):
                self.plan.replay(r)
        t = iter([1, 3])
        r = self.plan.run(lambda ids: dict.fromkeys(ids, False), deadline=2, clock=lambda: next(t))
        self.assertEqual((r.decision, r.requested, r.completed), (UNRESOLVED, 128, 128))

    def test_irrelevant_group_does_not_shift_blocking_id(self):
        plan = AuditPlan({"no successes": 50, "new losses": 80}, np.arange(130) >= 50)
        r = plan.run(lambda ids: dict.fromkeys(ids, True), seed=4)
        self.assertEqual((r.decision, r.task), ("block", "new losses"))
        with self.assertRaises(ValueError):
            AuditPlan({"a": 0}, self.old)
        with self.assertRaises(ValueError):
            self.plan.run(self.fail, deadline=float("nan"))

    def test_deadline_during_final_decision(self):
        plan = AuditPlan({"single": 32}, np.ones(32, dtype=bool))
        for wrong in (False, True):
            with self.subTest(wrong=wrong):
                times = iter([1, 1, 3])
                result = plan.run(
                    lambda ids: dict.fromkeys(ids, wrong),
                    seed=7,
                    deadline=2,
                    clock=lambda: next(times),
                )
                self.assertEqual(
                    (result.decision, result.reason, result.task), (UNRESOLVED, "deadline", None)
                )
                self.assertEqual(
                    (result.requested, result.completed, len(result.transcript)), (32, 32, 1)
                )
        empty = AuditPlan({"single": 32}, np.zeros(32, dtype=bool))
        self.assertEqual(empty.run(self.fail, deadline=2, clock=lambda: 2).decision, UNRESOLVED)


class RecordedFailure(unittest.TestCase):
    def test_same_cost_and_outcome_do_not_excuse_mismatched_trace(self):
        file = Path(__file__).resolve().parents[1] / "results/checkpoints/dclm-baseline-750M-14.npz"
        case = dict(
            mode="next",
            ref=26250,
            step=27500,
            seed=994446897,
            method="routed",
            calls=6976,
            rounds=30,
            outcome="ship",
            reason="all_clear",
            task=-1,
        )
        for key, value in (
            ("method", "uniform"),
            ("rounds", 31),
            ("reason", "profile"),
            ("task", 4),
        ):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ArithmeticError, "cannot reconstruct"),
            ):
                walk(file, case | {key: value})
