"""A boundary restart must preserve the Record scorer's exact request stream."""

from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
import unittest

import numpy as np

from src.peak import audit_peaks
from src.record_session import RecordSession


def resume(session):
    data = session.to_bytes()
    restored = RecordSession.from_bytes(data, suite=session.suite)
    if data != restored.to_bytes():
        raise AssertionError("snapshot did not round trip")
    return restored


class TestRecordSession(unittest.TestCase):
    def compare(self, sizes, rows, batch, order=None):
        matrix = np.array(rows, dtype=bool)
        log = []

        def score(name, ids):
            self.assertEqual(ids.dtype, np.int64)
            self.assertFalse(ids.flags.writeable)
            log.append((name, ids.tolist()))
            return matrix[int(name), ids]

        options = dict(batch=batch, task_order=order)
        reference = audit_peaks(
            sizes,
            "0",
            len(matrix) - 1,
            lambda _, past: str(len(past) + 1),
            score,
            policy="record",
            **options,
        )
        expected, log = log, []
        session = resume(RecordSession(sizes, "0", suite="test", **options))
        self.assertIsNone(session.thresholds)
        accepted = [0]
        spans = tuple(pairwise(accumulate(sizes, initial=0)))
        for i, ref in enumerate(reference, 1):
            row = session.offer(str(i), score)
            for field in ("challenger", "decision", "next_incumbent", "failed_task", "paid"):
                self.assertEqual(getattr(row, field), getattr(ref, field))
            self.assertEqual(row.depths, ref.depths[-1])
            session = resume(session)
            self.assertEqual(session.incumbent, ref.next_incumbent)
            self.assertEqual(session.paid, sum(map(sum, ref.depths)))
            self.assertEqual(session.offers, i)
            if row.decision == "ship":
                accepted.append(i)
            self.assertEqual(
                session.thresholds,
                tuple(
                    max(0, max(int(matrix[j, a:b].sum()) for j in accepted) - 3 * (b - a) // 100)
                    for a, b in spans
                ),
            )
        self.assertEqual(log, expected)

    def test_all_tiny_trajectories_with_restart_after_every_offer(self):
        for rows in product(tuple(product((0, 1), repeat=3)), repeat=3):
            self.compare((2, 1), rows, 2)

    def test_clipping_task_leaders_rejections_and_cleanup(self):
        sizes = (35, 2, 67)
        counts = [(0, 0, 0), (1, 0, 2), (35, 1, 58), (34, 2, 63), (33, 2, 67), (35, 2, 61)]
        rows = [
            [k < c for n, c in zip(sizes, totals, strict=True) for k in range(n)]
            for totals in counts
        ]
        for batch in (1, 7, 64):
            self.compare(sizes, rows, batch)
            self.compare(sizes, rows, batch, (2, 0, 1))

    def test_restart_does_not_turn_peaks_into_local_comparisons(self):
        hits = {"a": 100, "b": 97, "c": 94}

        def score(model, ids):
            return ids < hits[model]

        session = RecordSession((100,), "a", suite="v1")
        self.assertEqual(session.offer("b", score).decision, "ship")
        del hits["a"]
        restored = resume(session)
        self.assertEqual(restored.offer("c", score).decision, "block")
        self.assertEqual(restored.thresholds, (97,))
        reset = RecordSession((100,), "b", suite="v1")
        self.assertEqual(reset.offer("c", score).decision, "ship")
        for name in ("a", "b", "c"):
            with self.assertRaises(ValueError):
                resume(restored).offer(name, lambda *_: self.fail("duplicate purchase"))

    def test_rollback_on_initial_and_late_promotion_failure(self):
        session = RecordSession((3, 3), "a", suite="v1", batch=1)
        start = session.to_bytes()

        def flaky(model, ids):
            if ids[0] == 4:
                raise TimeoutError("lost the second task")
            return ids >= 0

        with self.assertRaises(TimeoutError):
            session.offer("b", flaky)
        self.assertEqual(start, session.to_bytes())
        session.offer("b", lambda model, ids: ids % 3 == 0)
        self.assertEqual(session.thresholds, (1, 1))
        committed = session.to_bytes()
        # Both tasks have already passed and cleanup on task zero is done.
        with self.assertRaises(TimeoutError):
            session.offer("c", flaky)
        self.assertEqual(committed, session.to_bytes())
        self.assertEqual(session.offer("c", lambda model, ids: ids >= 0).paid, 6)
        self.assertEqual(session.thresholds, (3, 3))

    def test_bad_replies_and_nested_operations_fail_closed(self):
        session = RecordSession((2,), "a", suite="v1")
        start = session.to_bytes()

        def resize(model, ids):
            ids.dtype = np.int32
            return ids >= 0

        for scorer in (
            None,
            resize,
            lambda _, ids: ids,
            lambda _, ids: np.ones(1, bool),
            lambda _, ids: np.ma.array(ids >= 0, mask=[True, False]),
        ):
            with self.assertRaises(ValueError):
                session.offer("b", scorer)
            self.assertEqual(start, session.to_bytes())
        for nested in (session.to_bytes, lambda: session.offer("c", resize)):
            with self.assertRaises(RuntimeError):
                session.offer("b", lambda *_: nested())
            self.assertEqual(start, session.to_bytes())

    def test_snapshot_requires_identity_integrity_and_valid_structure(self):
        session = RecordSession((34,), "α", suite="v1")
        session.offer("β", lambda model, ids: ids >= 0)
        data = session.to_bytes()
        with self.assertRaises(ValueError):
            RecordSession.from_bytes(data, suite="v2")
        for damaged in (
            b"",
            b"[]",
            b"{}",
            data[:-1],
            data + b" ",
            data.decode("ascii"),
            data.replace(b'"thresholds":[33]', b'"thresholds":[32]'),
        ):
            with self.assertRaises(ValueError):
                RecordSession.from_bytes(damaged, suite="v1")

        def encode(value):
            return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")

        for change in (
            {"models": []},
            {"models": ["α", "α"]},
            {"models": ["α"]},
            {"incumbent": "γ"},
            {"thresholds": []},
            {"thresholds": [True]},
            {"thresholds": [34]},
            {"thresholds": None},
            {"thresholds": [-1]},
            {"incumbent": "α", "thresholds": [0]},
            {"paid": 67},
            {"paid": 69},
            {"schema": 1},
            {"task_order": None},
            {"extra": True},
            {"batch": 0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                state = json.loads(data)["state"] | change
                damaged = encode({"state": state, "sha256": sha256(encode(state)).hexdigest()})
                RecordSession.from_bytes(damaged, suite="v1")

    def test_frozen_inputs_and_invalid_configuration(self):
        sizes, order = [4, 2], [0, 1]
        session = RecordSession(sizes, "a", suite="v1", task_order=order)
        sizes.reverse()
        order.reverse()
        self.assertEqual(session.sizes, (4, 2))
        self.assertEqual(session.task_order, (0, 1))
        for key, value in (
            ("initial", ""),
            ("suite", " "),
            ("sizes", []),
            ("sizes", {1, 2}),
            ("sizes", [True]),
            ("sizes", [2**63]),
            ("batch", True),
            ("batch", 65),
            ("task_order", [1, 1]),
            ("task_order", [0]),
            ("task_order", {0, 1}),
        ):
            with self.assertRaises(ValueError):
                RecordSession(**({"sizes": sizes, "initial": "a", "suite": "v1"} | {key: value}))
