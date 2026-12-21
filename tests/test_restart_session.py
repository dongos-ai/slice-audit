"""Hand-priced two-task receipts with a rejection between approvals."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.restart_session import check_order
from src.record_session import RecordSession


def ledger(first):
    depths = [[3, 2], [3, 2]]
    failed = [3, 0] if first == 0 else [0, 2]
    return [
        dict(decision="ship", failed_task=None, paid=10, depths=depths, switches=1),
        dict(
            decision="block",
            failed_task=first,
            paid=sum(failed),
            depths=depths + [failed],
            switches=1,
        ),
        dict(
            decision="ship", failed_task=None, paid=5, depths=depths + [failed, [3, 2]], switches=1
        ),
    ]


class TestRestartSession(unittest.TestCase):
    def run_case(self, rows, order=(0, 1)):
        hits = np.array(
            [[1, 0, 0, 1, 0], [1, 1, 0, 1, 0], [1, 0, 0, 0, 0], [1, 1, 0, 1, 1]], dtype=bool
        )
        return check_order((3, 2), "abcd", hits, order, 2, rows, suite="test")

    def test_restarts_preserve_promotions_cleanup_and_first_failure(self):
        for first in (0, 1):
            t = self.run_case(ledger(first), (first, 1 - first))
            self.assertGreater(t.pop("largest_bytes"), 0)
            self.assertEqual(
                t, dict(runs=1, offers=3, restores=4, calls=11 - first, paid=18 - first, switches=3)
            )

    def test_changed_ledger_rejected(self):
        for key, value in (
            ("paid", 2),
            ("failed_task", False),
            ("decision", "ship"),
            ("switches", 2),
        ):
            rows = ledger(0)
            rows[1][key] = value
            with self.assertRaisesRegex(ValueError, "ledger"):
                self.run_case(rows)
        rows = ledger(0)
        rows[-1]["depths"][2][:] = [1, 2]
        with self.assertRaisesRegex(ValueError, "ledger"):
            self.run_case(rows)

    def test_same_width_reordered_ids_fail(self):
        original = RecordSession.offer

        def changed(session, name, score):
            return original(session, name, lambda model, ids: score(model, ids[::-1]))

        with (
            patch.object(RecordSession, "offer", changed),
            self.assertRaisesRegex(ValueError, "request order"),
        ):
            self.run_case(ledger(0))
