"""Independently check reference drift, sample weights and directions of error."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.decisions import aggregate, effect, evaluate, POLICIES
from src.difference import PairResult
from src.incumbent import Offer


class IncumbentReports(unittest.TestCase):
    @patch("scripts.decisions.LAYOUT", {"a": 2, "b": 3})
    def test_complete_small_censuses_follow_the_truth(self):
        keys = ("1", "2", "3", "4")
        sizes = (2, 3)
        hits = {
            key: np.array(row, dtype=bool)
            for key, row in zip(
                keys,
                ([1, 1, 1, 1, 1], [1, 0, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]),
                strict=True,
            )
        }
        oracle, rows, paths = evaluate(sizes, keys, hits, "small", 2)
        self.assertEqual([r["ref"] for r in oracle], ["1", "1", "3"])
        self.assertEqual([r["truth"] for r in oracle], ["block", "ship", "block"])
        self.assertEqual(len(rows), 2 * len(POLICIES) * 3)
        for r in paths:
            self.assertEqual(r["paid"], 20)
            self.assertEqual(r["reuse"], 10)
            self.assertEqual(r["final"], "3")
            self.assertFalse(r["false_clear"] or r["false_block"] or r["other_reference"])
        # Test aggregation with a matching replication count and suite size.
        with patch("scripts.decisions.REPS", 2):
            runs, summary = aggregate([(Path("small.npz"), "mini", "tiny")], oracle, paths)
        self.assertEqual(summary["longest_rejection_streak"], 1)
        self.assertEqual(summary["oracle_blocks"], 2)
        self.assertEqual(runs[0]["steps"], 4)
        self.assertEqual(summary["forced"]["lo"], 0)
        self.assertFalse(summary["material"])

    @patch("scripts.decisions.LAYOUT", {"a": 2})
    def test_wrong_choice_changes_next_comparison(self):
        # A perfect incumbent blocks B. C ties B but would be blocked by A.
        # Force only the two actual decisions. Forced paths still use the unmodified auditor.
        keys = ("1", "2", "3")
        hits = {
            str(i): np.array(row, dtype=bool) for i, row in enumerate(([1, 1], [1, 0], [0, 1]), 1)
        }

        def wrong_decisions(sizes, initial, n, choose, score, **opts):
            score("1", np.arange(2))
            score("2", np.arange(2))
            score("3", np.arange(2))
            r = PairResult("ship", -1, 1, (2,), 2, "count")
            return (Offer("1", "2", r, 2, "2"), Offer("2", "3", r, 0, "3"))

        with patch("scripts.decisions.audit_offers", wrong_decisions):
            _, _, paths = evaluate((2,), keys, hits, "small", 1)
        for r in paths:
            forced = r["policy"].startswith("oracle_")
            self.assertEqual(r["false_clear"], 0 if forced else 1)
            self.assertEqual(r["other_reference"], 0 if forced else 1)
            self.assertEqual(r["final"], "1" if forced else "3")
            self.assertEqual(r["oracle_final"], "1")

    def test_bootstrap_unit_is_one_run(self):
        rows = [dict(mixture="x", size="a", live=0.5), dict(mixture="y", size="a", live=-0.25)]
        ans = effect(rows, "live")
        self.assertEqual(ans["mean"], 0.125)
        self.assertEqual(ans["by_size"], {"a": 0.125})
        self.assertEqual(ans["lo"], -0.25)
        self.assertEqual(ans["hi"], 0.5)
