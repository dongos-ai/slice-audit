"""Require limits to agree with prior purchases in the actual research driver."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.coverage_study import LEVELS, checked, partition, schedules
from scripts.decisions import evaluate


class CoverageStudy(unittest.TestCase):
    def test_nested_labels_and_singletons(self):
        for n in (1, 53, 127, 513, 1120, 3270):
            child = np.arange(n)
            for g in LEVELS.values():
                (labels,) = partition((n,), g)
                self.assertEqual(len(np.unique(labels)), min(g, n) if g else n)
                self.assertFalse(np.any((child[:-1] == child[1:]) & (labels[:-1] != labels[1:])))
                child = labels

    @patch("scripts.decisions.LAYOUT", {"first": 811, "second": 577})
    def test_every_extreme_row_equals_earlier_study(self):
        sizes = (811, 577)
        rng = np.random.default_rng(20266)
        hits = {
            str(i): rng.random(sum(sizes)) < p for i, p in enumerate((0.6, 0.61, 0.34, 0.86, 0.88))
        }
        args = (sizes, tuple(hits), hits, "test", 2)
        _, prior, paths = evaluate(*args)
        _, actual, bills = evaluate(*args, coverage=schedules(sizes))
        for name in ("fresh", "shared"):
            for before, after in ((prior, actual), (paths, bills)):
                self.assertEqual(
                    [r for r in before if r["policy"] == name],
                    [r for r in after if r["policy"] == name],
                )
        with self.assertRaises(ValueError):
            evaluate(*args, phases={}, coverage={})

    def test_incomplete_proposed_labels_fail(self):
        args = ([2], "a", 1, None, None)
        for bad in ((), ((1,),), ((1, 1),), [[1, 0]]):
            with patch(
                "scripts.coverage_study.audit_coverage",
                side_effect=lambda *a, **kw: kw["disclose"](bad),
            ):
                with self.assertRaises(ArithmeticError):
                    checked(*args, groups=partition((2,), 2), seeds=(3, 4))
        with patch("scripts.coverage_study.audit_coverage", return_value=[]):
            with self.assertRaises(ArithmeticError):
                checked(*args, groups=partition((2,), 2), seeds=(3, 4))
