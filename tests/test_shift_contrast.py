"""Unequal mixture sizes and asymmetric paired bills, without study data."""

import json
from random import Random
from statistics import fmean, quantiles
import unittest

from scripts.shift_contrast import summarize


def row(name, mix, cohort, size, large, robust, trained, offers=2):
    return dict(
        run=name,
        mix=mix,
        cohort=cohort,
        size=size,
        offers=offers,
        rejections=1,
        paid=dict(large=large, small=large * 2, robust=robust, preserve=large, trained=trained),
    )


class ShiftContrast(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row("b", "Beta", "transfer", "4M", 200, 250, 200),
            row("z", "Alpha", "fit", "4M", 100, 50, 40),
            row("a", "Alpha", "fit", "16M", 1000, 1000, 1050, offers=20),
            row("c", "Gamma", "earlier", "4M", 100, 90, 85),
        ]

    def test_equal_mixtures_and_unweighted_bills(self):
        report = summarize(self.rows, draws=7)
        primary = report["primary"]
        self.assertEqual(primary["mean"], 1 / 30)
        self.assertEqual(primary["pooled"], 10 / 1400)
        self.assertEqual(primary["paid"]["robust"], 1390)
        self.assertEqual([primary[k] for k in ("wins", "ties", "losses")], [2, 1, 1])
        self.assertEqual([primary[k] for k in ("runs", "n_mixtures", "offers")], [4, 3, 26])
        self.assertEqual(report["cohorts"]["fit"]["mean"], 0.25)
        self.assertEqual(report["excluding_fit"], report["omit"]["Alpha"])
        self.assertEqual(report["excluding_fit"]["mean"], -0.075)
        self.assertEqual(report["omit"]["Gamma"]["mean"], 0)
        self.assertEqual(report["sizes"]["16M"]["means"], {"Alpha": 0})
        self.assertEqual(report["sizes"]["4M"]["mean"], 7 / 60)
        variants = report["alternatives"]
        self.assertEqual(variants["preserve"]["ties"], 4)
        self.assertEqual(variants["small"]["mean"], -1)
        self.assertEqual(variants["trained"]["saved"], 25)
        self.assertAlmostEqual(variants["trained_vs_robust"]["mean"], (0.075 + 0.2 + 1 / 18) / 3)
        self.assertEqual(
            report["economics"],
            dict(gross=15, fee=1_764_124, floor=1_672_648, net=-1_764_109, net_at_floor=-1_672_633),
        )

    def test_bootstrap_uses_whole_pairs_in_mixture_order(self):
        # Alpha contributes its mean of 50% and zero even on repeated draws.
        values = [0.25, -0.25, 0.1]
        rng = Random(7)
        means = [fmean(values[rng.randrange(3)] for _ in range(3)) for _ in range(24)]
        q = quantiles(means, n=40, method="inclusive")
        report = summarize(self.rows, draws=24, seed=7)
        for actual, expected in zip(report["interval"], (q[0], q[-1]), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(report, summarize(self.rows[::-1], draws=24, seed=7))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_exact_threshold_and_single_cluster(self):
        first = row("first", "X", "fit", "4M", 100, 99, 99)
        second = row("second", "X", "fit", "4M", 100, 97, 97)
        result = summarize([first, second], draws=3)
        self.assertEqual(result["interval"], [0.02, 0.02])
        self.assertFalse(result["above_2pct"])
        self.assertEqual(result["omit"], {})
        self.assertIsNone(result["excluding_fit"])
        self.assertTrue(summarize([second], draws=3)["above_2pct"])

    def test_reject_bad_input_without_discarding_the_row(self):
        x = self.rows[0]
        for patch in (
            {"cohort": "unknown"},
            {"run": "a"},
            {"size": ""},
            {"mix": "Alpha"},
            {"paid": dict(x["paid"], robust=True)},
            {"paid": dict(x["paid"], large=0)},
            {"paid": dict(x["paid"], oracle=15)},
            {"paid": {"large": 1}},
            {"rejections": 3},
            {"offers": False},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize([dict(x, **patch), *self.rows[1:]], draws=2)
        for rows, draws in (([], 1), ([x], True), ([x], 0)):
            with self.assertRaises(ValueError):
                summarize(rows, draws=draws)
