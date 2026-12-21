"""Small, hand-checkable ledgers for both checkpoint cadences."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.checkpoint_stats import claim_checks, read_panel, summarize, write_csv
from src.releases import POLICIES


def fixture(short=False):
    """A loses 4 points twice but the other task always recovers the loss."""
    audits, outcomes = [], []
    runs = {"fineweb-edu-1B-4": [80, 77]}
    if not short:
        runs["dclm-baseline-750M-2"] = [80, 77, 73, 74, 76, 80, 83]
    for run, scores in runs.items():
        steps = list(range(1, len(scores)))
        modes = {
            "next": [(i - 1, i) for i in steps],
            "anchor": [(0, 1)] if len(steps) == 1 else [(0, 1), (0, 2), (0, 3), (0, 4), (5, 6)],
        }
        for mode, pairs in modes.items():
            for pos, (i, j) in enumerate(pairs):
                key = dict(run=run, mode=mode, ref=i + 1, step=j + 1)
                old, new = scores[i], scores[j]
                gross = False
                for name, a, b in (("x", old, new), ("y", 120 - old, 120 - new)):
                    outcomes.append(
                        dict(
                            **key,
                            task=name,
                            n=100,
                            correct=a,
                            lost=max(a - b, 0),
                            recovered=max(b - a, 0),
                        )
                    )
                    gross |= a - b > a // 20
                for method in POLICIES:
                    calls, errors = (200 if method == "fixed" else 160), 0
                    if method == "routed":
                        calls = 192 if len(steps) == 1 else (184 if j == 6 else 136)
                        errors = int(len(steps) == 1 or j == 2)
                    audits.append(
                        dict(
                            **key,
                            n=200,
                            late=int(2 * pos >= len(pairs)),
                            old=120,
                            new=120,
                            truth="block" if abs(old - new) >= 4 else "ship",
                            retention="block" if gross else "ship",
                            method=method,
                            trials=20,
                            errors=errors,
                            calls=calls * 20,
                            rounds=40,
                            p95=calls,
                        )
                    )
    return audits, outcomes


class CheckpointStats(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def inputs(self, audits, outcomes):
        write_csv(self.path / "edges.csv", audits)
        write_csv(self.path / "outcomes.csv", outcomes)

    def test_paired_resampling_and_error_denominators(self):
        self.inputs(*fixture())
        report = summarize(self.path, allow_partial=True)["next"]
        routed = report["methods"]["routed"]
        self.assertEqual(
            (report["edges"], report["net_blocks"], report["retention_only"]), (7, 2, 1)
        )
        self.assertEqual(report["net_blocks_with_nondecreasing_accuracy"], 2)
        self.assertEqual(routed["false_clear"]["trials"], 40)
        self.assertEqual(routed["false_clear"]["rate"], 0.025)
        self.assertFalse(routed["false_clear"]["below_cap"])
        self.assertEqual(routed["false_block"]["rate"], 0.01)
        self.assertEqual(routed["by_truth"]["block"]["mean_calls"], 136)
        self.assertEqual(routed["by_half"]["late"]["mean_calls"], (136 + 136 + 184) / 3)
        self.assertEqual(routed["by_half"]["early"]["edges"], 4)
        self.assertEqual(routed["mean_calls"], 1056 / 7)
        self.assertEqual(routed["trajectory_mean_calls"], 168)
        # Two trajectories have equal influence even though one is six times longer.
        reused = report["costs"]["reused"]["routed"]
        self.assertAlmostEqual(reused["saving_vs_uniform"], -0.05)
        self.assertEqual(reused["delta_vs_uniform"], -64)
        self.assertEqual(reused["ci95_vs_uniform"], [-0.2, 0.1])
        self.assertEqual(report["by_size"]["1B"]["saving_vs_uniform"], -0.2)
        self.assertEqual(report["leave_one_out"]["fineweb-edu"]["saving_vs_uniform"], 0.1)
        self.assertEqual(report["worst"]["delta_vs_uniform"], 32)
        self.assertFalse(report["claim"]["substantial"])

    def test_accounting_after_blocks_and_terminal_censoring(self):
        self.inputs(*fixture())
        report = summarize(self.path, allow_partial=True)
        self.assertEqual(report["anchor"]["edges"], 6)
        anchor = report["anchor"]["costs"]["cold"]["routed"]
        self.assertEqual(anchor["reference_calls"], 600)
        self.assertEqual(anchor["total_calls"], 1520)
        self.assertEqual(anchor["census_calls"], 1800)
        costs = report["next"]["costs"]
        self.assertEqual(costs["cold"]["routed"]["total_calls"], 1400 + 1056)
        self.assertEqual(costs["chain"]["routed"]["completion_calls"], 5 * (200 - 136))
        self.assertEqual(costs["chain"]["routed"]["total_calls"], 7 * 200 + 184 + 192)
        self.assertEqual(costs["chain_reused"]["routed"]["total_calls"], 5 * 200 + 184 + 192)
        self.assertEqual(costs["chain_complete"]["routed"]["total_calls"], 1800)
        self.assertEqual(costs["chain_complete"]["routed"]["saving_vs_census"], 0)
        self.assertEqual(costs["chain_complete"]["routed"]["saving_vs_uniform"], 0)
        self.assertEqual(costs["chain"]["routed"]["delta_vs_uniform"], 56)

    def test_empty_class_and_strict_thresholds(self):
        self.inputs(*fixture(short=True))
        with self.assertRaisesRegex(ValueError, "frozen panel"):
            summarize(self.path)
        report = summarize(self.path, allow_partial=True)["next"]
        routed = report["methods"]["routed"]
        self.assertIsNone(routed["false_clear"]["rate"])
        self.assertIsNone(routed["by_half"]["late"]["mean_calls"])
        primary = dict(saving_vs_uniform=0.04, ci95_vs_uniform=[0.01, 0.07])
        sizes = {"750M": primary, "1B": primary}
        clean = dict(false_block=dict(below_cap=True), false_clear=dict(below_cap=True))
        self.assertTrue(claim_checks(primary, sizes, clean, True)["substantial"])
        self.assertFalse(claim_checks(primary, sizes, routed, True)["substantial"])
        for change in (dict(saving_vs_uniform=0.03), dict(ci95_vs_uniform=[0, 0.08])):
            self.assertFalse(claim_checks(primary | change, sizes, clean, True)["substantial"])
        self.assertFalse(claim_checks(primary, sizes, clean, False)["substantial"])
        self.assertFalse(claim_checks(primary, {"1B": primary}, clean, True)["substantial"])

    def test_reorder_preserves_json_and_tables(self):
        audits, outcomes = fixture()
        self.inputs(audits, outcomes)
        first = summarize(self.path, allow_partial=True)
        paths = [self.path / name for name in ("summary.json", "runs.csv", "counterexamples.csv")]
        saved = [p.read_bytes() for p in paths]
        self.assertEqual(json.loads(saved[0]), first)
        with paths[1].open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2 * 5 * (5 + 2))
        with paths[2].open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 7 + 6)
        self.inputs(audits[::-1], outcomes[::-1])
        summarize(self.path, allow_partial=True)
        self.assertEqual(saved, [p.read_bytes() for p in paths])

    def test_reject_invalid_or_unpaired_ledgers(self):
        a, o = fixture()
        for audits, outcomes in [
            (a[:-1], o),
            (a + a[:1], o),
            (a, o[1:]),
            (a, o + o[:1]),
            (a, [o[0] | {"lost": 81}, *o[1:]]),
            (a, [o[0] | {"correct": 90}, *o[1:]]),
            *[
                ([a[0] | change, *a[1:]], o)
                for change in (
                    {"truth": "block"},
                    {"retention": "block"},
                    {"late": 1},
                    {"trials": 19},
                    {"errors": 21},
                    {"calls": 4001},
                    {"p95": 50},
                    {"method": "mystery"},
                    {"errors": 1},
                )
            ],
        ]:
            with self.subTest(first=audits[0], methods=len(audits), tasks=len(outcomes)):
                self.inputs(audits, outcomes)
                with self.assertRaises(ValueError):
                    read_panel(self.path, allow_partial=True)
        self.assertFalse((self.path / "summary.json").exists())
