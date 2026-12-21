"""Check the constructed witness and the viewer's input guards without a panel run."""

import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import coverage_view as view


class Witness(unittest.TestCase):
    def test_fixed_menu_and_prefix_accounting(self):
        example = view.witness()
        hidden = np.random.default_rng([519, 0]).permutation(2048)
        group = example["chosen"]
        self.assertEqual(group, 3)
        self.assertEqual(2048 * 3 // 100 + 1, 62)
        prefixes = []
        for key, seed, slots, errors, calls, verdict in (
            ("old", 327, 1, 1, 256, "ship"),
            ("renewed", 813, 12, 11, 2048, "block"),
        ):
            # Derive membership directly from group counts and hidden ranks.
            # This needs neither the viewer's queue nor its interleaving code.
            plan = np.random.default_rng([seed, 0]).permutation(2048)[:256] // 64
            counts = np.bincount(plan, minlength=32).tolist()
            selected = [hidden[hidden // 64 == g][:n].tolist() for g, n in enumerate(counts)]
            prefixes.append({i for items in selected for i in items})
            row = example[key]
            self.assertEqual(row["counts"], counts)
            self.assertEqual(row["counts"][group], slots)
            self.assertEqual(row["items"], selected[group])
            self.assertEqual(sum(i % 64 < 62 for i in row["items"]), errors)
            self.assertEqual(
                (row["errors"], row["calls"], row["verdict"]), (errors, calls, verdict)
            )
            self.assertEqual(row["hits"], len(prefixes[0] & prefixes[-1]))
        self.assertEqual(example["old"]["counts"].index(min(example["old"]["counts"])), group)
        self.assertEqual(example["old"]["items"], [218])
        self.assertEqual(example["renewed"]["items"][-1], 255)
        self.assertEqual(example["renewed"]["hits"], 207)

    def test_changed_suffix_or_logged_id_order_fails(self):
        original = view.audit_coverage

        def tampered(sizes, initial, offers, choose, score, *, disclose, **kwargs):
            def report(words):
                word = words[0]
                if change == "suffix":
                    word = word[:-1] + ((word[-1] + 1) % 32,)
                disclose((word,))

            def ask(model, ids):
                # Preserve the actual replies but reverse the logged requests.
                if model == change:
                    return score(model, ids[::-1])[::-1]
                return score(model, ids)

            return original(sizes, initial, offers, choose, ask, disclose=report, **kwargs)

        for change, reason in (
            ("suffix", "unexpected group word"),
            ("reference", "wrong first audit"),
            ("3", "wrong second audit"),
        ):
            with self.subTest(change=change), patch.object(view, "audit_coverage", tampered):
                with self.assertRaisesRegex(ValueError, reason):
                    view.witness()

    def test_changed_stop_with_the_same_verdict_fails(self):
        original = view._paired

        def wrong_cost(*args, **kwargs):
            vote = original(*args, **kwargs)
            return replace(vote, calls=vote.calls - 1) if vote.outcome == target else vote

        for target, reason in (("ship", "illustrative miss"), ("block", "corrected result")):
            with self.subTest(target=target), patch.object(view, "_paired", wrong_cost):
                with self.assertRaisesRegex(ValueError, reason):
                    view.witness()


class EvidenceSchema(unittest.TestCase):
    """Detached synthetic panel with a single wrong verdict and equal base bills."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        arms = ("fresh", "g512", "g128", "g32", "g8", "shared")
        self.bills = [
            dict(
                run=f"fixture-{i:02d}",
                mixture="fixture",
                size="fixture",
                policy=arm,
                paid=32 * 4000 * (i + 9),
                fresh=32 * 4000 * (i + 9),
                saving=0.0,
            )
            for i in range(1, 19)
            for arm in arms
        ]
        self.paths = []
        for r in self.bills:
            i = int(r["run"].split("-")[-1])
            offers = 28 if i <= 14 else 27
            for rep in range(32):
                miss = int(i == 1 and rep == 0 and r["policy"] == "g32")
                self.paths.append(dict(
                    run=r["run"], rep=rep, policy=r["policy"], offers=offers,
                    census=13598 * (offers + 1), paid=r["paid"] // 32, reuse=128,
                    false_clear=miss, false_block=0, other_reference=miss,
                    final=99 - miss, oracle_final=99,
                ))
        self.policies = {}
        for arm in arms:
            miss = int(arm == "g32")
            self.policies[arm] = dict(
                paths=576, paid=32 * 4000 * sum(range(10, 28)), reuse=128 * 576,
                false_clear=miss, false_block=0, other_reference=miss, any_error=miss,
                wrong_final=miss, wins=0, mean=0.0, lo=0.0, hi=0.0, min=0.0, max=0.0,
            )
        self.summary = dict(runs=18, offers=500, checkpoints=518, policies=self.policies)

    def load(self):
        (self.root / "summary.json").write_text(json.dumps(self.summary), encoding="utf8")
        for name, rows in (("runs", self.bills), ("paths", self.paths)):
            with (self.root / f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return view.evidence(self.root)

    def test_display_order_and_theoretical_endpoints(self):
        rows = self.load()
        self.assertEqual([r["name"] for r in rows], ["1", "8", "32", "128", "512", "Every item"])
        self.assertEqual((rows[0]["hits"], rows[-1]["hits"]), (256, 256 * 256 / 2048))
        self.assertEqual([r["any_error"] for r in rows], [0, 0, 1, 0, 0, 0])

    def test_whole_run_bootstrap_and_wider_interval_with_correct_mean(self):
        # Vary run sizes so pooling scores yields a different mean.
        sample = [r for r in self.bills if r["policy"] == "g32"]
        savings = np.array([0.5] * 9 + [-0.25] * 9)
        charges = {}
        for r, saving in zip(sample, savings, strict=True):
            r.update(saving=float(saving), paid=int(r["fresh"] * (1 - saving)))
            charges[r["run"]] = r["paid"] // 32
        for r in self.paths:
            if r["policy"] == "g32":
                r["paid"] = charges[r["run"]]
        indices = np.random.default_rng(904103).integers(0, 18, (10000, 18))
        lo, hi = np.quantile(savings[indices].mean(axis=1), [0.025, 0.975])
        g32 = self.policies["g32"]
        g32.update(
            paid=sum(r["paid"] for r in sample), wins=9, mean=0.125, lo=float(lo), hi=float(hi),
            min=-0.25, max=0.5,
        )
        self.assertEqual(self.load()[2]["mean"], 0.125)
        g32.update(lo=-1.0, hi=1.0)
        with self.assertRaisesRegex(ValueError, "contrast"):
            self.load()

    def test_wrong_error_direction_counts_and_type(self):
        for changes in (
            dict(false_clear=0, false_block=1),
            dict(false_clear=True),
            dict(any_error=0),
            dict(wrong_final=0),
            dict(other_reference=0),
            dict(reuse=0),
        ):
            with self.subTest(changes=changes), patch.dict(self.policies["g32"], changes):
                with self.assertRaisesRegex(ValueError, "billing or errors"):
                    self.load()

    def test_path_identity_and_costs_must_match_run_totals(self):
        first, second = self.paths[:2]
        for changes, why in (
            (dict(rep=second["rep"]), "unexpected path"),
            (dict(rep=32), "unexpected path"),
            (dict(offers=29), "path panel"),
            (dict(false_clear=-1), "invalid false_clear"),
            (dict(false_block=30), "path counts"),
            (dict(paid=first["paid"] + 2), "path billing"),
            (dict(false_block=1), "billing or errors"),
        ):
            with self.subTest(changes=changes), patch.dict(first, changes):
                with self.assertRaisesRegex(ValueError, why):
                    self.load()
        self.paths.pop()
        with self.assertRaisesRegex(ValueError, "missing paths"):
            self.load()

    def test_run_identity_and_fresh_baseline_must_match(self):
        a, b = [r for r in self.bills if r["policy"] == "shared"][:2]
        for run, message in ((b["run"], "duplicate or absent run"), ("substitute", "run identity")):
            with patch.dict(a, run=run), self.assertRaisesRegex(ValueError, message):
                self.load()
        # Swapping entire bills preserves every marginal total and saving.
        for key in ("paid", "fresh"):
            a[key], b[key] = b[key], a[key]
        with self.assertRaisesRegex(ValueError, "wrong fresh denominator"):
            self.load()

    def test_partial_or_inconsistent_evidence_fails(self):
        shared = self.policies["shared"]
        for target, changes, message in (
            (self.summary, dict(checkpoints=517), "panel"),
            (self.policies, dict(extra={}), "policies"),
            (self.bills[0], dict(paid=0), "incomplete fresh panel"),
            (self.bills[1], dict(saving=0.2), "run saving"),
            (self.bills[1], dict(mixture="altered"), "run identity"),
            (shared, dict(paths=575), "billing"),
            (shared, dict(paid=shared["paid"] + 1), "billing"),
            (shared, dict(mean=0.1, hi=0.2), "contrast"),
            (shared, dict(lo=0.1), "contrast"),
        ):
            with self.subTest(changes=changes), patch.dict(target, changes):
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_bad_template_fails_before_either_output(self):
        self.load()
        template = self.root / "coverage_view.html"
        dest = self.root / "viewer.html"
        with patch.object(view, "__file__", str(template.with_suffix(".py"))):
            for count in (0, 2):
                template.write_text("__COVERAGE_DATA__" * count, encoding="utf8")
                with self.assertRaisesRegex(ValueError, "missing data slot"):
                    view.write(self.root, dest)
                self.assertFalse(dest.exists())
                self.assertFalse((self.root / "figure.svg").exists())


if __name__ == "__main__":
    unittest.main()
