"""Tiny one-task restart archives, including incumbents surviving rotations."""

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_chains
import verify_decisions as v
import verify_restarts as verify


# The last group is short for Fours and Eights. The suffix of Once must
# reproduce the old shared draw, not the fresh draw at index one.
MARKERS = {
    "fresh": tuple(range(10)),
    "pairs": (0, 0, 2, 2, 4, 4, 6, 6, 8, 8),
    "fours": (0, 0, 0, 0, 4, 4, 4, 4, 8, 8),
    "eights": (0,) * 8 + (8,) * 2,
    "once": (0,) + ("all",) * 9,
    "shared": ("all",) * 10,
    "limited": ("all",) * 10,
}


def originals(rows):
    return [r for r in rows if r["policy"] in ("fresh", "shared", "limited")]


def write_table(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Rotations(unittest.TestCase):
    def setUp(self):
        suite = patch.multiple(
            v, N=124, SIZES=(124,), TASKS={"task": 124}, LIMIT=(4,), OFFSETS=(0, 124),
            HEADER=v.HEADER[:15] + ["task"], REPS=1,
        )
        suite.start()
        self.addCleanup(suite.stop)
        sizes = patch.object(verify_chains, "SIZES", (124,))
        sizes.start()
        self.addCleanup(sizes.stop)
        self.keys = tuple(range(100, 111))
        good, bad = bytes([1]) * 124, bytes(124)
        self.hits = [good] + [bad] * 8 + [good, bad]
        self.orders = {
            m: verify_chains.permutation("release/trial", 0, 0, m) for m in (*range(10), "all")
        }
        self.ledger = {}
        for policy, markers in MARKERS.items():
            rows, cache = [], set()
            for i, marker in enumerate(markers):
                # A loss of all 64 observed answers is a certain veto even
                # if the remaining 60 are fixed. The exact tie needs all 124.
                ship = i == 8
                depth = 124 if ship else 64
                items = set(self.orders[marker][:depth])
                reuse = len(cache & items)
                outcome = "ship" if ship else "block"
                row = dict(
                    run="trial", rep=0, policy=policy, offer=i, ref=100 if i <= 8 else 109,
                    step=101 + i, truth=outcome, decision=outcome, group=-1 if ship else 0,
                    reason="count", rounds=2 if ship else 1, reference=depth - reuse,
                    candidate=depth, paid=2 * depth - reuse, reuse=reuse, task=depth,
                )
                rows.append({k: str(x) for k, x in row.items()})
                cache = items if ship else cache | items
            self.ledger[policy] = rows

    def rows(self, count=10):
        return [row for rows in self.ledger.values() for row in rows[:count]]

    def replay(self, count=10, *, exact=False):
        return verify.check_run(
            "trial", self.keys[:count + 1], self.hits[:count + 1], iter(self.rows(count)),
            iter(originals(self.rows(count))), exact=exact, reps=1,
        )

    def test_rotations_retain_answers_without_resetting_risk(self):
        with (
            patch.object(v, "draw", wraps=v.draw) as draw,
            patch.object(v, "exact_votes", wraps=v.exact_votes) as votes,
        ):
            bills = self.replay(exact=True)
        self.assertEqual(bills, self.replay())
        self.assertCountEqual([c.args[2] for c in draw.call_args_list], [*range(10), "all"])
        limits = [c.args[3] for c in votes.call_args_list]
        self.assertEqual(limits.count([400, 400 * 2048]), 9)
        self.assertTrue(all(ds in ([400], [400, 400 * 2048]) for ds in limits))
        for bill in bills:
            # Model 100 and its replacement 109 were each completely scored.
            # All nine rejected models were charged 64 questions each.
            self.assertEqual(bill["paid"], 2 * 124 + 9 * 64)
            self.assertEqual((bill["final"], bill["oracle_final"]), (109, 109))
            self.assertEqual(bill["other_reference"], 0)
            self.assertEqual(self.ledger[bill["policy"]][9]["reuse"], "64")

    def test_known_prefix_and_wrong_reference_rejected(self):
        row = self.ledger["pairs"][1]
        row.update(reuse="63", reference="1", paid="65")
        with self.assertRaisesRegex(ValueError, "retained prefix"):
            self.replay()
        row.update(reuse="64", reference="0", paid="64", ref="101")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.replay()

    def test_feasible_but_false_intersection_needs_exact_mode(self):
        row = self.ledger["once"][1]
        overlap = int(row["reuse"]) - 1
        row.update(reuse=str(overlap), reference=str(64 - overlap), paid=str(128 - overlap))
        self.replay(2)
        with self.assertRaisesRegex(ValueError, "fresh reuse"):
            self.replay(2, exact=True)

    def test_erroneous_live_promotion_changes_reference(self):
        # A constructed ledger exercises the quick path after a possible
        # false clearance. The seed-specific check must reject that vote.
        self.hits[2] = bytes([1]) * 120 + bytes(4)
        first, second = self.ledger["fresh"][1:3]
        first.update(decision="ship", reason="wealth", group="-1")
        reuse = len(set(self.orders[1][:64]) & set(self.orders[2][:64]))
        second.update(ref="102", reuse=str(reuse), reference=str(64 - reuse), paid=str(128 - reuse))
        bill = self.replay(3)[0]
        self.assertEqual((bill["false_clear"], bill["other_reference"]), (1, 1))
        self.assertEqual((bill["final"], bill["oracle_final"]), (102, 100))
        with self.assertRaisesRegex(ValueError, "exact audit"):
            self.replay(3, exact=True)

    def test_savings_use_runs_not_pooled_scores(self):
        # Two unequal bills with a 25% saving followed by a 10% overrun.
        base = self.replay(2)
        small = [r | {"paid": 75 if r["policy"] == "once" else 100} for r in base]
        large = [r | {"paid": 1100 if r["policy"] == "once" else 1000} for r in base]
        _, summary = verify.summarize(
            [("a", "mix", "1B", 3, small), ("b", "mix", "1B", 3, large)]
        )
        row = summary["policies"]["once"]
        self.assertEqual((row["paid"], row["wins"]), (1175, 1))
        self.assertAlmostEqual(row["mean"], 0.075)
        self.assertAlmostEqual(row["lo"], -0.1)
        self.assertAlmostEqual(row["hi"], 0.25)

    def test_full_archive_controls_and_summary(self):
        bills = self.replay(2)
        details, report = verify.summarize([("trial", "mix", "1B", 3, bills)])
        base = bills[0]["paid"]
        saving = 1 - 192 / base
        self.assertGreater(saving, 0)
        p = report["policies"]["pairs"]
        self.assertEqual([p[k] for k in ("mean", "lo", "hi", "min", "max")], [saving] * 5)
        self.assertEqual((p["wins"], report["policies"]["fresh"]["wins"]), (1, 0))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, original = root / "restarts", root / "decisions"
            output.mkdir()
            original.mkdir()
            controls = originals(self.rows(2))
            write_table(original / "offers.csv.gz", controls)
            write_table(original / "paths.csv", originals(bills))
            write_table(output / "offers.csv.gz", self.rows(2))
            write_table(output / "paths.csv", bills)
            write_table(output / "runs.csv", details)
            target = output / "summary.json"
            target.write_text(json.dumps(report), encoding="utf8")
            source = [("trial", "mix", "1B", self.keys[:3], self.hits[:3], {})]
            with patch.object(v, "panels", return_value=source):
                self.assertEqual(verify.verify(root, exact=True), report)
                p["wins"] = 4
                target.write_text(json.dumps(report), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "wins"):
                    verify.verify(root)
                controls[0]["paid"] = "0"
                write_table(original / "offers.csv.gz", controls)
                with self.assertRaisesRegex(ValueError, "control"):
                    verify.verify(root)


if __name__ == "__main__":
    unittest.main()
