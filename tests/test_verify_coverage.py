"""Small constructed ledgers for the standard-library coverage verifier."""

from bisect import bisect_right
import csv
import gzip
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_chains
import verify_coverage as check
import verify_decisions as v


def ordered(shared, fresh, groups):
    """Independent oracle: stable-sort hidden IDs and planned slots by group."""
    n = len(shared)
    k = min(n, groups)
    starts = [(j * n + k - 1) // k for j in range(k)]

    def label(x):
        return bisect_right(starts, x)

    slots = sorted(range(n), key=lambda t: label(fresh[t]))
    items = sorted(shared, key=label)
    result = [None] * n
    for slot, item in zip(slots, items, strict=True):
        result[slot] = item
    return result


def save(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Mixing(unittest.TestCase):
    def test_unequal_groups_reset_and_both_endpoints(self):
        private = [3, 1, 4, 2, 0]
        mixed = check.Queues(private, 3)
        for fresh in permutations(range(5)):
            self.assertEqual(mixed.order(fresh), ordered(private, fresh, 3))
            self.assertEqual(check.Queues(private, 1).order(fresh), private)
            self.assertEqual(check.Queues(private, 8).order(fresh), list(fresh))

    def test_depth_slack_and_different_incumbents(self):
        fine = ("fresh", 1, (128, 64, 64, 128), 250)
        coarse = ("g8", 1, (64, 128, 64, 128), 314)
        check.nested([fine, coarse, ("shared", 2, (192, 192), 384)], "valid")
        with self.assertRaisesRegex(ValueError, "nested cache"):
            check.nested([fine, (*coarse[:3], 315)], "invalid")


class Ledger(unittest.TestCase):
    def setUp(self):
        suite = patch.multiple(
            v,
            N=124,
            SIZES=(124,),
            TASKS={"task": 124},
            LIMIT=(4,),
            OFFSETS=(0, 124),
            HEADER=v.HEADER[:15] + ["task"],
            REPS=1,
        )
        suite.start()
        self.addCleanup(suite.stop)
        sizes = patch.object(verify_chains, "SIZES", (124,))
        sizes.start()
        self.addCleanup(sizes.stop)
        self.steps = list(range(100, 107))
        good, bad = bytes([1]) * 124, bytes(124)
        self.hits = [bad, good, bad, bad, bad, good, bad]
        # A perfect improvement ships after 64. Each complete loss is a
        # certain veto at 64. Tying the new incumbent requires all 124.
        shared = v.draw("tiny", 0)[0]
        self.ledger = {}
        for p, k in zip(check.POLICIES, (124, 512, 128, 32, 8, 1), strict=True):
            rows, cache, ref = [], set(), 100
            for i, depth in enumerate((64, 64, 64, 64, 124, 64)):
                ship = i in (0, 4)
                decision = "ship" if ship else "block"
                ids = set(ordered(shared, v.draw("tiny", 0, i)[0], k)[:depth])
                reuse = len(cache & ids)
                row = dict(
                    run="tiny",
                    rep=0,
                    policy=p,
                    offer=i,
                    ref=ref,
                    step=101 + i,
                    truth=decision,
                    decision=decision,
                    group=-1 if ship else 0,
                    reason="count",
                    rounds=1 + (depth > 64),
                    reference=depth - reuse,
                    candidate=depth,
                    paid=2 * depth - reuse,
                    reuse=reuse,
                    task=depth,
                )
                rows.append({key: str(value) for key, value in row.items()})
                cache = ids if ship else cache | ids
                if ship:
                    ref = 101 + i
            self.ledger[p] = rows

    def rows(self, count, policies=check.POLICIES):
        return [r for p in policies for r in self.ledger[p][:count]]

    def replay(self, count, *, exact=False):
        return check.check_run(
            "tiny",
            self.steps[: count + 1],
            self.hits[: count + 1],
            iter(self.rows(count)),
            iter(self.rows(count, check.CONTROLS)),
            exact=exact,
            reps=1,
        )

    def test_live_promotion_rejected_updates_and_full_tie(self):
        with patch.object(v, "exact_votes", wraps=v.exact_votes) as votes:
            bills = self.replay(6, exact=True)
        self.assertEqual(self.replay(6), bills)
        self.assertEqual(len(votes.call_args_list), 36)
        self.assertTrue(all(c.args[3] == [240] for c in votes.call_args_list))
        for bill in bills:
            self.assertEqual((bill["final"], bill["oracle_final"]), (105, 105))
            self.assertEqual(bill["paid"], 2 * 124 + 5 * 64)

    def test_nested_bound_uses_promotion_answers(self):
        # Four is a feasible intersection of two 64-subsets of 124, but the
        # finer policy has already reused more on the same two prefixes.
        self.ledger["g32"][1].update(reuse="4", reference="60", paid="124")
        with self.assertRaisesRegex(ValueError, "nested cache"):
            self.replay(2)

    def test_feasible_incorrect_overlap_requires_replay(self):
        row = self.ledger["g32"][1]
        fine = self.ledger["fresh"][1]
        self.assertNotEqual(row["reuse"], fine["reuse"])
        row.update({k: fine[k] for k in ("reference", "paid", "reuse")})
        self.replay(2)
        with self.assertRaisesRegex(ValueError, "fresh reuse"):
            self.replay(2, exact=True)

    def test_follow_actual_vote_on_a_possible_false_clearance(self):
        self.hits[2] = bytes([1]) * 120 + bytes(4)
        for rows in self.ledger.values():
            rows[1]["reason"] = "wealth"
        second, third = self.ledger["g8"][1:3]
        second.update(decision="ship", group="-1")
        third.update(ref="102", reuse="4", reference="60", paid="124")
        bill = self.replay(3)[4]
        self.assertEqual((bill["false_clear"], bill["other_reference"]), (1, 1))
        self.assertEqual((bill["final"], bill["oracle_final"]), (102, 101))
        with self.assertRaisesRegex(ValueError, "exact audit"):
            self.replay(3, exact=True)

    def test_archive_controls_summary_and_trailing_rows(self):
        bills = self.replay(2)
        details, report = check.summarize([("tiny", "mix", "1B", 3, bills)], check.POLICIES)
        source = [("tiny", "mix", "1B", self.steps[:3], self.hits[:3], {})]
        with TemporaryDirectory() as temp, patch.object(v, "panels", return_value=source):
            root = Path(temp)
            original, output = root / "decisions", root / "coverage"
            original.mkdir()
            output.mkdir()
            controls = self.rows(2, check.CONTROLS)
            save(original / "offers.csv.gz", controls)
            save(original / "paths.csv", [bills[0], bills[-1]])
            save(output / "offers.csv.gz", self.rows(2))
            save(output / "paths.csv", bills)
            save(output / "runs.csv", details)
            summary = output / "summary.json"
            summary.write_text(json.dumps(report), encoding="utf8")
            self.assertEqual(check.verify(root, exact=True), report)
            report["policies"]["g32"]["wrong_final"] += 1
            summary.write_text(json.dumps(report), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "wrong_final"):
                check.verify(root)
            save(original / "paths.csv", [bills[0], bills[-1] | {"paid": 0}])
            with self.assertRaisesRegex(ValueError, "control path"):
                check.verify(root)
            save(output / "offers.csv.gz", self.rows(2) + [controls[-1]])
            with self.assertRaisesRegex(ValueError, "extra coverage offers"):
                check.verify(root)
            save(original / "offers.csv.gz", [controls[0] | {"paid": "0"}, *controls[1:]])
            with self.assertRaisesRegex(ValueError, "control"):
                check.verify(root)


if __name__ == "__main__":
    unittest.main()
