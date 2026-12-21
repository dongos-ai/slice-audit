"""Small standard-library checks for both release verification modes."""

import csv
import gzip
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from verify_chains import SCALE, bet, permutation
import verify_decisions as verify


def audit_row(policy, offer, ref, truth, depth, reuse, false_clear=False):
    decision = "ship" if false_clear else truth
    row = dict(
        run="sample",
        rep=0,
        policy=policy,
        offer=offer,
        ref=ref,
        step=offer + 101,
        truth=truth,
        decision=decision,
        group=-1 if decision == "ship" else 0,
        reason="wealth" if false_clear else "count",
        rounds=(depth + 63) // 64,
        reference=depth - reuse,
        candidate=depth,
        paid=2 * depth - reuse,
        reuse=reuse,
        task=depth,
    )
    return {k: str(v) for k, v in row.items()}


def small_order(name, rep, marker="all"):
    # The second fresh prefix overlaps the first in 14 positions.
    offset = 0 if marker == "all" else 50 * marker % 124
    return (list(range(offset, 124)) + list(range(offset)),)


class ReleaseArchive(unittest.TestCase):
    def setUp(self):
        suite = patch.multiple(
            verify,
            N=124,
            SIZES=(124,),
            TASKS={"task": 124},
            LIMIT=(4,),
            OFFSETS=(0, 124),
            HEADER=verify.HEADER[:-8] + ["task"],
            draw=small_order,
            REPS=1,
        )
        suite.start()
        self.addCleanup(suite.stop)
        good, bad = bytes([1]) * 124, bytes(124)
        self.steps = (100, 101, 102, 103, 104)
        self.hits = [good, bad, bad, good, bad]
        self.rows = []
        for policy in verify.POLICIES:
            second, third = (14, 114) if policy.endswith("fresh") else (64, 64)
            self.rows.extend(
                [
                    audit_row(policy, 0, 100, "block", 64, 0),
                    audit_row(policy, 1, 100, "block", 64, second),
                    audit_row(policy, 2, 100, "ship", 124, third),
                    audit_row(policy, 3, 103, "block", 64, 64),
                ]
            )

    def replay(self, exact=False):
        return verify.check_run(
            "sample", self.steps, self.hits, iter(self.rows), reps=1, exact=exact
        )

    def test_read_irregular_cadence_in_filename_order(self):
        def put(archive, key, shape, dtype, data):
            header = repr(dict(descr=dtype, fortran_order=False, shape=shape)).encode("ascii")
            header += b" " * (-(11 + len(header)) % 64) + b"\n"
            archive.writestr(
                key + ".npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data
            )

        grid = {("750M", seed): (4, 10, 39) for seed in (2, 14)}
        with TemporaryDirectory() as tmp, patch.multiple(verify, SCHEDULE=grid, MIXTURES=("mix",)):
            folder = Path(tmp)
            with (folder / "mix.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow("mixture size seed steps first last items identity file".split())
                for seed in (2, 14):
                    filename = f"mix-750M-{seed}.npz"
                    writer.writerow(("mix", "750M", seed, 4, 10, 39, 124, verify.SUITE, filename))
                    with ZipFile(folder / filename, "w") as z:
                        put(z, "steps", (4,), "<i8", struct.pack("<4q", 10, 19, 30, 39))
                        put(z, "sizes", (1,), "<i8", struct.pack("<q", 124))
                        put(z, "hits", (4, 124), "|b1", b"".join(self.hits[:4]))
                        put(z, "tasks", (1,), "<U4", "task".encode("utf-32-le"))
                        put(z, "identity", (), "<U64", verify.SUITE.encode("utf-32-le"))
            panels = list(verify.panels(folder))
            self.assertEqual([p[0] for p in panels], ["mix-750M-14", "mix-750M-2"])
            self.assertEqual(panels[0][3], (10, 19, 30, 39))
            self.assertEqual(panels[0][4], self.hits[:4])
            self.assertEqual(panels[0][5]["missing"], [20])
            self.assertEqual(panels[0][5]["extra"], [19])
            for invalid in ((10,), (0, 10), (10, 10), (19, 10)):
                with self.assertRaisesRegex(ValueError, "invalid step"):
                    verify.schedule("mix-750M-2", "750M", 2, invalid)

    def test_two_rejections_retain_all_past_answers_then_ship_resets(self):
        simple = self.replay()
        self.assertEqual(self.replay(True), simple)
        bills, blocks, streak = simple
        self.assertEqual((blocks, streak), (3, 2))
        for bill in bills:
            self.assertEqual((bill["paid"], bill["reuse"]), (440, 192))
            self.assertEqual((bill["final"], bill["oracle_final"]), (103, 103))
            self.assertEqual((bill["false_clear"], bill["false_block"]), (0, 0))

    def test_rejects_coverage_not_retained_across_blocks(self):
        # The model at step 100 scored 114 distinct questions. The next audit
        # asks all 124, so charging as if it only kept 64 must fail.
        for i in (2, 14):
            self.rows[i].update(reuse="64", reference="60", paid="184")
        with self.assertRaisesRegex(ValueError, "fresh reuse"):
            self.replay()

    def test_feasible_fresh_charge_can_still_be_wrong_for_the_draw(self):
        for start in (0, 12):
            self.rows[start + 1].update(reuse="15", reference="49", paid="113")
            self.rows[start + 2].update(reuse="113", reference="11", paid="135")
        self.replay()
        with self.assertRaisesRegex(ValueError, "fresh reuse"):
            self.replay(True)

    def test_wrong_first_decision_changes_the_next_local_truth(self):
        # A five-answer loss fails against A. C ties B, so it passes on B.
        # The forced paths still compare against A after the erroneous ship.
        self.hits = [bytes([1]) * 124] + [bytes(5) + bytes([1]) * 119] * 2
        self.steps = self.steps[:3]
        self.rows = []
        for p in verify.POLICIES:
            forced = p.startswith("oracle_")
            self.rows.extend(
                [
                    audit_row(p, 0, 100, "block", 64, 0, True),
                    audit_row(p, 1, 100 if forced else 101, "block" if forced else "ship", 124, 64),
                ]
            )
        bills, _, _ = self.replay()
        for bill in bills:
            forced = bill["policy"].startswith("oracle_")
            self.assertEqual(bill["false_clear"], 1)
            self.assertEqual(bill["other_reference"], int(not forced))
            self.assertEqual(bill["oracle_final"], 100)
            self.assertEqual(bill["final"], 100 if forced else 102)
        with self.assertRaisesRegex(ValueError, "exact audit"):
            self.replay(True)
        self.rows[1]["truth"] = "block"
        with self.assertRaisesRegex(ValueError, "local truth"):
            self.replay()

    def test_invalid_identity_stop_control_and_charge(self):
        original = self.rows[1]
        for change in (
            dict(offer="0"),
            dict(ref="101"),
            dict(decision="ship"),
            dict(reason="invalid"),
            dict(rounds="2"),
            dict(task="32"),
            dict(group="1"),
            dict(paid="0"),
            dict(reuse="0", reference="64", paid="128"),
        ):
            self.rows[1] = original | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.replay()

    def test_complete_archive_and_summary_mutation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "decisions"
            folder.mkdir()
            with gzip.open(folder / "offers.csv.gz", "wt", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=verify.HEADER)
                writer.writeheader()
                writer.writerows(self.rows)
            bills, blocks, streak = self.replay()
            with (folder / "paths.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(bills[0]))
                writer.writeheader()
                writer.writerows(bills)
            expected = verify.summarize([("mix", "1B", 5, bills, blocks, streak)])
            with (folder / "census.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["run", "offer", "ref", "step", "truth"])
                for i, ref in enumerate((100, 100, 100, 103)):
                    writer.writerow(["sample", i, ref, 101 + i, "ship" if i == 2 else "block"])
            with (folder / "runs.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "run",
                        "mixture",
                        "size",
                        "steps",
                        "blocks",
                        "longest",
                        "live",
                        "forced",
                        *verify.POLICIES,
                    ]
                )
                writer.writerow(["sample", "mix", "1B", 5, 3, 2, 0, 0, *([440] * 5)])
            info = dict(run="sample", steps=5, missing=[], extra=[])
            (folder / "schedule.json").write_text(json.dumps([info]), encoding="utf8")
            target = folder / "summary.json"
            target.write_text(json.dumps(expected), encoding="utf8")
            source = [("sample", "mix", "1B", self.steps, self.hits, info)]
            with patch.object(verify, "panels", return_value=source):
                self.assertEqual(verify.verify(tmp, exact=True), expected)
                target.write_text(json.dumps(expected | dict(material=True)), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "material"):
                    verify.verify(tmp)


class IndependentEvidence(unittest.TestCase):
    def test_integer_stake_and_floors_against_rational_reference(self):
        for n, t, m, h, boundary, batch in (
            (120, 0, 0, 0, 4, [0, 1, -1] * 20),
            (267, 64, -8, 20, 9, [-1, 0, 1, 0] * 16),
            (317, 192, 9, 31, -9, [0, 1, 1, -1] * 16),
            (121, 110, 0, 10, 9, [-1, 0, 1] * 3),
        ):
            for sign in (1, -1):
                w, a = bet(SCALE, n, t, sign * m, h, boundary, [sign * x for x in batch])
                self.assertEqual(verify.stake(n, t, sign * m, h, boundary), a)
                self.assertEqual(verify.update(SCALE, n, t, m, h, boundary, batch, sign), w)

    def test_budget_changes_wealth_stopping_on_the_same_answers(self):
        # Identical outcomes permit both budgets to clear without any loss.
        orders = (list(range(2048)),)
        trace = verify.evidence(bytes(2048), bytes(2048), 0, orders[0])
        early = verify.decide([trace], 80)
        late = verify.decide([verify.evidence(bytes(2048), bytes(2048), 0, orders[0])], 80 * 2048)
        self.assertEqual(early, ("ship", -1, "wealth", 4, (256,)))
        self.assertGreater(late[-1][0], 256)

    def test_permutation_namespace_and_empirical_interval(self):
        self.assertEqual(verify.draw("sample", 3, 2)[0], permutation("release/sample", 3, 0, 2))
        self.assertEqual(verify.draw("sample", 3)[0], permutation("release/sample", 3, 0, "all"))
        result = verify.effects([("a", "750M", 0.1), ("b", "1B", 0.3)])
        self.assertAlmostEqual(result["mean"], 0.2)
        self.assertAlmostEqual(result["lo"], 0.1)
        self.assertAlmostEqual(result["hi"], 0.3)
        self.assertEqual(result["by_mixture"], {"a": 0.1, "b": 0.3})
