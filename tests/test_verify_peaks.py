"""Small end-to-end examples with no dependency on the deposited studies."""

from contextlib import contextmanager, redirect_stdout
import csv
from io import StringIO
from itertools import accumulate
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import peak_receipt, peak_study
import verify_peaks as p


@contextmanager
def panel(sizes, counts):
    """Replace only the suite dimensions, mixture list and nominal training cadence."""
    tasks = {f"task{i}": size for i, size in enumerate(sizes)}
    steps = (10, 20, 21, 40, 50)[: len(counts)]
    name = "tiny-750M-2"
    order = tuple(sorted(range(len(sizes)), key=sizes.__getitem__))
    configs = {"main": (order, 64), "reverse": (order[::-1], 64), "single": (order, 1)}
    hits = np.array(
        [[j < c for n, c in zip(sizes, row, strict=True) for j in range(n)] for row in counts],
        dtype=bool,
    )
    with (
        TemporaryDirectory() as temp,
        patch.multiple(p, NEW_MIXES=("tiny",), SIZES=sizes, CONFIGS=configs),
        patch.multiple(
            p.v,
            N=sum(sizes),
            SIZES=sizes,
            OFFSETS=tuple(accumulate(sizes, initial=0)),
            LIMIT=tuple(3 * n // 100 + 1 for n in sizes),
            TASKS=tasks,
            SUITE="test-only",
            SCHEDULE={("750M", 2): (len(steps), 10, steps[-1])},
        ),
    ):
        root = Path(temp)
        src, dest = root / "peak_inputs", root / "peaks/additional"
        src.mkdir()
        dest.mkdir(parents=True)
        archive = src / (name + ".npz")
        np.savez_compressed(
            archive, steps=steps, sizes=sizes, hits=hits, tasks=tuple(tasks), identity=p.v.SUITE
        )
        meta = dict(
            mixture="tiny", size="750M", seed=2, steps=len(steps), first=steps[0], last=steps[-1],
            items=sum(sizes), identity=p.v.SUITE, file=archive.name,
        )
        with (src / "tiny.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(meta))
            writer.writeheader()
            writer.writerow(meta)
        peak_study.study((archive, dest))
        record = p.read(dest / (name + ".json.gz"))
        yield root, record, [row.tobytes() for row in hits]


class VerifyPeaks(unittest.TestCase):
    def test_irregular_training_and_divergence_in_both_directions(self):
        # Step 21 passes locally but loses two hits from the large task peak.
        # Its small-task improvement then blocks step 40 only on the local path.
        counts = [(35, 30), (34, 30), (33, 34), (35, 31), (30, 29)]
        with panel((35, 34), counts) as (root, row, _):
            output = StringIO()
            args = ["verify_peaks.py", str(root), "--panel", "additional", "--exact", "--json"]
            with patch.object(sys, "argv", args), redirect_stdout(output):
                p.main()
            report = json.loads(output.getvalue())["additional"]
            self.assertEqual(report, p.verify(root, panels=("additional",))["additional"])
            self.assertEqual(row["local"], [0, 1, 2])
            self.assertEqual(row["receipt"]["accepted"], [0, 1, 3])
            self.assertEqual(report["counts"]["local_only"], 1)
            self.assertEqual(report["counts"]["peak_only"], 1)
            run = report["runs"][0]
            self.assertEqual(run["available"]["missing"], [30])
            self.assertEqual(run["available"]["extra"], [21])
            self.assertEqual(run["methods"]["main"]["complete"]["paid"], 5 * 69)
            self.assertEqual(row["audits"]["main"]["lazy"][-1]["failed_task"], 1)
            self.assertEqual(row["audits"]["reverse"]["lazy"][-1]["failed_task"], 0)
            doc = peak_receipt.export(root, "additional", run["name"])
            cost, votes = peak_receipt.deduce(doc)
            self.assertEqual(cost, run["minimum"])
            self.assertEqual(votes, ["ship", "block", "ship", "block"])

    def test_price_tree_requires_both_feasible_children(self):
        # Each blocker has two eligible witnesses. Skipping any one leaves
        # a feasible cover, and each cover needs at least two openings.
        counts = [(1, 1, 1), (0, 0, 1), (1, 0, 0), (0, 1, 0)]
        with panel((1, 1, 1), counts) as (_, row, hits):
            def check():
                return p.audit(row["run"], row["steps"], hits, {}, row, exact=True)

            self.assertEqual(check()["minimum"], 5)
            row["receipt"]["proof"]["skip"] = None
            with self.assertRaisesRegex(ValueError, "feasible branch"):
                check()

    def test_primary_replay_rejects_a_valid_bill_from_the_wrong_policy(self):
        # The first task passes at zero hits. Eager reads it anyway.
        # The second task blocks, so Commit never buys the first tail.
        # Substituting Eager preserves the verdict, containment and all
        # accounting identities, but inflates the comparison bill by one.
        with panel((1, 2), [(0, 2), (1, 0)]) as (_, row, hits):
            def check(exact=False):
                return p.audit(row["run"], row["steps"], hits, {}, row, exact=exact)

            with patch.object(p, "replay", wraps=p.replay) as replay:
                check()
                self.assertEqual(
                    [(args[2], args[3], args[4]) for args, _ in replay.call_args_list],
                    [(method, (0, 1), 64) for method in p.POLICIES],
                )
            main = row["audits"]["main"]
            self.assertEqual([main[m][0]["paid"] for m in ("commit", "eager")], [5, 6])
            original = main["commit"]
            main["commit"] = main["eager"]
            with self.assertRaisesRegex(ValueError, "main commit different online replay"):
                check()
            main["commit"] = original
            main["complete"][0]["switches"] = 0
            with self.assertRaisesRegex(ValueError, "main complete different online replay"):
                check()
            main["complete"][0]["switches"] = 1
            for variant in ("reverse", "single"):
                record = row["audits"][variant]["complete"][0]
                record["switches"] = 0
                expected = variant + " complete different online replay"
                with self.assertRaisesRegex(ValueError, expected):
                    check(exact=True)
                record["switches"] = 1

    def test_first_blocker_and_no_further_reads_of_rejected_model(self):
        counts = [(3, 2), (0, 0), (3, 2)]
        with panel((3, 2), counts) as (_, row, hits):
            def check():
                return p.audit(row["run"], row["steps"], hits, {}, row, exact=False)

            main = row["audits"]["main"]
            check()
            first = main["complete"][0]
            first["failed_task"] = 0  # Both fail. Task 1 must be visited first.
            with self.assertRaisesRegex(ValueError, "before claimed first blocker"):
                check()
            first["failed_task"] = 1
            later = main["lazy"][1]
            later["depths"][1][0] = 3
            later["paid"] += 3
            with self.assertRaisesRegex(ValueError, "queried rejected model"):
                check()

    def test_reference_revisit_and_switch_carry_across_offers(self):
        # Calls A, B, A then C, B, C. Only the second B score is old work
        # after offer one. The transition A to C also counts as a switch.
        array = np.array([[1, 0], [1, 0], [0, 0]], dtype=bool)
        rows = peak_study.exercise(["A", "B", "C"], array, (2,), "lazy", (0,), 1)
        hits = [row.tobytes() for row in array]

        def verify():
            return p.compare_rows("tiny", hits, (2,), [0, 1], rows, (0,), 1, "lazy", True)

        self.assertEqual(
            verify(), dict(paid=6, switches=5, partial=1, revisit_offers=1, reference_paid=1)
        )
        rows[-1]["switches"] -= 1
        with self.assertRaisesRegex(ValueError, "different online replay"):
            verify()

    def test_run_weighted_interval_and_only_one_primary_comparison(self):
        def run(commit, lazy):
            policies = {
                name: dict.fromkeys(p.METRICS, 0) | {"paid": lazy if name == "lazy" else commit}
                for name in p.POLICIES
            }
            return dict(
                offers=1, local=1, peak=1, local_only=0, peak_only=0, minimum=1,
                methods={key: policies for key in p.CONFIGS},
            )

        rows = [run(100, 60), run(1000, 950)]
        for panel_name in ("development", "additional"):
            methods = p.summarize(rows, panel=panel_name)["methods"]
            for key, method in methods.items():
                effect = method["effect"]
                self.assertAlmostEqual(effect["mean"], 0.225)
                self.assertAlmostEqual(effect["lo"], 0.05)
                self.assertAlmostEqual(effect["hi"], 0.40)
                self.assertEqual(method["totals"]["lazy"]["paid"], 1010)
                primary = panel_name == "additional" and key == "main"
                self.assertIs(effect["material"], True if primary else None)
        self.assertIs(p.effects([0.02], primary=True)["material"], True)
        self.assertIs(p.effects([0.04, 0], primary=True)["material"], False)


if __name__ == "__main__":
    unittest.main()
