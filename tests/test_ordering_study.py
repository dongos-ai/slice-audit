"""Constructed trajectories on the frozen task layout. No transfer answers needed."""

import csv
import gzip
from itertools import accumulate
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import ordering_study as study


class OrderingStudy(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "ordering_inputs"
        self.folder.mkdir()
        self.path = self.folder / "fixture-1B-2.npz"
        self.steps = [17, 31, 1409, 1781]
        self.bits = np.ones((4, sum(study.SIZES)), dtype=bool)
        # First fail all tasks, then pass all, then fail just tasks 1 and 7.
        self.bits[1] = False
        offsets = list(accumulate(study.SIZES, initial=0))
        for i in (1, 7):
            self.bits[3, offsets[i]:offsets[i + 1]] = False
        self.write()

    def write(self, **changes):
        fields = dict(
            hits=self.bits, steps=self.steps, sizes=study.SIZES,
            tasks=study.TASKS, identity=study.SUITE,
        )
        np.savez_compressed(self.path, **(fields | changes))

    def exclusions(self, *seeds):
        with (self.folder / "ineligible.csv").open("w", encoding="ascii", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(study.FIELDS)
            for seed in seeds:
                writer.writerow(["fixture", "1B", seed, "", 0, "", ""])

    def test_frozen_permutations_and_real_callback_receipts(self):
        fixed = study.orders()
        self.assertEqual(fixed, {
            "small": (4, 0, 3, 7, 5, 6, 1, 2),
            "large": (2, 1, 6, 5, 7, 3, 0, 4),
            "greedy": (2, 3, 4, 1, 7, 6, 0, 5),
            "trained": (2, 3, 4, 7, 1, 0, 5, 6),
        })
        with patch.object(study, "exercise", wraps=study.exercise) as run:
            result = study.study(self.path, fixed)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(set(result), {"run", "steps", "audits"})
        self.assertEqual(result["run"], self.path.stem)
        self.assertEqual(result["steps"], self.steps)
        self.assertEqual(result["audits"].keys(), fixed.keys())
        last = {"small": 7, "large": 1, "greedy": 1, "trained": 7}
        for call, method in zip(run.call_args_list, study.METHODS, strict=True):
            names, bits, sizes, policy, order, batch = call.args
            self.assertEqual(names, list(map(str, self.steps)))
            self.assertTrue(np.array_equal(bits, self.bits))
            self.assertFalse(bits.flags.writeable)
            self.assertEqual((sizes, policy, order, batch), (study.SIZES, "record", fixed[method], 64))
            rows = result["audits"][method]
            self.assertEqual([r["decision"] for r in rows], ["block", "ship", "block"])
            self.assertEqual([r["failed_task"] for r in rows], [order[0], None, last[method]])
            self.assertEqual(rows[0]["paid"], sum(sizes) + (64 if order[0] == 4 else 128))
            self.assertEqual(rows[0]["depths"][0], sizes)
            paid = 0
            for i, row in enumerate(rows, 1):
                self.assertEqual(set(row), {"decision", "failed_task", "paid", "depths", "switches"})
                self.assertEqual(row["switches"], 1)
                self.assertEqual(len(row["depths"]), i + 1)
                paid += row["paid"]
                self.assertEqual(paid, sum(map(sum, row["depths"])))

    def test_deterministic_output_and_no_overwrite(self):
        self.exclusions(4)
        with patch.multiple(study, MIXTURES=("fixture",), SCHEDULE=(("1B", 2), ("1B", 4))):
            encoded = []
            for suffix in ("one", "two"):
                out = self.root / suffix
                study.produce(self.root, out)
                path = out / "fixture-1B-2.json.gz"
                self.assertEqual(list(out.iterdir()), [path])
                encoded.append(path.read_bytes())
                with self.assertRaises(FileExistsError):
                    study.produce(self.root, out)
                self.assertEqual(path.read_bytes(), encoded[-1])
            self.assertEqual(encoded[0], encoded[1])
            self.assertEqual(encoded[0][4:8], bytes(4))
            raw = gzip.decompress(encoded[0])
            obj = json.loads(raw)
            self.assertEqual(obj["steps"], self.steps)
            self.assertEqual(raw, json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())

    def test_unexplained_absence_extra_run_or_duplicate_exclusion(self):
        with patch.multiple(study, MIXTURES=("fixture",), SCHEDULE=(("1B", 2), ("1B", 4))):
            for exclusions in ((), (2,), (4, 4), (19,)):
                self.exclusions(*exclusions)
                dest = self.root / "out"
                with self.subTest(exclusions=exclusions), self.assertRaises(ValueError):
                    study.produce(self.root, dest)
                self.assertFalse(dest.exists())

    def test_alignment_steps_and_boolean_contract(self):
        fixed = study.orders()
        invalid = self.bits.copy()
        invalid.view(np.uint8)[0, 0] = 2
        for change in (
            dict(tasks=study.TASKS[::-1]), dict(sizes=study.SIZES[::-1]),
            dict(identity="different"), dict(steps=[0, 31, 1409, 1781]),
            dict(steps=[7, 31, 31, 1781]), dict(steps=[7, 1409, 31, 1781]),
            dict(steps=[17], hits=self.bits[:1]), dict(steps=[17., 31., 1409., 1781.]),
            dict(hits=self.bits[:, :-1]), dict(hits=self.bits.astype(np.uint8)),
            dict(hits=invalid), dict(extra="unused"),
        ):
            self.write(**change)
            with patch.object(study, "exercise") as run:
                with self.assertRaises(ValueError):
                    study.study(self.path, fixed)
                run.assert_not_called()

    def test_policy_divergence_aborts(self):
        short = [[{"decision": "ship"}] * 3 for _ in study.METHODS]
        short[-1][2] = {"decision": "block"}
        with patch.object(study, "exercise", side_effect=short):
            with self.assertRaisesRegex(ArithmeticError, "promotions"):
                study.study(self.path, study.orders())


if __name__ == "__main__":
    unittest.main()
