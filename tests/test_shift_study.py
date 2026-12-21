"""Small synthetic Record histories with the production suite's column layout."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from scripts import shift_study as study


class ShiftStudyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "inputs"
        self.folder.mkdir()
        self.path = self.folder / "toy.1-2.npz"
        self.steps = [9, 14, 26]
        self.orders = {"forward": list(range(8)), "BoolQ first α": (2, 0, 1, 3, 4, 5, 6, 7)}
        self.hits = np.ones((3, sum(study.SIZES)), dtype=bool)
        self.hits[1] = False
        self.save()

    def save(self, **changes):
        fields = dict(
            steps=np.array(self.steps, dtype="<i4"),
            sizes=np.array(study.SIZES, dtype="<i8"),
            tasks=study.TASKS,
            identity=study.SUITE,
            hits=self.hits,
        )
        np.savez_compressed(self.path, **(fields | changes))

    def test_real_record_callback_and_receipt_shape(self):
        with patch.object(study, "exercise", wraps=study.exercise) as calls:
            record = study.run_one(self.path, self.orders, tuple(self.steps))
        self.assertEqual(set(record), {"run", "steps", "audits"})
        self.assertEqual(record["run"], self.path.stem)
        self.assertEqual(record["steps"], self.steps)
        self.assertEqual(set(record["audits"]), set(self.orders))
        self.assertEqual(calls.call_count, 2)
        for call, method in zip(calls.call_args_list, self.orders, strict=True):
            names, hits, sizes, policy, order, batch = call.args
            self.assertEqual(names, ["9", "14", "26"])
            self.assertEqual((sizes, policy, batch), (study.SIZES, "record", 64))
            self.assertEqual(order, tuple(self.orders[method]))
            self.assertFalse(hits.flags.writeable)
            self.assertTrue(np.array_equal(hits, self.hits))
            block, ship = record["audits"][method]
            self.assertEqual(set(block), {"decision", "failed_task", "paid", "depths", "switches"})
            self.assertEqual((block["decision"], block["failed_task"]), ("block", order[0]))
            self.assertEqual((ship["decision"], ship["failed_task"]), ("ship", None))
            self.assertEqual(block["paid"], sum(sizes) + (128 if order[0] == 2 else 64))
            # The incumbent is already perfect. The pass cannot raise any
            # hurdle, so each task retires at its first decisive hit batch.
            pass_depths = tuple(min(n, 64 * ((n - 3 * n // 100 + 63) // 64)) for n in sizes)
            self.assertEqual(ship["depths"][-1], pass_depths)
            self.assertEqual(ship["paid"], sum(pass_depths))
            self.assertEqual((block["switches"], ship["switches"]), (1, 1))
            self.assertEqual(sum(map(sum, ship["depths"])), block["paid"] + ship["paid"])

    def test_exact_schedule_and_order_validation_before_scoring(self):
        with patch.object(study, "exercise") as scorer:
            for steps in (
                None,
                [],
                [9],
                [9, 26],
                [9, 15, 26],
                [9, 14, 14],
                [14, 9, 26],
                [0, 14, 26],
                [True, 14, 26],
                [9.0, 14, 26],
                [np.int64(9), 14, 26],
                set(self.steps),
                iter(self.steps),
            ):
                with self.subTest(steps=steps), self.assertRaises(ValueError):
                    study.run_one(self.path, self.orders, steps)
            for orders in (
                None,
                {},
                {"": list(range(8))},
                {1: list(range(8))},
                {"x": set(range(8))},
                {"x": list(range(7))},
                {"x": [0] * 8},
                {"x": [False, *range(1, 8)]},
                {"x": [0.0, *range(1, 8)]},
                {"x": list(range(1, 9))},
            ):
                with self.subTest(orders=orders), self.assertRaises(ValueError):
                    study.run_one(self.path, orders, self.steps)
            scorer.assert_not_called()

    def test_no_casting_transposition_or_silent_alignment(self):
        bad = self.hits.copy()
        bad.view(np.uint8)[1, 0] = 2
        variants = (
            dict(tasks=study.TASKS[::-1]),
            dict(tasks=np.asarray(study.TASKS, dtype="S")),
            dict(sizes=study.SIZES[::-1]),
            dict(sizes=np.asarray(study.SIZES, dtype="<f8")),
            dict(identity=[study.SUITE]),
            dict(identity="wrong"),
            dict(steps=[9, 15, 26]),
            dict(steps=np.array(self.steps, dtype=">i4")),
            dict(steps=np.array(self.steps, dtype="<u8")),
            dict(steps=np.array(self.steps, dtype=object)),
            dict(steps=[self.steps]),
            dict(hits=self.hits.astype(np.uint8)),
            dict(hits=bad),
            dict(hits=self.hits[:, :-1]),
            dict(hits=np.asfortranarray(self.hits)),
            dict(extra="unexpected"),
        )
        with patch.object(study, "exercise") as scorer:
            for change in variants:
                self.save(**change)
                with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                    study.run_one(self.path, self.orders, self.steps)
            scorer.assert_not_called()

    def test_exact_npy_payload_and_members(self):
        with ZipFile(self.path) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        for field in ("hits.npy", "identity.npy"):
            with ZipFile(self.path, "w") as archive:
                for name, raw in members.items():
                    archive.writestr(name, raw + b"x" if name == field else raw)
            with self.assertRaises(ValueError):
                study.run_one(self.path, self.orders, self.steps)
        with ZipFile(self.path, "w") as archive:
            for name, raw in members.items():
                if name != "steps.npy":
                    archive.writestr(name, raw)
        with self.assertRaises(ValueError):
            study.run_one(self.path, self.orders, self.steps)

    def test_panel_may_exceed_old_million_byte_limit(self):
        steps = list(range(1, 75))
        self.save(steps=steps, hits=np.zeros((len(steps), sum(study.SIZES)), dtype=bool))
        with patch.object(study, "exercise", return_value=[{"decision": "ship"}] * 73):
            result = study.run_one(self.path, {"one": list(range(8))}, steps)
        self.assertEqual(result["steps"], steps)

    def test_promotion_disagreement_or_truncation_aborts(self):
        votes = [{"decision": "block"}, {"decision": "ship"}]
        for a, b in ((votes, votes[::-1]), (votes[:1], votes[:1])):
            with patch.object(study, "exercise", side_effect=[a, b]):
                with self.assertRaises(ArithmeticError):
                    study.run_one(self.path, self.orders, self.steps)

    def test_deterministic_archives_new_destination_and_input_isolation(self):
        other = self.folder / "second.npz"
        other.write_bytes(self.path.read_bytes())
        (self.folder / "runs.csv").write_text("metadata", encoding="ascii")
        expected = {self.path.stem: self.steps, other.stem: tuple(self.steps)}
        with self.assertRaises(ValueError):
            study.produce(self.folder, self.folder / "nested", expected, self.orders)
        self.assertFalse((self.folder / "nested").exists())
        before = self.path.read_bytes()
        copies = []
        for label in ("first", "second"):
            out = self.root / label
            study.produce(self.folder, out, expected, self.orders)
            self.assertEqual({p.name for p in out.iterdir()}, {k + ".json.gz" for k in expected})
            with self.assertRaises(FileExistsError):
                study.produce(self.folder, out, expected, self.orders)
            encoded = (out / (self.path.stem + ".json.gz")).read_bytes()
            self.assertEqual(encoded[4:8], bytes(4))
            self.assertFalse(encoded[3] & 8)  # No local filename in the gzip header.
            raw = gzip.decompress(encoded)
            actual = json.loads(raw)
            self.assertEqual(actual["run"], self.path.stem)
            self.assertEqual(actual["steps"], self.steps)
            self.assertEqual(set(actual["audits"]), set(self.orders))
            self.assertEqual(
                raw, json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()
            )
            copies.append(encoded)
        self.assertEqual(copies[0], copies[1])
        self.assertEqual(self.path.read_bytes(), before)

    def test_unexpected_or_missing_archive_fails_before_destination(self):
        present = {self.path.stem: self.steps}
        out = self.root / "unused"
        for bad in ({}, {"alien": self.steps}, present | {"absent": self.steps}):
            with self.assertRaises(ValueError):
                study.produce(self.folder, out, bad, self.orders)
            self.assertFalse(out.exists())
        (self.folder / "alien.npz").write_bytes(b"")
        with self.assertRaises(ValueError):
            study.produce(self.folder, out, present, self.orders)
        self.assertFalse(out.exists())
