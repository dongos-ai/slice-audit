"""Test the receipt boundary from a five-method Record replay to a library-free verifier."""

import csv
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import shift_inputs, shift_view
from scripts.shift_study import produce
import verify_shift as v


class Shift(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "decisions"
        self.data = self.out.parent / "inputs"
        self.data.mkdir()
        self.name = "c4-4M-2"
        self.steps = [25, 50, 73, 75]
        self.schedule = {self.name: self.steps}
        self.plan, _ = shift_inputs.design()
        self.matrix = np.ones((len(self.steps), v.N), dtype=bool)
        # Fail ARC Easy but pass BoolQ. Moving ARC Easy later can be costly.
        self.matrix[1, v.SIZES[0] : sum(v.SIZES[:2])] = False
        self.matrix[3] = False
        self.save()
        with (self.data / "c4.csv").open("w", encoding="ascii", newline="") as f:
            csv.writer(f).writerows(
                [v.FIELDS, ["c4", "4M", "2", 4, 25, 75, v.N, v.SUITE, self.name + ".npz"]]
            )
        (self.data / "singletons.json").write_text("[]")

    def save(self, **extra):
        fields = dict(
            steps=self.steps,
            hits=self.matrix,
            tasks=tuple(v.TASKS),
            sizes=v.SIZES,
            identity=v.SUITE,
        )
        np.savez_compressed(self.data / (self.name + ".npz"), **(fields | extra))

    def test_locked_member_exclusions_and_sizes(self):
        plan, expected = shift_inputs.design()
        self.assertEqual(len(expected), 208)
        self.assertEqual(sum(map(len, expected.values())), 6372)
        self.assertTrue(all(n.rsplit("-", 2)[1] not in ("1B", "750M") for n in expected))
        self.assertTrue(all(min(x) > 0 for x in expected.values()))
        for steps in ([4, 4], [5, 3], [-2, 1], [True, 2], [0, 2.0]):
            altered = deepcopy(plan)
            altered["members"]["c4"]["4M/2"] = steps
            with self.assertRaises(ValueError):
                shift_inputs.validate(altered)
        altered = deepcopy(plan)
        altered["orders"]["trained"][1] = altered["orders"]["trained"][0]
        with self.assertRaises(ValueError):
            shift_inputs.validate(altered)

    def test_inventory_and_precision(self):
        def load():
            return v.load(self.data, self.schedule)

        first = v.fingerprint(load())
        self.matrix[2, 0] = False
        self.save()
        self.assertNotEqual(first, v.fingerprint(load()))
        for bad in (
            {"tasks": tuple(v.TASKS)[::-1]},
            {"identity": v.SUITE[:-1]},
            {"steps": [25, 50, 74, 75]},
            {"hits": self.matrix.astype(np.float32)},
            {"x": self.matrix},
        ):
            self.save(**bad)
            with self.assertRaises(ValueError):
                load()
        self.save()
        extra = self.data / "stray"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            load()
        extra.unlink()
        (self.data / "singletons.json").write_text("[1]")
        with self.assertRaisesRegex(ValueError, "singleton"):
            load()
        (self.data / "singletons.json").write_text("[]")
        with (self.data / "c4.csv").open("a") as f:
            f.write("extra")
        with self.assertRaisesRegex(ValueError, "manifest"):
            load()

    def test_from_callback_to_standalone_check_and_tampering(self):
        runs = v.load(self.data, self.schedule)
        produce(self.data, self.out, self.schedule, self.plan["orders"])
        report = v.audit(runs, self.out, self.plan)
        self.assertEqual(report["headroom"]["compared"], 40320)
        self.assertEqual(report["primary"]["rejections"], 2)
        self.assertEqual(report["accounting"]["large_to_robust"]["inside"], 1)
        self.assertEqual(report["accounting"]["large_to_robust"]["beyond"], 1)
        self.assertLess(report["economics"]["net"], 0)
        path = self.out / (self.name + ".json.gz")
        receipt = v.read(path)
        receipt["audits"]["preserve"][1]["paid"] += 1
        path.write_bytes(gzip.compress(json.dumps(receipt).encode()))
        with self.assertRaisesRegex(ValueError, "prefix"):
            v.audit(runs, self.out, self.plan)

    def test_screen_rebuilds_the_bill_for_every_task(self):
        runs = v.load(self.data, self.schedule)
        orders = self.plan["orders"]
        produce(self.data, self.out, self.schedule, orders)
        report = v.audit(runs, self.out, self.plan)
        row = report["runs"][0]
        receipt = v.read(self.out / (self.name + ".json.gz"))

        def export():
            return shift_view.pack(row, receipt, orders, self.steps)

        slim = export()
        costs = slim["votes"]["large"]
        self.assertEqual([x[1] for x in costs], [1, None, 2])
        self.assertEqual(sum(x[0] for x in costs), row["paid"]["large"])
        self.assertEqual(sum(costs[1][2:]), costs[1][0])
        self.assertGreater(costs[0][0], sum(costs[0][2:]))
        self.assertEqual(slim["seed"], 2)
        self.assertEqual(slim["size"], "4M")
        receipt["audits"]["trained"][2]["depths"][1][2] += 1
        with self.assertRaisesRegex(ValueError, "prefix"):
            export()

    def test_render_is_inert(self):
        out = shift_view.render({"a": "</script>"}, "data=" + shift_view.MARKER)
        self.assertNotIn("<", out)
        with self.assertRaises(ValueError):
            shift_view.render({}, shift_view.MARKER * 2)

    def test_report_rejects_duplicate_fields_or_changed_types(self):
        path = self.data / "summary.json"
        report = {"eligible": True, "paid": {"a": 1}}
        path.write_text('{"paid": {"a": 1}, "eligible": true}')
        v.check_published(path, report)
        for text in (
            '{"paid":{"a":1},"eligible":1}',
            '{"eligible":true,"paid":{"a":true}}',
            '{"eligible":true,"paid":{"a":0,"a":1}}',
            '{"eligible":true,"paid":{"a":1},"claim":true}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                path.write_text(text)
                v.check_published(path, report)

    def test_fee_exactly_once_and_headroom(self):
        economics = dict(gross=120, fee=100, floor=80)
        best = dict(best=[0, 1], best_paid=820, count=2, ties=1)
        result = v.headroom(best, 1000, economics)
        self.assertEqual((result["net"], result["net_at_floor"]), (80, 100))
        with self.assertRaises(ValueError):
            v.headroom(best, 900, economics)
