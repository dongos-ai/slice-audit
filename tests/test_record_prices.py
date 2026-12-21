"""Exact price and dominance tests on constructed accounting examples."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from scripts import record_prices as rp


def panel():
    # Lazy, Record, Terminal and Commit. The first two Record crossovers
    # are 2/3 and 2, so the pooled crossover is neither the mean nor maximum.
    values = [
        ("early", (100, 4), (102, 1), (101, 1), (110, 1)),
        ("late", (50, 2), (52, 1), (51, 0), (53, 1)),
        ("tie", (75, 1), (75, 1), (75, 1), (75, 1)),
    ]
    rows = []
    for name, *pairs in values:
        methods = {
            key: dict(paid=q, switches=s)
            for key, (q, s) in zip(("lazy", "record", "terminal", "commit"), pairs, strict=True)
        }
        rows.append(dict(name=name, methods={"main": methods}))
    totals = {
        key: dict(paid=q, switches=s)
        for key, q, s in (
            ("lazy", 225, 7), ("record", 229, 3), ("terminal", 227, 2), ("commit", 238, 3)
        )
    }
    return dict(runs=rows, methods={"main": dict(totals=totals)})


class RecordPrices(unittest.TestCase):
    def test_exact_weighting_known_end_and_switch_counts(self):
        out = rp.setting(panel(), "main")
        self.assertEqual(out["end_credit"], {"paid": 2, "switches": 1})
        self.assertEqual(out["runs"][1]["end_credit"], {"paid": 1, "switches": 1})
        self.assertEqual(out["runs"][0]["comparisons"]["record"]["break_even"], "2/3")
        record = out["comparisons"]["record"]
        self.assertEqual((record["saved"], record["extra_switches"]), (4, 4))
        self.assertEqual(record["break_even"], "1/1")
        self.assertEqual(record["largest_finite"], "2/1")
        self.assertEqual(record["largest_runs"], ["late"])
        self.assertEqual(record["always_tied"], ["tie"])
        self.assertEqual(record["no_lazy_win"], "from 2/1")
        self.assertEqual(
            record["at"],
            {
                "0": dict(wins=2, ties=1, losses=0, pooled_saved=4),
                "1": dict(wins=1, ties=1, losses=1, pooled_saved=0),
                "10": dict(wins=0, ties=1, losses=2, pooled_saved=-36),
                "100": dict(wins=0, ties=1, losses=2, pooled_saved=-396),
            },
        )
        self.assertEqual(out["comparisons"]["terminal"]["break_even"], "2/5")
        self.assertEqual(out["comparisons"]["commit"]["break_even"], "13/4")

    def test_indefinite_and_zero_ties(self):
        tied = rp.compare({"a": rp.contrast(0, 0)})
        self.assertEqual(tied["break_even"], "all")
        self.assertEqual(tied["no_lazy_win"], "from 0/1")
        self.assertIsNone(tied["largest_finite"])
        self.assertEqual(tied["largest_runs"], [])
        zero = rp.compare({"x": rp.contrast(0, 5), "y": rp.contrast(0, 1)})
        self.assertEqual(zero["break_even"], "0/1")
        self.assertEqual(zero["largest_finite"], "0/1")
        self.assertEqual(zero["largest_runs"], ["x", "y"])
        self.assertEqual(zero["at"]["0"]["ties"], 2)
        self.assertEqual(zero["at"]["1"]["losses"], 2)

    def test_no_universal_price_despite_finite_pooled_tie(self):
        runs = {"never": rp.contrast(2, 0), "crosses": rp.contrast(9, 3)}
        out = rp.compare(runs)
        self.assertEqual(out["break_even"], "11/3")
        self.assertEqual(out["largest_finite"], "3/1")
        self.assertEqual(out["never_tied"], ["never"])
        self.assertEqual(out["no_lazy_win"], "never")
        self.assertEqual(out["at"]["100"]["wins"], 1)
        self.assertEqual(rp.contrast(1, -3)["break_even"], "none")

    def test_reversed_switch_slope_can_leave_only_price_zero(self):
        rows = {"a": rp.contrast(0, -1), "b": rp.contrast(0, 1)}
        out = rp.compare(rows)
        self.assertEqual(out["break_even"], "all")
        self.assertEqual(out["no_lazy_win"], "zero only")
        self.assertEqual(out["at"]["1"], dict(wins=1, ties=0, losses=1, pooled_saved=0))
        rows["b"] = rp.contrast(1, 1)
        self.assertEqual(rp.compare(rows)["no_lazy_win"], "never")

    def test_hairline_margins_beyond_binary64_precision(self):
        n = 2**80
        out = rp.compare({"x": rp.contrast(n + 1, n), "y": rp.contrast(n - 1, n)})
        self.assertEqual(out["largest_finite"], f"{n + 1}/{n}")
        self.assertEqual(out["largest_runs"], ["x"])
        self.assertEqual(out["at"]["1"], dict(wins=1, ties=0, losses=1, pooled_saved=0))

    def test_refuse_invalid_counts_and_inconsistent_reports(self):
        for pair in ((True, 0), (1, False), (-1, 1), (0, 0.25)):
            with self.assertRaises(ValueError):
                rp.contrast(*pair)
        for key, value in (("paid", 99), ("switches", 102), ("paid", 102.0)):
            report = panel()
            methods = report["runs"][0]["methods"]["main"]
            methods["record"][key] = value
            with self.assertRaises(ValueError):
                rp.bills(methods)
        report = panel()
        report["methods"]["main"]["totals"]["record"]["paid"] += 1
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            rp.setting(report, "main")
        report = panel()
        report["runs"][1]["name"] = "early"
        with self.assertRaisesRegex(ValueError, "repeated"):
            rp.setting(report, "main")

    def test_json_cli_preserves_each_verified_panel_and_configuration(self):
        first, second = panel(), panel()
        for src in (first, second):
            for key in ("reverse", "single"):
                src["methods"][key] = deepcopy(src["methods"]["main"])
                for item in src["runs"]:
                    item["methods"][key] = deepcopy(item["methods"]["main"])
        second["runs"][0]["methods"]["reverse"]["lazy"]["paid"] -= 1
        second["methods"]["reverse"]["totals"]["lazy"]["paid"] -= 1
        output = StringIO()
        with (
            patch.object(rp.verify_record, "verify", return_value={
                "development": first, "additional": second,
            }) as verify,
            patch.object(sys, "argv", ["record_prices.py", "mini", "--json"]),
            redirect_stdout(output),
        ):
            rp.main()
        verify.assert_called_once_with(Path("mini"))
        results = json.loads(output.getvalue())
        for label, variants in results.items():
            self.assertEqual(set(variants), {"main", "reverse", "single"})
            for variant, row in variants.items():
                changed = label == "additional" and variant == "reverse"
                self.assertEqual(row["comparisons"]["record"]["saved"], 5 if changed else 4)
        text = StringIO()
        with redirect_stdout(text):
            rp.display(results)
        self.assertIn("Hypothetical", text.getvalue())
        self.assertIn("1/1/1", text.getvalue())


if __name__ == "__main__":
    unittest.main()
