"""Synthetic checks for the standalone size comparison. No archive access."""

import unittest
from xml.etree import ElementTree as ET

from scripts import shift_figure as plot


def fixture(values, interval):
    rows = {}
    for name, x in zip(plot.SIZES, values, strict=True):
        rows[name] = dict(mean=x, wins=int(x > 0), ties=int(x == 0), losses=int(x < 0))
    primary = {k: sum(r[k] for r in rows.values()) for k in plot.COUNTS}
    primary["mean"] = sum(values) / len(values)
    return dict(sizes=rows, primary=primary, interval=interval)


class ShiftFigureTests(unittest.TestCase):
    def test_signed_values_counts_and_overall_interval(self):
        report = fixture([-0.02, 0, 0.02, 0.04, -0.02, 0.02, 0.03], [-0.03, 0.05])
        source = plot.svg(report)
        report["sizes"] = dict(reversed(report["sizes"].items()))
        self.assertEqual(plot.svg(report), source)
        tree = ET.fromstring(source)
        self.assertEqual(tree.get("role"), "img")
        self.assertEqual(tree.get("aria-labelledby"), "title desc")
        self.assertIn("−3.00% to 5.00%", tree.find("{*}desc").text)
        rows = tree.findall(".//{*}g[@data-size]")
        self.assertEqual(
            [r.get("data-size") for r in rows],
            ["4M", "20M", "60M", "90M", "150M", "300M", "530M", "Overall"],
        )

        def labels(row):
            return [t.text for t in row.findall("{*}text")]

        self.assertEqual(labels(rows[0]), ["4M", "−2.00%", "0", "0", "1"])
        self.assertEqual(labels(rows[1]), ["20M", "0.00%", "0", "1", "0"])
        self.assertEqual(labels(rows[-1]), ["Overall", "1.00%", "4", "1", "2"])
        x = [float(r.find("{*}circle").get("cx")) for r in rows]
        self.assertLess(x[0], x[1])
        self.assertLess(x[1], x[2])
        self.assertAlmostEqual(x[1] - x[0], x[2] - x[1], delta=0.002)
        self.assertAlmostEqual(x[-1], (x[1] + x[2]) / 2, delta=0.002)
        # The chart must show the entire interval, including both tails beyond the size means.
        path = rows[-1].find("{*}path").get("d").split("M")[1]
        self.assertLess(float(path.split()[0]), min(x))
        self.assertGreater(float(path.split("H")[1]), max(x))

    def test_threshold_remains_visible_without_positive_savings(self):
        for value in (0, -0.001, -0.35):
            root = ET.fromstring(plot.svg(fixture([value] * 7, [value, value])))
            grid = root.findall(".//{*}path[@stroke-dasharray]")
            threshold = float(grid[-1].get("d").split()[0][1:])
            self.assertLessEqual(threshold, plot.RIGHT)
            for mark in root.findall(".//{*}circle"):
                self.assertTrue(plot.LEFT <= float(mark.get("cx")) < threshold)

    def test_near_threshold_interval_uses_more_digits(self):
        source = plot.svg(fixture([0.02] * 7, [0.01999, 0.02001]))
        self.assertIn("1.9990% to 2.0010%", source)

    def test_reject_missing_or_inconsistent_summary(self):
        report = fixture([0] * 7, [0, 0])
        for interval in ([0.02, 0.01], [0, float("inf")]):
            with self.assertRaises(ValueError):
                plot.svg(dict(report, interval=interval))
        for key, value in (("wins", True), ("ties", -1), ("losses", 1), ("mean", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                plot.svg(dict(report, primary={**report["primary"], key: value}))
        del report["sizes"]["4M"]
        with self.assertRaises(ValueError):
            plot.svg(report)
