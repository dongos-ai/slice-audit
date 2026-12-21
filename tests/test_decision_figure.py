"""Check the published figure independently against the per-replay ledger."""

from collections import Counter
import csv
from pathlib import Path
from statistics import fmean
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from scripts.decision_figure import figure

FOLDER = Path(__file__).resolve().parents[1] / "results" / "decisions"
SVG = "{http://www.w3.org/2000/svg}"


def rows(filename):
    with (FOLDER / filename).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


class DecisionFigure(unittest.TestCase):
    def test_standalone_reproducible_svg(self):
        svg = figure(FOLDER)
        self.assertEqual(svg, (FOLDER / "figure.svg").read_text(encoding="utf8"))
        self.assertEqual(svg, figure(FOLDER))
        root = ElementTree.fromstring(svg)
        self.assertEqual(root.get("role"), "img")
        self.assertTrue(root.findtext(SVG + "desc"))
        self.assertNotIn("script", svg)
        self.assertNotIn("href=", svg)
        self.assertIn("None was sent", svg)
        _, _, width, height = map(int, root.get("viewBox").split())
        self.assertTrue(2 <= width / height <= 2.5)

    def test_every_mark_and_mean_from_paths(self):
        paid = Counter()
        for r in rows("paths.csv"):
            paid[r["run"], r["policy"]] += int(r["paid"])
        root = ElementTree.fromstring(figure(FOLDER))
        pairs = root.findall(f".//{SVG}g[@data-run]")
        self.assertEqual(len(pairs), 18)
        self.assertCountEqual([g.get("data-run") for g in pairs], {name for name, _ in paid})
        means = {"shared": [], "limited": [], "oracle_shared": []}
        for pair in pairs:
            run = pair.get("data-run")
            for policy, values in means.items():
                base = "oracle_fresh" if policy == "oracle_shared" else "fresh"
                values.append(1 - paid[run, policy] / paid[run, base])
            circle, square = pair.find(SVG + "circle"), pair.find(SVG + "rect")
            self.assertEqual(float(circle.get("cx")), float(square.get("x")) + 5)
            # Measure both marks in units of the 37-pixel, 10 percentage point grid.
            saved = (175 - float(circle.get("cy"))) / 370
            guarded = (175 - float(square.get("y")) - 5) / 370
            self.assertAlmostEqual(saved, means["shared"][-1], delta=0.000002)
            self.assertAlmostEqual(guarded, means["limited"][-1], delta=0.000002)
        labels = [t.text for t in root.iter(SVG + "text")]
        for values in means.values():
            self.assertIn(f"{fmean(values):+.3%}".replace("-", "−"), labels)

    def test_refuse_partial_or_inconsistent_data(self):
        data = rows("runs.csv")
        for bad in (
            data[:-1],
            [data[1], *data[1:]],
            [dict(data[0], limited="1"), *data[1:]],
            [dict(data[0], oracle_fresh="0"), *data[1:]],
        ):
            with patch("scripts.decision_figure.csv.DictReader", return_value=bad):
                with self.assertRaises(ValueError):
                    figure(FOLDER)


if __name__ == "__main__":
    unittest.main()
