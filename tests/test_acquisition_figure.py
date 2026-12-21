"""Exercise the SVG with tiny cost tables and no dependency on archived rows."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from scripts import acquisition_figure as plot


def _fixture():
    def row(bound, batch, sweep, total):
        return {
            "seen": 100,
            "census": 200,
            "all": total,
            "floor": bound,
            "policies": {"width-batch": {"extra": batch}, "sweep": {"extra": sweep}},
        }

    # Reverse input order and include both equal costs and a cheaper sweep.
    return {
        "small": {"test": row(0, 4, 3, 4), "fit": row(1, 1, 1, 8)},
        "large": {"test": row(3, 4, 6, 10), "fit": row(2, 3, 8, 8)},
    }


class AcquisitionFigureTests(unittest.TestCase):
    def test_every_row_uses_its_own_all_prices_denominator(self):
        data = _fixture()
        svg = plot.figure(data)
        self.assertEqual(plot.figure(dict(reversed(data.items()))), svg)
        root = ET.fromstring(svg)
        self.assertEqual(root.get("viewBox"), "0 0 1060 400")
        self.assertEqual(root.get("role"), "img")
        self.assertIn("Lower bound 2, batch 3, sweep 8", root.find("{*}desc").text)
        rows = root.findall(".//{*}g[@data-panel]")
        self.assertEqual(
            [(r.get("data-panel"), r.get("data-logger")) for r in rows],
            [("fit", "large"), ("fit", "small"), ("test", "large"), ("test", "small")],
        )
        expected = [
            ["25.00%", "37.50%", "100.00%"],
            ["12.50%", "12.50%", "12.50%"],
            ["30.00%", "40.00%", "60.00%"],
            ["0.00%", "100.00%", "75.00%"],
        ]
        for row, labels in zip(rows, expected, strict=True):
            marks = row.findall("{*}g[@data-series]")
            self.assertEqual([m.get("data-series") for m in marks], ["bound", "batch", "sweep"])
            self.assertEqual([m.find("{*}text").text for m in marks], labels)
            paths = [m.find("{*}path").get("d").split("H") for m in marks]
            self.assertEqual(len({start for start, _ in paths}), 3)
            for (_, end), label in zip(paths, labels, strict=True):
                fraction = (float(end) - plot.LEFT) / (plot.RIGHT - plot.LEFT)
                self.assertEqual(f"{fraction:.2%}", label)

    def test_reject_impossible_costs_and_missing_panels(self):
        for key, value in (("all", 0), ("all", 7), ("floor", -1), ("floor", 4), ("floor", True)):
            data = _fixture()
            data["large"]["fit"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                plot.figure(data)
        data = _fixture()
        del data["small"]["test"]
        with self.assertRaises(ValueError):
            plot.figure(data)

    def test_cli_uses_verified_packet_before_writing(self):
        data = _fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "plot.svg"
            with patch("scripts.ordering_view.build", return_value={"purchases": data}) as build:
                plot.main([str(root), str(out)])
                build.assert_called_once_with(root)
            self.assertEqual(out.read_bytes(), plot.figure(data).encode("utf8"))
            with patch("scripts.ordering_view.build", side_effect=ValueError("invalid archive")):
                with self.assertRaisesRegex(ValueError, "invalid archive"):
                    plot.main([str(root), str(out)])
            self.assertEqual(out.read_bytes(), plot.figure(data).encode("utf8"))
