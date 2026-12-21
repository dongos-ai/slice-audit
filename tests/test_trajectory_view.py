"""Check that the bundled explorer and its figure match the archived ledgers."""

import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from scripts.trajectory_view import payload, figure


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "trajectory"


class TrajectoryViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = payload(FOLDER)

    def test_standalone_embedded_data(self):
        html = (ROOT / "trajectory.html").read_text(encoding="utf8")
        before, after = html.split("const D = ", 1)
        embedded, _ = json.JSONDecoder().raw_decode(after)
        self.assertEqual(embedded, self.data)
        self.assertIn("<script>", before)
        self.assertNotIn("__TRAJECTORIES__", html)
        self.assertNotIn("<script src", html)
        self.assertNotIn("https://", html)
        for target in ("index.html", "docs/PROFILE.md", "docs/CHECKPOINTS.md"):
            self.assertIn(f'href="{target}"', html)

    def test_costs_and_errors_match_graph(self):
        for data in self.data["modes"].values():
            events = [e for r in data["runs"] for e in r["steps"]]
            self.assertEqual(sum(e["block"] for e in events), data["blocks"])
            self.assertEqual(sum(e["keep"] for e in events), data["retained"])
            for truth, label in ((True, "false_clear"), (False, "false_block")):
                errors = sum(e["errors"][0] for e in events if e["block"] == truth)
                self.assertEqual(errors, data["methods"]["routed"][label]["errors"])
            for scenario, costs in data["cost"].items():
                for i, base in enumerate(("uniform", "fixed")):
                    savings = [r["cost"][scenario][i] for r in data["runs"]]
                    self.assertAlmostEqual(sum(savings) / len(savings), costs["saving_vs_" + base])

    def test_svg_text_tracks_data(self):
        svg = figure(self.data)
        self.assertEqual(svg, (FOLDER / "figure.svg").read_text(encoding="utf8"))
        text = " ".join(ET.fromstring(svg).itertext())
        primary = self.data["modes"]["next"]["cost"]["reused"]
        for base in ("uniform", "fixed"):
            self.assertIn(format(primary["saving_vs_" + base], "+.2%"), text)
