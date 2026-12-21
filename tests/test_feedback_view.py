"""Reconstruct the examples from the embedded records and locate each SVG mark."""

from fractions import Fraction
import json
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from scripts import feedback_view as view

ROOT = Path(__file__).resolve().parents[1]
FIGURE = Path("results/feedback/figure.svg")


class FeedbackExhibit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (ROOT / "feedback.html").read_text(encoding="utf8")
        raw = cls.page.split('<script id="data" type="application/json">', 1)[1]
        cls.data = json.loads(raw.split("</script>", 1)[0])

    def test_offline_rebuild_in_empty_directory(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "nested" / "demo.html"
            view.write(dest)
            self.assertEqual(dest.read_bytes(), (ROOT / "feedback.html").read_bytes())
            self.assertEqual((dest.parent / FIGURE).read_bytes(), (ROOT / FIGURE).read_bytes())
        for token in ("__FEEDBACK__", "<script src", "https://", "fetch(", "@import"):
            self.assertNotIn(token, self.page)
        for name in (
            "docs/FEEDBACK.md",
            "docs/STRATA.md",
            "docs/DECISIONS.md",
            "chains.html",
            FIGURE.as_posix(),
        ):
            self.assertIn(f'href="{name}"', self.page)
            self.assertTrue((ROOT / name).is_file())

    def test_all_queries_and_messages_reconstructed_independently(self):
        strata, menu, gap = self.data["cases"]
        for case, bits, seed in ((strata, 5, 327), (menu, 7, 26), (gap, 11, 16)):
            self.assertEqual((case["bits"], case["seed"]), (bits, seed))
            ids = np.random.default_rng([seed, 0]).permutation(2048)[:256]
            self.assertEqual(case["sampled"], ids.tolist())
            self.assertEqual(set(ids).intersection(case["errors"]), {202} if bits == 5 else set())
            self.assertEqual(len(set(case["errors"])), 62)

        counts = np.bincount(np.array(strata["sampled"]) // 64, minlength=32)
        self.assertEqual((strata["message"], counts.argmin(), min(counts)), (3, 3, 1))
        self.assertEqual(strata["errors"], list(range(192, 254)))
        self.assertEqual(strata["sampled"][33], 202)

        # Search the entire menu by testing each ID for membership in its pattern.
        for m in range(128):
            a, b = divmod(m, 32)
            errors = []
            for i in range(2048):
                row, col = divmod(i % 1024, 32)
                if row < 31 and (col - a * row) % 32 == b:
                    errors.append(i)
            if set(menu["sampled"]).isdisjoint(errors):
                break
        self.assertEqual((m, menu["message"], menu["errors"]), (92, 92, errors))

        sampled = set(gap["sampled"])
        lengths = [next(j for j in range(2048) if (i + j) % 2048 in sampled) for i in range(2048)]
        self.assertEqual(max(lengths), 66)
        self.assertEqual(gap["message"], lengths.index(66))
        self.assertEqual(gap["errors"], [*range(54), *range(2040, 2048)])

    def test_crossing_and_direction_of_displayed_bounds(self):
        self.assertEqual(self.data["limit"], 80 * self.data["scale"])
        for case in self.data["cases"]:
            self.assertEqual(len(case["rounds"]), 4)
            for i, row in enumerate(case["rounds"], 1):
                self.assertEqual(row["count"], 64 * i)
                self.assertEqual(row["wealth"] >= self.data["limit"], i == 4)
                self.assertLess(row["wealth"], 2**53)  # Exact integers in a JS Number.
        strata, menu_case, gap_case = self.data["cases"]
        self.assertEqual(menu_case["rounds"], gap_case["rounds"])
        self.assertEqual(strata["rounds"][-1]["wealth"], 104368120651658)
        one = Fraction(comb(1792, 62), comb(2048, 62))
        pair = Fraction(comb(1792, 120), comb(2048, 120))
        menu = 128 * one - comb(128, 2) * pair
        gap = view.w.gap_tail(2048, 256, 62)
        for case, p in zip(self.data["cases"], (view.f.bound()[2], menu, gap), strict=True):
            lower = Fraction(case["lower"].removesuffix("%")) / 100
            self.assertLess(Fraction(1, 40), lower)
            self.assertTrue(lower <= p < lower + Fraction(1, 100_000))
        self.assertGreaterEqual(Fraction(self.data["six"].removesuffix("%")) / 100, 64 * one)

    def test_every_figure_coordinate_is_the_original_item(self):
        svg = ET.parse(ROOT / FIGURE).getroot()
        for case in self.data["cases"]:
            block = svg.find(f".//*[@data-bits='{case['bits']}']")
            self.assertIn(case["lower"], " ".join(block.itertext()))
            for kind in ("errors", "sampled"):
                layer = block.find(f".//*[@data-kind='{kind}']")
                recovered = []
                for mark in layer:
                    if kind == "sampled":
                        x, y = int(mark.get("x")) + 2, int(mark.get("y")) + 2
                    else:
                        x, y = int(mark.get("cx")), int(mark.get("cy"))
                        observed = int(mark.get("data-id")) in case["sampled"]
                        self.assertEqual(mark.get("fill"), "#65257b" if observed else "#b2411e")
                    right = x >= 204
                    col, dx = divmod(x - 204 * right, 6)
                    row, dy = divmod(y, 6)
                    self.assertEqual((dx, dy), (3, 3))
                    self.assertTrue(0 <= col < 32 and 0 <= row < 32)
                    item = 1024 * right + row * 32 + col
                    self.assertEqual(item, int(mark.get("data-id")))
                    recovered.append(item)
                self.assertEqual(recovered, case[kind])

    def test_wrong_model_or_illegal_message_fails_closed(self):
        def encode(seen):
            return 92

        for pattern, reason in (
            ([], "wrong census"),
            ([0] * 62, "wrong census"),
            (self.data["cases"][1]["sampled"][:62], "touched"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                view.replay(26, 7, encode, lambda m: pattern, 0)
        with self.assertRaisesRegex(ValueError, "outside alphabet"):
            view.replay(26, 6, encode, view.w.menu_error_ids, 0)
