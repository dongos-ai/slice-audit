"""Pin the standalone Pythia walkthrough to the original offline evidence."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from scripts.identity_view import figure, payload, scalar_record, verify_witness
from verify_weights import SHAPES, verify

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "identity"


class IdentityView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = payload(FOLDER)

    def test_standalone_json_and_references(self):
        html = (ROOT / "identity.html").read_text(encoding="utf8")
        raw = html.split('<script type="application/json" id="identity">', 1)[1].split(
            "</script>", 1
        )[0]
        self.assertEqual(json.loads(raw), self.data)
        for external in ("<script src", "https://", "fetch(", "__IDENTITY__"):
            self.assertNotIn(external, html)
        for target in (
            "docs/IDENTITY.md",
            "docs/ARC.md",
            "chains.html",
            "results/identity/witness.json",
        ):
            self.assertIn(f'href="{target}"', html)

    def test_all_tensor_choices_reproduce_the_matrix(self):
        d = self.data
        expected = verify(ROOT)["matching_tensors"]
        self.assertEqual(dict(zip(d["names"], d["shapes"], strict=True)), SHAPES)
        for i in d["steps"]:
            record = json.loads((FOLDER / f"step{i['step']}.json").read_text(encoding="utf8"))
            for key in ("export", "original"):
                vector = d["states"][i[key]]
                self.assertEqual(dict(zip(d["names"], vector, strict=True)), record[key])
            left = d["states"][i["export"]]
            for j in d["steps"]:
                right = d["states"][j["original"]]
                count = sum(a == b for a, b in zip(left, right, strict=True))
                self.assertEqual(count, expected[i["step"]][j["step"]])

    def test_distinctions_are_backed_by_recorded_values(self):
        d = self.data
        self.assertEqual(len({s["revision"] for s in d["steps"]}), 8)
        self.assertEqual(len({s["file"] for s in d["steps"]}), 6)
        self.assertEqual(len({s["export"] for s in d["steps"]}), 6)
        self.assertEqual(len({s["original"] for s in d["steps"]}), 8)
        values = {s["step"]: s["value"] for s in d["witness"]}
        self.assertEqual(len(set(values.values())), 8)
        self.assertEqual(d["scalar"]["index"], 201)
        self.assertEqual(d["stale"], [100000, 120000, 140000])
        exports = [values[143000] if s in d["stale"] else values[s] for s in values]
        self.assertEqual(len(set(exports)), 5)
        words = d["scalar"]["words"]
        self.assertEqual(int(words[0]["word"], 16) ^ int(words[1]["word"], 16), 1 << 15)
        self.assertEqual([float(w["value"]) for w in words], [0, 0])

    def test_changed_word_value_digest_or_index_fails_closed(self):
        d = self.data
        record = json.loads((FOLDER / "witness.json").read_text(encoding="utf8"))
        for key, bad in (("bits", "0000"), ("sha256", "0" * 64), ("value", 1.0)):
            changed = deepcopy(record)
            changed["rows"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_witness(changed, d["steps"], d["states"], d["focus"])
        text = (ROOT / "docs" / "IDENTITY.md").read_text(encoding="utf8")
        for before, after in (
            ("word at index 201", "word at index 202"),
            ("0x8000", "0x8001"),
            ("5,288,218,706", "5,288,218,708"),
        ):
            with self.subTest(change=after), self.assertRaises(ValueError):
                scalar_record(text.replace(before, after))

    def test_public_figure_is_the_recorded_case(self):
        svg = figure(self.data)
        self.assertEqual(svg, (FOLDER / "figure.svg").read_text(encoding="utf8"))
        text = " ".join(ET.fromstring(svg).itertext())
        self.assertIn("387 / 388", text)
        self.assertIn(self.data["steps"][0]["file"][:16], text)
        for row in self.data["scalar"]["words"]:
            self.assertIn(row["value"], text)
