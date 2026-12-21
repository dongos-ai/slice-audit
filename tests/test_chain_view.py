"""Reconcile the compact offline explorer with the published decision ledger."""

from base64 import b64decode
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from scripts.chain_view import figure, middle, payload, read

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "chains"


class ChainView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = payload(FOLDER)

    def test_standalone_archive(self):
        html = (ROOT / "chains.html").read_text(encoding="utf8")
        prefix = '<script id="data" type="application/json">'
        raw = html.split(prefix, 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(raw), json.loads(json.dumps(self.data)))
        for external in ("<script src", "https://", "__CHAINS__"):
            self.assertNotIn(external, html)
        for target in ("docs/CHAINS.md", "trajectory.html", "tests/test_difference_exact.py"):
            self.assertIn(f'href="{target}"', html)
        for key in self.data["select"]:
            self.assertIn(key, html)

    def test_every_encoded_bill_matches_replay(self):
        # Decode with the page's byte layout, without the Python renderer helpers.
        bills = {
            (r["run"], int(r["rep"]), r["policy"]): int(r["paid"])
            for r in read(FOLDER / "replications.csv")
        }
        sizes = [n for _, n in self.data["tasks"]]
        worst = (0, None, None)
        local = []
        for i, run in enumerate(self.data["runs"]):
            raw = b64decode(run["data"], validate=True)
            edges = len(run["steps"]) - 1
            self.assertEqual(len(raw), 18 * run["reps"] * edges)
            for rep in range(run["reps"]):
                paid = [0, 0]
                previous = [[0] * 8, [0] * 8]
                for edge in range(edges):
                    base = 18 * (rep * edges + edge)
                    unions = []
                    for j in range(2):
                        ds = [min(n, 64 * raw[base + 8 * j + g]) for g, n in enumerate(sizes)]
                        hit = (
                            sum(map(min, previous[j], ds))
                            if j
                            else raw[base + 16] + 256 * raw[base + 17]
                        )
                        paid[j] += 2 * sum(ds) - hit
                        unions.append(sum(ds) + sum(previous[j]) - hit)
                        previous[j] = ds
                    if edge:
                        local.append((unions[0] - unions[1], i, rep, edge))
                for j, policy in enumerate(("fresh", "shared")):
                    self.assertEqual(paid[j], bills.pop((run["name"], rep, policy)))
                worst = max(worst, (paid[1] / paid[0], i, rep))
        self.assertFalse(bills)
        self.assertEqual(worst[1:], self.data["select"]["weak"][:2])
        local.sort()
        for key, pos in (("median", len(local) // 2), ("least", 0), ("most", -1)):
            self.assertEqual(local[pos][1:], self.data["select"][key])

    def test_examples_and_error_witnesses(self):
        runs = self.data["runs"]
        indices = {run["name"]: i for i, run in enumerate(runs)}
        previous = {}
        wanted = set(self.data["select"].values())
        witnesses = []
        for row in read(FOLDER / "decisions.csv"):
            run, rep, edge = indices[row["run"]], int(row["rep"]), int(row["edge"])
            identity = (run, rep, row["policy"])
            key = (run, rep, edge)
            if key in wanted:
                a, b, hit = previous[identity], int(row["candidate"]), int(row["reuse"])
                result = middle(runs[run], rep, edge)[row["policy"]]
                self.assertEqual(result, (a, b, hit, a + int(row["reference"])))
            previous[identity] = int(row["candidate"])
            if row["decision"] != row["truth"]:
                witnesses.append(
                    dict(
                        run=run,
                        rep=rep,
                        edge=edge,
                        policy=row["policy"],
                        decision=row["decision"],
                        truth=row["truth"],
                        reason=row["reason"],
                    )
                )
        self.assertTrue(witnesses)
        self.assertCountEqual(witnesses, self.data["errors"])
        i, r, k = self.data["select"]["error"]
        self.assertTrue(
            any((i, r) == (w["run"], w["rep"]) and w["edge"] in (k - 1, k) for w in witnesses)
        )

    def test_figure_at_median(self):
        svg = figure(self.data)
        self.assertEqual(svg, (FOLDER / "figure.svg").read_text(encoding="utf8"))
        text = " ".join(ET.fromstring(svg).itertext())
        run, rep, i = self.data["select"]["median"]
        for *_, paid in middle(self.data["runs"][run], rep, i).values():
            self.assertIn(f"{paid:,} paid", text)
        self.assertIn(format(self.data["summary"]["overall"]["mean"], ".2%"), text)
        for bad in (0, len(self.data["runs"][run]["steps"]) - 1):
            with self.assertRaisesRegex(ValueError, "interior checkpoint"):
                middle(self.data["runs"][run], rep, bad)
