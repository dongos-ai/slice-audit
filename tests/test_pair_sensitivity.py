"""Stress the interpretation of indexed wins without generating any new audits."""

from contextlib import redirect_stdout
import csv
from io import StringIO
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import pair_sensitivity as ps


def synthetic():
    rows = []
    for mix in ps.MIXES:
        for model, default in ps.MODELS.items():
            run = f"{mix}-{model}"
            edges = ps.IRREGULAR.get(run, default)
            size = model.split("-")[0]
            for r in range(32):
                for policy in ("fresh", "shared"):
                    # Two synthetic bills differ by one, even though matching
                    # with the next cheaper fresh repetition can reverse a win.
                    cost = 2000 * edges + 2 * r + int(policy == "fresh")
                    rows.append(
                        [
                            run,
                            mix,
                            size,
                            edges,
                            3,
                            (edges + 1) * ps.N,
                            edges * ps.N,
                            r,
                            policy,
                            cost,
                            3000 * edges,
                            edges + 1,
                            0,
                            0,
                        ]
                    )
    return rows


def stream(rows, header=ps.HEADER):
    csv_file = StringIO()
    csv.writer(csv_file).writerows([header, *rows])
    csv_file.seek(0)
    return csv_file


class Pairing(unittest.TestCase):
    def test_indexed_wins_can_be_reversed(self):
        a = [1, 10, 100]
        b = [2, 20, 200]
        stats = ps.sensitivity("toy", a, b)
        self.assertEqual((stats["matched_wins"], stats["min_wins"], stats["max_losses"]), (3, 1, 2))
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (6, 0, 3))
        self.assertEqual((stats["shared_rep"], stats["fresh_rep"]), (2, 0))
        self.assertEqual(stats["worst_saving"], -49)
        switched = ps.sensitivity("toy", a, [200, 2, 20])
        self.assertEqual(switched["matched_wins"], 1)
        self.assertEqual(switched["run_saving"], stats["run_saving"])

    def test_greedy_against_exhaustive_bijections_with_ties(self):
        for shared, fresh in product(product((1, 2, 3), repeat=3), repeat=2):
            stats = ps.sensitivity("toy", shared, fresh)
            matchings = list(permutations(fresh))
            wins = min(sum(s < f for s, f in zip(shared, p)) for p in matchings)
            losses = max(sum(s > f for s, f in zip(shared, p)) for p in matchings)
            self.assertEqual((stats["min_wins"], stats["max_losses"]), (wins, losses))
            self.assertEqual(stats["ties"], sum(shared.count(f) for f in fresh))
            self.assertEqual(stats["wins"] + stats["losses"] + stats["ties"], 9)

    def test_reject_invalid_costs(self):
        for a, b in [([], []), ([1, 2], [1]), ([0], [1]), ([1], [True]), ([1.5], [1])]:
            with self.assertRaises(ValueError):
                ps.sensitivity("toy", a, b)

    def test_label_alignment_and_corruption(self):
        rows = synthetic()
        ref = ps.read_bills(stream(rows))
        self.assertEqual(len(ref), 18)
        self.assertEqual(ref, ps.read_bills(stream(list(reversed(rows)))))
        for bad in (rows[1:], rows + [rows[0]], [rows[0][:-1]], [[*rows[0], "extra"]]):
            with self.assertRaises(ValueError):
                ps.read_bills(stream(bad))
        for key, value in dict(
            paid=0,
            policy="unknown",
            census=1,
            rep=32,
            mixture="other",
            blocked=5,
            loads=29,
            uncached=81001,
            wrong_clear=4,
        ).items():
            altered = rows[0].copy()
            altered[ps.HEADER.index(key)] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ps.read_bills(stream([altered, *rows[1:]]))

    def test_replay_path_and_deterministic_csv(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as text:
            path = Path(tmp) / "replications.csv"
            out = Path(tmp) / "sensitivity.csv"
            path.write_text(stream(synthetic()).getvalue(), encoding="utf8", newline="")
            ps.main(["--input", str(path), "--csv", str(out)])
            with out.open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertIn("576/576", text.getvalue())
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(int(r["min_wins"]) == 1 for r in rows))
        self.assertEqual(sum(int(r["cross_pairs"]) for r in rows), 18 * 32**2)

    @unittest.skipUnless(ps.ARCHIVE.exists(), "requires the published cold-chain replay")
    def test_real_bills_recover_the_original_run_effects(self):
        with ps.ARCHIVE.open(encoding="utf8", newline="") as f:
            runs = ps.read_bills(f)
        with ps.ARCHIVE.with_name("runs.csv").open(encoding="utf8", newline="") as f:
            published = list(csv.DictReader(f))
        self.assertEqual(set(runs), {r["run"] for r in published})
        worst = []
        for row in published:
            pair = runs[row["run"]]
            result = ps.sensitivity(row["run"], **pair)
            self.assertEqual(result["matched_losses"], int(row["overrun_reps"]))
            self.assertAlmostEqual(result["run_saving"], float(row["effect"]))
            self.assertGreaterEqual(result["worst_ratio"], float(row["worst_ratio"]))
            self.assertLessEqual(result["min_wins"], result["matched_wins"])
            self.assertEqual(result["wins"], 32**2)
            worst.append(result)
        self.assertEqual(min(r["worst_gap"] for r in worst), 8603)
        self.assertAlmostEqual(min(r["worst_saving"] for r in worst), 9696 / 222256)


if __name__ == "__main__":
    unittest.main()
