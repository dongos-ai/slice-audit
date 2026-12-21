"""Model-use accounting and an intentionally wrong first clearance."""

from contextlib import redirect_stdout
import csv
import gzip
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import anchor_uses as u
from scripts.anchor_cross import Stop


class Uses(unittest.TestCase):
    def test_candidate_purchase_counts_and_fully_cached_reference(self):
        steps = (7, 10, 20, 30, 40)
        path = [
            Stop("7", (4,), False, 8),
            Stop("7", (5,), False, 7),
            Stop("7", (4,), True, 4),
            Stop("30", (6,), True, 8),
        ]
        bill = u.by_use(steps, path)
        self.assertEqual([bill[i, "uses"] for i in (1, 2, 3)], [5, 2, 1])
        self.assertEqual([bill[i, "asked"] for i in (1, 2, 3)], [23, 11, 4])
        self.assertEqual([bill[i, "paid"] for i in (1, 2, 3)], [23, 4, 0])
        self.assertEqual(bill["eligible"], 1)
        other = bill.copy()
        other[3, "asked"], other[3, "paid"] = 6, 1
        self.assertEqual(u.differences({"least": bill, "anchor": other}, 3), (-2, 1, -1))
        with self.assertRaisesRegex(ValueError, "first use"):
            u.by_use(steps[:2], [Stop("7", (4,), False, 7)])

    def test_force_replays_after_reference_rejoins_and_resets_promoted_cache(self):
        # Deliberately hide the first candidate's 62 errors at the end.
        # All three samples look perfect. A census blocks the first promotion.
        n = 2048
        perfect = bytes([1]) * n
        hits = (perfect, perfect[:-62] + bytes(62), perfect, perfect)
        steps, oracle = (10, 20, 30, 40), (0, 0, 2, 3)
        path = [Stop(str(k), (256,), True, 512) for k in steps[:-1]]
        refs = []

        def plans(run, rep, count, incumbent):
            for offset in (0, 256, 0):
                refs.append(incumbent("anchor"))
                order = list(range(n))
                yield {"anchor": [order[offset:] + order[:offset]]}

        with (
            patch.object(u.a, "plans", plans),
            patch.object(u.v, "SIZES", (n,)),
            patch.object(u.v, "OFFSETS", (0, n)),
        ):
            replay = u.force("tiny", 0, "anchor", steps, hits, oracle, path)
            self.assertEqual(refs, [0, 0, 2])
            self.assertEqual([x.ref for x in replay], ["10", "10", "30"])
            self.assertTrue(all(r.ship for r in replay))
            self.assertEqual([x.paid for x in replay], [512, 512, 512])
            path[0] = Stop("10", (128,), True, 256)
            with self.assertRaisesRegex(ValueError, "before intervention"):
                u.force("tiny", 0, "anchor", steps, hits, oracle, path)

    def test_complete_offer_layout_on_identical_paths(self):
        v = u.v
        n = sum(v.SIZES)
        hits = [bytes([1]) * n] * 3
        panels = [("run", "", "", (10, 20, 30), hits, {})]
        with (
            TemporaryDirectory() as parent,
            patch.object(v, "panels", return_value=panels),
            patch.object(v, "REPS", 1),
        ):
            folder = Path(parent) / "anchor"
            folder.mkdir()
            with gzip.open(folder / "offers.csv.gz", "wt", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, v.HEADER)
                writer.writeheader()
                for p in u.a.POLICIES:
                    for i, ref in enumerate((10, 20)):
                        writer.writerow(
                            dict(
                                run="run", rep=0, policy=p, offer=i, ref=ref, step=ref + 10,
                                decision="ship", truth="ship", reason="count", group=-1,
                                rounds=(max(v.SIZES) + 63) // 64,
                                reference=(1 - i) * n, candidate=n, paid=(2 - i) * n, reuse=i * n,
                                **dict(zip(v.TASKS, v.SIZES, strict=True)),
                            )
                        )
            with patch.object(u.a, "plans", side_effect=AssertionError("unexpected replay")):
                stats, live, forced = u.analyze(parent)
            self.assertEqual(stats["discordant"], 0)
            self.assertEqual(live, forced)
            output = StringIO()
            with redirect_stdout(output):
                u.report(stats, live, forced)
            self.assertIn("Total saved +0 scores", output.getvalue())


if __name__ == "__main__":
    unittest.main()
