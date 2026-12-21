"""Check the fresh false clearance against the published Boolean archive."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import decision_miss as miss
import verify_decisions as v


class DecisionMiss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selected = miss.cases(v.ROOT / "decisions")
        cls.name, cls.rep = next(iter(cls.selected))
        cls.paths, cls.bills = cls.selected[cls.name, cls.rep]
        cls.steps, cls.hits = next(
            (steps, hits)
            for name, _, _, steps, hits, _ in v.panels(v.ROOT / "decision_inputs")
            if name == cls.name
        )

    def test_replay_and_residual_cache_cost(self):
        self.assertEqual(list(self.selected), [("falcon-with-cc-1B-5", 16)])
        with patch.object(miss, "cases", return_value=self.selected):
            result = miss.report(v.ROOT)
        for line in (
            "Offer 24  60,000 -> 65,000  false clearance in 17 rounds",
            "boolq full 2,082 -> 1,981 of 3,270 (loss 101, block at 99)",
            "sampled 314 -> 332 of 512 correct",
            "756.01x at 448 -> 2,359.91x at 512 (threshold 1,080x)",
            "paid 6,862 / 6,862 (+0)",
            "refs 65,000 / 60,000  paid 6,010 / 8,656 (-2,646)",
            "Same incumbent again at 67,500, caches differ",
            "refs 67,500 / 67,500  paid 5,517 / 4,872 (+645)",
            "fresh 249,847 vs forced 251,848 (-2,001 scores)  final 69,369 / 69,369",
        ):
            self.assertIn(line, result)

    def test_wrong_crossing_cannot_be_explained(self):
        row = self.paths["fresh"][24]
        depths = [int(row[task]) for task in v.TASKS]
        depths[list(v.TASKS).index("boolq")] += 64
        orders = v.draw(self.name, self.rep, 24)
        old, new = (self.hits[self.steps.index(int(row[k]))] for k in ("ref", "step"))
        with self.assertRaisesRegex(ValueError, "wrong crossing"):
            list(miss.witness(old, new, orders, depths, 1080))

    def test_bad_reference_or_cache_bill_fails(self):
        for field in ("ref", "reuse", "paid"):
            with self.subTest(field=field):
                paths = deepcopy(self.paths)
                paths["oracle_fresh"][0][field] = "999999"
                with self.assertRaisesRegex(ValueError, "oracle_fresh offer 0"):
                    miss.replay(self.name, self.rep, self.steps, self.hits, paths, self.bills)


if __name__ == "__main__":
    unittest.main()
