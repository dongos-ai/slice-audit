import unittest
import numpy as np
from check_update import check
from src.gate import BLOCK, SHIP, audit, bucketize, full, witness_only
from src.design import PROBE


class ReuseTests(unittest.TestCase):
    def test_exact_policy_all_thresholds(self):
        rng = np.random.default_rng(114)
        for n in (1, 19, 20, 21, 39, 40, 41, 100, 127, 128, 129, 1961):
            sizes = [n, 2 * n + 3, 3]
            groups = np.repeat(np.arange(3), sizes)
            sets = bucketize(groups, np.ones(len(groups), bool))
            for k in (0, n // 20, n // 20 + 1, n):
                errors = np.zeros(len(groups), bool)
                errors[rng.choice(n, k, replace=False)] = True
                rank = rng.normal(size=len(groups))
                for batch in (1, 11, 128, 4096):
                    visited = []

                    def oracle(ix):
                        visited.extend(ix.tolist())
                        return errors[ix]

                    r = witness_only(sets, rank, oracle, batch=batch)
                    self.assertEqual(r.outcome, full(sets, errors))
                    self.assertEqual(len(set(visited)), r.calls)
                    self.assertEqual(len(visited), r.calls)
                    if r.outcome == SHIP:
                        self.assertEqual(len(visited), len(errors))
                    else:
                        self.assertGreater(int(errors[visited].sum()), n // 20)

    def test_malformed_responses_are_not_passes(self):
        ids = [np.arange(5)]
        for fn in (lambda x: x, lambda x: np.zeros(len(x) - 1, bool)):
            self.assertRaises(ValueError, witness_only, ids, np.ones(5), fn)
        self.assertRaises(ValueError, witness_only, ids, np.ones(5), lambda i: i < 0, batch=0)

    def test_default_parameters_match_frozen_probe(self):
        ix = [np.arange(2000)]
        rank = np.arange(2000, dtype=np.uint32)
        wrong = rank >= 1899
        self.assertEqual(
            audit(ix, rank, lambda i: wrong[i], 52),
            audit(ix, rank, lambda i: wrong[i], 52, **PROBE),
        )
        self.assertEqual(audit(ix, rank, lambda i: wrong[i], 52).calls, 128)

    def test_csv_tool(self):
        rows = [
            dict(
                id=str(i),
                group="a",
                reference="yes",
                label="yes",
                candidate="no" if i < 101 else "yes",
                risk=str(-i),
            )
            for i in range(2000)
        ]
        for method in ("exact", "focused", "uniform"):
            result = check(rows, method, seed=33, compare=True)
            self.assertEqual(result["validation"]["census"], BLOCK)
            if method != "uniform":
                self.assertEqual(result["audit"]["calls"], 128)
                self.assertTrue(result["validation"]["agrees"])
        rows[0]["reference"] = "no"
        self.assertEqual(check(rows)["eligible"], 1999)
        self.assertRaises(ValueError, check, rows + [rows[0]])
        self.assertRaises(ValueError, check, [])
        self.assertRaises(ValueError, check, [{}])
        rows[0]["risk"] = "NaN"
        self.assertRaises(ValueError, check, rows)
