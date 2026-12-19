import unittest
import numpy as np

from src.gate import audit, full, bucketize, BLOCK, SHIP, low_margin
from src.data import training_masks, canonical
from src.evaluate import fixed_decisions, apportioned, boot


class GateTests(unittest.TestCase):
    def setUp(self):
        self.n = 2000
        self.groups = np.repeat(np.arange(8), self.n)
        self.sets = bucketize(self.groups, np.ones(len(self.groups), dtype=bool))
        self.high = -np.tile(np.arange(self.n, dtype=float), 8)

    def checked(self, errors, risk=None, **kwargs):
        asked = np.zeros(len(errors), bool)

        def oracle(idx):
            self.assertEqual(len(idx), len(np.unique(idx)))
            self.assertFalse(asked[idx].any())
            asked[idx] = True
            return errors[idx]

        rec = audit(
            self.sets, self.high if risk is None else risk, oracle, 68, detail=True, **kwargs
        )
        self.assertEqual(int(asked.sum()), rec.calls)
        self.assertLessEqual(rec.calls, len(asked))
        return rec

    def test_deterministic_witness_uses_counts_only(self):
        wrong = np.zeros(len(self.groups), dtype=bool)
        wrong[4000:4101] = True
        r = self.checked(wrong, prefix=64, extra=512)
        self.assertEqual((r.outcome, r.reason, r.group), (BLOCK, "count", 2))
        self.assertEqual(r.calls, 8 * 64 + 128)
        self.assertEqual(r.rounds, 2)

    def test_exact_five_percent_is_clear(self):
        wrong = np.zeros(len(self.groups), dtype=bool)
        wrong[0:100] = True
        self.assertEqual(full(self.sets, wrong), SHIP)
        r = self.checked(wrong, prefix=128, extra=512)
        self.assertEqual(r.outcome, SHIP)
        self.assertTrue(any(item.get("bad") == 1 for item in r.checks))
        wrong[100] = True
        self.assertEqual(full(self.sets, wrong), BLOCK)

    def test_bad_ranking_cannot_avoid_uniform_remainder(self):
        wrong = np.zeros(len(self.groups), dtype=bool)
        wrong[-1000:] = True
        r = self.checked(wrong)
        self.assertEqual(r.outcome, BLOCK)
        self.assertGreater(r.rounds, 1)

    def test_everything_good_and_tiny_locales(self):
        wrong = np.zeros(len(self.groups), dtype=bool)
        r = self.checked(wrong)
        self.assertEqual(r.outcome, SHIP)
        self.assertLess(r.calls, len(wrong))
        small = [np.arange(2), np.arange(2, 9)]
        r = audit(small, np.zeros(9), lambda i: wrong[i], 0, prefix=128)
        self.assertEqual(r.outcome, SHIP)
        self.assertEqual(r.calls, 9)

    def test_ties_are_stable(self):
        risk = np.ones_like(self.high)
        errors = np.arange(len(risk)) % 31 == 0
        a = self.checked(errors, risk)
        b = self.checked(errors, risk)
        self.assertEqual(a, b)

    def test_malformed_inputs(self):
        self.assertRaises(ValueError, bucketize, [1, 2], np.array([True, False]))
        self.assertRaises(ValueError, audit, self.sets, self.high, lambda i: [0] * len(i), 0)
        self.assertRaises(ValueError, audit, self.sets, self.high * np.nan, lambda i: i < 0, 0)

    def test_apportioned_budget(self):
        sets = [np.arange(50), np.arange(50, 117), np.arange(117, 208)]
        b = apportioned(sets, 47)
        self.assertEqual(b.sum(), 47)
        self.assertTrue((b >= 1).all())
        rulings = fixed_decisions(sets, np.zeros(208, bool), 47, 14, sets.copy(), sets.copy())
        self.assertEqual(rulings, [SHIP] * 4)

    def test_cluster_resampling_does_not_widen_constant_effect(self):
        out = boot(np.full(64, 0.25))
        self.assertEqual(out["lo"], 0.25)
        self.assertEqual(out["hi"], 0.25)

    def test_translation_families(self):
        ids = np.repeat(np.arange(100), 8)
        a, b = training_masks(ids)
        self.assertFalse(set(ids[a]) & set(ids[b]))
        self.assertEqual(b.sum(), 200)
        self.assertEqual(canonical(" Ａ. How?"), canonical("a HOW!"))
        values = np.asarray([[0.2, 0.5, 0.6], [0.1, 0.1, 0.9]])
        self.assertGreater(low_margin(values)[0], low_margin(values)[1])
