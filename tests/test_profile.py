import asyncio
import itertools
import unittest
from fractions import Fraction
from math import comb

import numpy as np

from scripts.check_profile import check_modes, exact
from src.bounds import RISK_DEN
from src.profile import decide, mass, support
from src.race import race, async_race, other_groups
from src.releases import target_sets, edges, POLICIES


class Evidence(unittest.TestCase):
    def test_profiled_likelihood_matches_full_scan(self):
        self.assertGreater(check_modes(4), 10000)

    def test_mass_is_probability_up_to_common_factor(self):
        for n in range(1, 11):
            for m, f in itertools.product(range(n + 1), repeat=2):
                self.assertEqual(sum(mass(n, m, x, f) for x in range(m + 1)), comb(n, m))

    def test_exact_optional_stops(self):
        for a, b, k, g, batch, pivot in [
            (6, 6, 3, 1, 1, None),
            (3, 12, 4, 1, 1, None),
            (11, 6, 7, 3, 2, 6),
        ]:
            row = exact(a, b, k, g, batch, pivot)
            self.assertLessEqual(Fraction(row["false_clear"]), Fraction(1, RISK_DEN))
            self.assertLessEqual(Fraction(row["false_block"]), Fraction(1, g * RISK_DEN))

    def test_alternatives_feasible(self):
        for a, b in [(2, 100), (800, 0), (0, 800), (400, 140)]:
            for clear in (False, True):
                for i, j, w in support(a, b, max(1, (a + b) // 20), clear):
                    self.assertTrue(0 <= i <= a and 0 <= j <= b and w > 0)
                if a == 0:
                    continue
                for i, j, w in support(a, b, b + 1, clear, b, 10):
                    self.assertTrue(0 <= i <= a and 0 <= j <= b and w > 0)

    def test_other_task_only(self):
        c = [(9, 4), (15, 10), (2, 0)]
        self.assertEqual(other_groups(c)[0], other_groups([(9, 0), *c[1:]])[0])
        self.assertNotEqual(other_groups(c)[1], other_groups([(9, 0), *c[1:]])[1])
        for state in [((10, 9, 10), (1, 1, 1)), ((10, 11, 0), (1, 1, 1))]:
            with self.assertRaises(ValueError):
                decide(*state, 3, 2)


class Driver(unittest.TestCase):
    def test_hard_limit_and_omitted_groups(self):
        ref = np.ones(100, bool)
        rule = target_sets([100], ref)
        self.assertEqual(rule.vote(np.arange(100) < 3), "ship")
        self.assertEqual(rule.vote(np.arange(100) < 4), "block")
        never = target_sets([100], ~ref)
        self.assertEqual(never.run("paired", self.fail, 0).calls, 0)
        self.assertEqual(
            list(edges([1, 2, 4, 5, 7, 9, 11], "anchor")), [(0, 1), (0, 2), (0, 3), (0, 4), (5, 6)]
        )

    def test_charges_match_callback_no_duplicates(self):
        rng = np.random.default_rng(103)
        ref = rng.random(1120) > 0.4
        wrong = np.logical_xor(~ref, rng.random(1120) < 0.07)
        rule = target_sets([365, 420, 335], ref)
        for method in POLICIES:
            rows = []

            def ask(idx):
                rows.extend(idx.tolist())
                return wrong[idx]

            rec = rule.run(method, ask, 101, detail=True)
            self.assertEqual(len(set(rows)), len(rows))
            self.assertEqual(len(rows), rec.calls)
            self.assertLessEqual(rec.calls, len(wrong))
            self.assertTrue(rec.checks)
            if method == "routed":
                self.assertTrue(any(r["cell"] == -1 for r in rec.checks))

    def test_uniform_fallthrough(self):
        rng = np.random.default_rng(50)
        old = rng.random(480) < 0.7
        wrong = old.copy()
        rule = target_sets([160] * 3, old)
        original = rule.run("uniform", wrong.__getitem__, 7)
        routed = rule.run("routed", wrong.__getitem__, 7)
        self.assertEqual(routed, original)

    def test_no_silent_retry(self):
        n = 200
        groups = [np.arange(n)]
        with self.assertRaises(ValueError):
            race(groups, np.zeros(n), lambda _: np.array([True]), 2)
        with self.assertRaises(ValueError):
            race(groups + groups, np.zeros(n), lambda _: self.fail(), 2)
        with self.assertRaises(ValueError):
            race(groups, np.zeros(n), lambda _: self.fail(), 2, pool=True)

        def fail(_):
            raise RuntimeError("interrupt")

        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            race(groups, np.zeros(n), fail, 2)

    def test_sync_and_async_agree(self):
        groups = [np.arange(900)]
        bad = np.arange(900) % 17 == 1
        scores = np.arange(900, dtype=float)

        async def ask(ids):
            return bad[ids]

        self.assertEqual(
            race(groups, scores, bad.__getitem__, 5, detail=True),
            asyncio.run(async_race(groups, scores, ask, 5, detail=True)),
        )
