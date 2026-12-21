"""Exact arithmetic and black-box callback contracts for paired audits."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import product
from math import floor
import unittest

import numpy as np

from src.difference import PairResult, SCALE, audit_pair, bet_fraction, wealth_after


class IntegerEvidence(unittest.TestCase):
    def test_stake_matches_rational_formula(self):
        def reference(n, t, m, h, boundary):
            u = Fraction(boundary - m, n - t)
            v = Fraction(m, t + 32)
            q = Fraction(h + 4, t + 32) - v * v
            a = 256 * (u - v) * (1 - u) / (q + (u - v) ** 2)
            return max(0, min(230, floor(a)))

        for n in (1, 4, 10):
            for t in range(n):
                for h in range(t + 1):
                    for m in range(-h, h + 1, 2):
                        for b in (-n, 1 - n, 0, 1, n // 3 + 1, n):
                            args = n, t, m, h, b
                            self.assertEqual(bet_fraction(*args), reference(*args), args)
        self.assertEqual(bet_fraction(120, 85, 0, 0, 6), 230)
        self.assertEqual(bet_fraction(4, 0, 0, 0, 4), 0)

    def test_exact_numerator_denominator_and_no_bet_regions(self):
        wealth = (1 << 200) + 37
        for r in range(1, 8):
            for need in range(-r - 1, r + 2):
                for s, d, a in product((-1, 1), (-1, 0, 1), (0, 1, 123, 230)):
                    if -r <= need < r:
                        denominator = 256 * (r - need)
                        numerator = denominator + a * (need - r * s * d)
                        self.assertGreater(numerator, 0)
                        expected = floor(Fraction(wealth * numerator, denominator))
                    else:
                        expected = wealth
                    args = wealth, r, need, a, [d], s
                    self.assertEqual(wealth_after(*args), expected, args)

    def test_batch_updates_each_draw_before_rounding_again(self):
        for sign in (-1, 1):
            values = [0, 1, -1, 0, 0, -1, 1]
            w, r, need, a = SCALE + 13, 12, 2, 193
            for d in values:
                u = Fraction(need, r)
                w = floor(w * (1 + Fraction(a, 256) * (u - sign * d) / (1 - u)))
                need -= sign * d
                r -= 1
            self.assertEqual(wealth_after(SCALE + 13, 12, 2, a, values, sign), w)

    def test_conditional_expected_wealth_under_each_null(self):
        # Sum over every possible next draw, with multiplicity. No simulation.
        for n in range(1, 7):
            for losses in range(n + 1):
                for repairs in range(n - losses + 1):
                    multiplicity = {-1: repairs, 0: n - losses - repairs, 1: losses}
                    for sign in (-1, 1):
                        for need in range(-n, sign * (losses - repairs) + 1):
                            for fraction in (1, 115, 230):
                                total = sum(
                                    count * wealth_after(SCALE, n, need, fraction, [d], sign)
                                    for d, count in multiplicity.items()
                                )
                                self.assertLessEqual(total, n * SCALE)


class PairedRequests(unittest.TestCase):
    def test_single_item_every_transition(self):
        for old, new in product((False, True), repeat=2):
            result = audit_pair([1], lambda ids: np.array([[old], [new]]), 0, den=40)
            outcome, group = ("block", 0) if old and not new else ("ship", -1)
            self.assertEqual(result, PairResult(outcome, group, 1, (1,), 1, "count"))
            with self.assertRaises(FrozenInstanceError):
                result.calls = 99

    def test_change_at_and_above_three_points(self):
        hits = np.zeros((2, 100), dtype=bool)
        hits[0, :4] = True
        for recovered, expected in ((True, "ship"), (False, "block")):
            hits[1, 5] = recovered
            result = audit_pair([100], lambda ids: hits[:, ids], 7, den=2, batch=100)
            self.assertEqual(
                (result.outcome, result.calls, result.reason), (expected, 100, "count")
            )

    def test_synchronized_orders_isolation_and_retirement(self):
        sizes = [1, 8, 9]
        hits = np.zeros((2, sum(sizes)), dtype=bool)
        hits[0, 1:9] = True
        hits[1, 9:] = True
        requests = []

        def ask(ids):
            self.assertEqual(ids.dtype, np.int64)
            self.assertFalse(ids.flags.writeable)
            with self.assertRaises(ValueError):
                ids.flags.writeable = True
            requests.append(ids.tolist())
            sizes[:] = [1]
            return hits[:, ids]

        result = audit_pair(sizes, ask, 719, den=10**12, batch=3)
        self.assertEqual(result, PairResult("block", 1, 2, (1, 6, 6), 13, "count"))
        a = (np.random.default_rng([719, 1]).permutation(8) + 1).tolist()
        b = (np.random.default_rng([719, 2]).permutation(9) + 9).tolist()
        self.assertEqual(requests, [[0] + a[:3] + b[:3], a[3:6] + b[3:6]])
        self.assertEqual(len(set(requests[0] + requests[1])), result.calls)

    def test_lowest_blocker_and_full_round_charge(self):
        hits = np.array([[True] * 12, [False] * 12])
        result = audit_pair([3, 2, 7], lambda ids: hits[:, ids], 5, den=40, batch=3)
        self.assertEqual(result, PairResult("block", 0, 1, (3, 2, 3), 8, "count"))

    def test_early_wealth_exits_and_mixed_clearance(self):
        hits = np.zeros((2, 1065), dtype=bool)
        hits[1, :1000] = True
        passing = audit_pair([1000, 65], lambda ids: hits[:, ids], 0, den=40)
        self.assertEqual(passing, PairResult("ship", -1, 1, (64, 64), 128, "wealth"))
        # A deterministic block in the same round takes precedence over another task's clear.
        hits[0, 1000] = True
        failing = audit_pair([1000, 1], lambda ids: hits[:, ids], 0, den=40)
        self.assertEqual(failing, PairResult("block", 1, 1, (64, 1), 65, "count"))
        # All losses. The block-side stake starts at zero, then rises in round two.
        early = audit_pair([1000], lambda ids: hits[::-1, ids], 0, den=40)
        self.assertEqual(early, PairResult("block", 0, 2, (128,), 128, "wealth"))

    def test_invalid_reply_or_failed_callback_cannot_trigger_a_retry(self):
        for wrong in (
            np.zeros((4, 2), dtype=bool),
            np.zeros((2, 4), dtype=np.int8),
            np.ones((2, 5), dtype=bool),
            np.ma.masked_all((2, 4), dtype=bool),
            [[True] * 4, [False] * 4],
        ):
            with self.assertRaises(ValueError):
                audit_pair([4], lambda ids: wrong, 0, den=40)
        calls = []

        def timeout(ids):
            calls.append(len(ids))
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            audit_pair([12], timeout, 0, den=40, batch=3)
        self.assertEqual(calls, [3])

    def test_design_validation_precedes_any_query(self):
        params = dict(sizes=[2], ask=self.fail, seed=0, den=40)
        for change in (
            dict(sizes=[]),
            dict(sizes=[1, 0]),
            dict(sizes=[True]),
            dict(sizes=[1.0]),
            dict(sizes=[1 << 63]),
            dict(sizes=2),
            dict(den=1),
            dict(den=True),
            dict(seed=-1),
            dict(batch=0),
            dict(pct=100),
            dict(pct=-1),
            dict(ask=None),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_pair(**(params | change))
