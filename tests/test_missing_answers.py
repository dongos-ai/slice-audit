"""A masked 'correct' bit must never become evidence for clearance."""

import asyncio
import unittest

import numpy as np

from src.gate import audit, bucketize, full, witness_only
from src.race import async_race, race
from src.releases import POLICIES, target_sets


def absent(ids):
    return np.ma.array(np.zeros(len(ids), bool), mask=True)


class MissingAnswerTests(unittest.TestCase):
    def setUp(self):
        self.rule = target_sets([4, 4], np.ones(8, bool))
        self.risk = np.zeros(8)

    def test_each_gate_rejects_an_unobserved_all_clear_reply(self):
        for policy in POLICIES:
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "incomplete"):
                self.rule.run(policy, absent, 9)
        with self.assertRaises(ValueError):
            witness_only(self.rule.groups, self.risk, absent)
        with self.assertRaises(ValueError):
            full(self.rule.groups, absent(self.risk))

    def test_incomplete_later_reply_cannot_erase_a_failure(self):
        for policy in POLICIES[1:]:
            batches = []

            def ask(ids):
                batches.append(ids.copy())
                errors = np.ma.array(np.zeros(len(ids), bool), mask=False)
                if len(batches) == 2:
                    errors.mask[-1] = True
                return errors

            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "incomplete"):
                self.rule.run(policy, ask, 5, batch=1)

    def test_unmasked_arrays_are_observed(self):
        for policy in POLICIES:
            result = self.rule.run(policy, lambda ids: np.ma.array(ids < 0, mask=False), 9)
            self.assertEqual(result.outcome, "ship")

    def test_missing_inputs_fail_before_query(self):
        missing = np.ma.array(self.risk, mask=True)
        idx = [np.ma.array(rows, mask=True) for rows in self.rule.groups]
        with self.assertRaises(ValueError):
            bucketize(np.arange(8), absent(self.risk))
        for gate in [audit, race]:
            with self.assertRaises(ValueError):
                gate(self.rule.groups, missing, self.fail, 42)
            with self.assertRaises(ValueError):
                gate(idx, self.risk, self.fail, 42)
        with self.assertRaises(ValueError):
            race(self.rule.groups, self.risk, self.fail, 42, baseline=absent(self.risk))

    def test_async_gate_has_the_same_contract(self):
        async def ask(ids):
            return absent(ids)

        with self.assertRaises(ValueError):
            asyncio.run(async_race(self.rule.groups, self.risk, ask, 19))
