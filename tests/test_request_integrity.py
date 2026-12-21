"""Reject ambiguous task declarations and changes to the submitted ID vector."""

import unittest

import numpy as np

from src.chain import audit_chain
from src.difference import audit_pair
from src.gate import audit
from src.incumbent import audit_offers, audit_phases
from src.peak import audit_peaks


def choose(incumbent, history):
    return "b"


class RequestIntegrity(unittest.TestCase):
    def test_direction_depends_on_the_declared_order(self):
        def score(name, ids):
            return np.full(len(ids), name == "a", dtype=bool)

        def verdict(names):
            return audit_chain((1,), names, score, seeds=(5,))[0].audit.outcome

        self.assertEqual(verdict(iter(("a", "b"))), "block")
        self.assertEqual(verdict(np.array(["b", "a"])), "ship")
        self.assertEqual(verdict("ab"), "block")
        self.assertEqual(verdict({"b": 2, "a": 1}), "ship")
        for names in (
            {"a", "b"},
            frozenset("ab"),
            np.ma.array(["a", "b"], mask=[False, True]),
        ):
            with self.subTest(names=names), self.assertRaises(ValueError):
                audit_chain((1,), names, self.fail, seeds=(5,))

    def test_ordered_configuration_required_before_scoring(self):
        for sizes in ({1, 2}, {1: "a", 2: "b"}, np.ma.array([1, 2], mask=[True, False])):
            with self.assertRaises(ValueError):
                audit_chain(sizes, ("a", "b"), self.fail, seeds=(5,))
            with self.assertRaises(ValueError):
                audit_pair(sizes, self.fail, 5, den=40)
            with self.assertRaises(ValueError):
                audit_offers(sizes, "a", 1, self.fail, self.fail, seeds=(5,))
        with self.assertRaises(ValueError):
            audit_chain((1,), ("a", "b", "c"), self.fail, seeds={5, 6})
        with self.assertRaises(ValueError):
            audit_offers((1,), "a", 2, self.fail, self.fail, seeds={5, 6})
        with self.assertRaises(ValueError):
            audit_phases((1,), "a", 2, self.fail, self.fail, boundaries={1}, seeds=(5, 6))

    def test_one_hit_cannot_be_counted_twice(self):
        def score(name, ids):
            self.assertFalse(ids.flags.writeable)
            if name == "a":
                return np.ones(len(ids), bool)
            # A single int64 zero becomes two int32 zeros. Two hits would
            # wrongly clear a two-hit hurdle without ever reading item one.
            ids.dtype = np.int32
            return ids == 0

        for policy in ("complete", "eager", "commit", "lazy", "record", "terminal"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "request"):
                audit_peaks((2,), "a", 1, choose, score, policy=policy, batch=1)

    def test_no_single_answer_broadcast_across_two_cache_slots(self):
        def score(name, ids):
            if name == "b":
                ids.dtype = "V16"
            return np.ones(ids.shape, bool)

        for window in (1, 2):
            with self.assertRaisesRegex(ValueError, "request"):
                audit_chain((2,), ("a", "b"), score, seeds=(5,), lookahead_batches=window)

    def test_fixed_gate_checks_width_before_consuming_error_bits(self):
        def truncated(ids):
            ids.dtype = "V16"
            return np.zeros(ids.shape, bool)

        with self.assertRaisesRegex(ValueError, "per query"):
            audit([np.arange(2, dtype=np.int64)], np.zeros(2), truncated, 5)

    def test_even_an_original_width_reply_cannot_hide_mutated_metadata(self):
        for field, value in (("dtype", np.uint64), ("shape", (1, 2)), ("strides", (0,))):

            def score(name, ids):
                self.assertEqual(ids.shape, (2,))
                setattr(ids, field, value)
                return np.ones(2, bool)

            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "request"):
                    audit_pair((2,), lambda ids: np.stack([score("a", ids)] * 2), 5, den=40)
                with self.assertRaisesRegex(ValueError, "request"):
                    audit_chain((2,), ("a", "b"), score, seeds=(5,))
                with self.assertRaisesRegex(ValueError, "request"):
                    audit_offers((2,), "a", 1, choose, score, seeds=(5,))
                with self.assertRaisesRegex(ValueError, "request"):
                    audit_peaks((2,), "a", 1, choose, score)

    def test_ordered_generators_and_local_views_preserve_bills(self):
        def score(name, ids):
            view = ids.reshape(-1, 1)
            return (view >= 0).ravel()

        names = ("a", "b", "c")
        seeds = (11, 12)
        expected = audit_chain([2, 3], names, score, seeds=seeds, batch=2)
        actual = audit_chain(iter([2, 3]), iter(names), score, seeds=iter(seeds), batch=2)
        self.assertEqual(expected, actual)
        self.assertEqual([row.paid for row in actual], [10, 5])
