"""Distinguish private bounded draws from seeded reproduction and prefetch."""

from dataclasses import replace
from itertools import product
from math import factorial
import unittest
from unittest.mock import patch

import numpy as np

from src.chain import audit_chain
from src.difference import _private_orders, audit_pair
from src.incumbent import audit_phases
from src.session import AuditPlan


def correct(_, ids):
    return np.ones(len(ids), bool)


class PrivateOrders(unittest.TestCase):
    def test_private_session_replays_without_resampling(self):
        plan = AuditPlan({"a": 32, "b": 48}, np.ones(80, bool))
        with patch("src.difference.randbelow", return_value=0) as draw:
            reply = plan.run(lambda ids: dict.fromkeys(ids, False))
            self.assertIsNone(reply.seed)
            self.assertEqual(len(reply.priorities), 80 * 8)
            self.assertEqual(plan.replay(reply), reply)
            self.assertEqual(draw.call_count, 79)
        for bad in (
            replace(reply, seed=1),
            replace(reply, priorities=b""),
            replace(reply, priorities=bytes(80 * 8)),
        ):
            with self.assertRaises(ValueError):
                plan.replay(bad)

    def test_priorities_restrict_to_independent_uniform_task_orders(self):
        plan = AuditPlan({"a": 3, "b": 2}, np.ones(5, bool), method="uniform")
        counts = {}
        for stream in product(range(5), range(4), range(3), range(2)):
            with patch("src.difference.randbelow", side_effect=stream):
                r = plan.run(lambda ids: dict.fromkeys(ids, False))
                sample = r.transcript[0][0]
                counts[sample] = 1 + counts.get(sample, 0)
        self.assertEqual(len(counts), 12)
        self.assertEqual(set(counts.values()), {10})

    def test_every_small_product_permutation_once(self):
        seen = set()
        for stream in product(range(3), range(2), range(2)):
            with patch("src.difference.randbelow", side_effect=stream) as draw:
                a, b = _private_orders((3, 2))
            self.assertEqual([c.args[0] for c in draw.call_args_list], [3, 2, 2])
            self.assertEqual(sorted(a), [0, 1, 2])
            self.assertEqual(sorted(b), [3, 4])
            seen.add((tuple(a), tuple(b)))
        self.assertEqual(len(seen), factorial(3) * factorial(2))

    def test_pair_uses_bounded_draws_only_without_replay_seed(self):
        ids = []

        def answer(rows):
            ids.extend(rows)
            return np.ones((2, len(rows)), bool)

        with patch("src.difference.randbelow", side_effect=[0, 1, 0]) as draw:
            audit_pair([3, 2], answer, den=80)
            self.assertEqual(ids, [2, 1, 0, 4, 3])
            audit_pair([3, 2], answer, 123, den=80)
            self.assertEqual(draw.call_count, 3)

    def test_reveal_then_choose_then_redraw(self):
        log = []

        def choose(old, bits):
            log.append(("choose", len(bits)))
            return "bcd"[len(bits)]

        def bounded(limit):
            log.append(("rng", limit))
            return 0

        with patch("src.difference.randbelow", side_effect=bounded):
            out = audit_phases(
                [2],
                "a",
                3,
                choose,
                correct,
                boundaries=[1],
                disclose=lambda offers: log.append(("report", len(offers))),
            )
        self.assertEqual(
            log,
            [
                ("choose", 0),
                ("rng", 2),
                ("report", 1),
                ("choose", 1),
                ("rng", 2),
                ("choose", 2),
            ],
        )
        self.assertEqual([x.reused for x in out], [0, 2, 2])

    def test_prefetch_reuses_hidden_order_and_normalizes_numpy_integers(self):
        sizes = np.array([127, 129], dtype=np.uint64)
        for shared in (False, True):
            for seeds in (None, [8] if shared else [8, 21]):
                seen = set()

                def score(key, ids):
                    self.assertEqual(ids.dtype, np.dtype(np.int64))
                    self.assertFalse(ids.flags.writeable)
                    for i in ids:
                        self.assertNotIn((key, i), seen)
                        seen.add((key, i))
                    return correct(key, ids)

                with patch("src.difference.randbelow", return_value=0) as draw:
                    result = audit_chain(
                        sizes,
                        "abc",
                        score,
                        shared=shared,
                        seeds=seeds,
                        batch=np.uint8(64),
                        lookahead_batches=np.uint8(8),
                    )
                    self.assertEqual(draw.call_count, 0 if seeds else (1 if shared else 2) * 254)
                self.assertEqual(sum(r.paid for r in result), len(seen))
                self.assertTrue(all((r.seed is None) == (seeds is None) for r in result))
                if seeds is not None:
                    same = audit_chain(
                        [127, 129],
                        "abc",
                        correct,
                        shared=shared,
                        seeds=seeds,
                        batch=64,
                        lookahead_batches=8,
                    )
                    self.assertEqual(result, same)

    def test_oversized_or_boolean_input_fails_before_any_purchase(self):
        for sizes in ([np.uint64(2**63)], [np.bool_(True)]):
            with self.assertRaises(ValueError):
                audit_chain(sizes, "ab", self.fail, lookahead_batches=2)
        for x in [True, np.bool_(True)]:
            with self.assertRaises(ValueError):
                audit_chain([4], "ab", self.fail, lookahead_batches=2, batch=x)
