"""Information release, cache persistence and the two endpoint controls."""

import unittest

import numpy as np

from scripts.restarts import match, plan
from src.chain import replay_seed
from src.incumbent import audit_offers, audit_phases


class PhaseTests(unittest.TestCase):
    def test_disclosure_then_choice_and_a_surviving_reference(self):
        # Both initial models perfect. Use the observed IDs to select a
        # losing third model. Do not disclose any ID from the new order.
        n = 2048
        hits = {name: np.ones(n, dtype=bool) for name in "abcd"}
        batches = []
        messages = []
        blocked = set()

        def score(key, ids):
            batches[-1].append((key, ids.tolist()))
            return hits[key][ids]

        def disclose(group):
            self.assertEqual(len(group), 1)
            self.assertEqual(group[0].incumbent, "a")
            self.assertEqual(group[0].next_incumbent, "b")
            messages.append(group)
            sampled = {i for name, ids in batches[0] if name == "b" for i in ids}
            blocked.update(set(range(n)) - sampled)
            hits["c"][list(blocked)] = False

        def choose(old, bits):
            self.assertEqual(len(messages), int(bool(bits)))
            batches.append([])
            return "bcd"[len(bits)]

        got = audit_phases(
            [n], "a", 3, choose, score, boundaries=(1,), disclose=disclose, seeds=[327, 99]
        )
        self.assertEqual([r.audit.outcome for r in got], ["ship", "block", "ship"])
        self.assertEqual(got[2].incumbent, "b")
        self.assertGreater(got[1].reference_misses, 0)
        self.assertGreater(got[2].reused, 0)
        spent = {(name, i) for edge in batches for name, ids in edge for i in ids}
        self.assertEqual(len(spent), sum(x.paid for x in got))
        self.assertEqual(len(spent), sum(len(ids) for b in batches for _, ids in b))

    def test_endpoints_reproduce_live_controls(self):
        rng = np.random.default_rng(220)
        models = {
            k: rng.random(523) < p for k, p in zip("abcdef", (0.68, 0.76, 0.5, 0.8, 0.79, 0.95))
        }
        args = (
            [266, 257],
            "a",
            5,
            lambda old, bits: "bcdef"[len(bits)],
            lambda k, ids: models[k][ids],
        )
        for name in ("shared", "fresh"):
            cuts, markers = plan(5)[name]
            seeds = [replay_seed("tiny", 1, m) for m in markers]
            direct = audit_offers(*args, policy=name, seeds=seeds)
            grouped = audit_phases(*args, boundaries=cuts, seeds=seeds)
            self.assertEqual(grouped, direct)
        self.assertEqual(plan(5)["pairs"], ((2, 4), (0, 2, 4)))
        self.assertEqual(plan(5)["once"], ((1,), (0, None)))
        self.assertEqual(plan(1)["once"], ((), (0,)))
        self.assertEqual(plan(10)["eights"], ((8,), (0, 8)))

    def test_callbacks_cannot_continue_after_disclosure_failure(self):
        calls = []

        def choose(old, bits):
            calls.append(bits)
            return "bc"[len(bits)]

        def stop(_):
            raise RuntimeError("disclosure failed")

        with self.assertRaisesRegex(RuntimeError, "disclosure failed"):
            audit_phases(
                [3],
                "a",
                2,
                choose,
                lambda _, ids: np.ones(len(ids), bool),
                boundaries=(1,),
                disclose=stop,
                seeds=(14, 15),
            )
        self.assertEqual(calls, [()])

    def test_invalid_phase_boundary_stops_before_scoring(self):
        for cuts in ((False,), (0,), (4,), (1, 1), (2, 1), (np.bool_(1),)):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                audit_phases([1], "a", 4, self.fail, self.fail, boundaries=cuts)
        for seeds in ((17,), (1, 2, 3), (17, 17)):
            with self.assertRaises(ValueError):
                audit_phases([1], "a", 4, self.fail, self.fail, boundaries=(2,), seeds=seeds)
        with self.assertRaises(ValueError):
            audit_phases([1], "a", 4, self.fail, self.fail, boundaries=(2,), disclose=1)

    def test_changed_original_bill_is_not_an_equivalent_control(self):
        row = {"run": "x", "policy": "shared", "paid": 104}
        with self.assertRaises(ValueError):
            match([row], iter([{"run": "x", "policy": "shared", "paid": "105"}]))
