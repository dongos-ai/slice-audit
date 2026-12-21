"""Decision-only offers, fixed scorer identities and paid reference-cache transitions."""

from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from src.difference import audit_pair
from src.incumbent import audit_offers


class Incumbent(unittest.TestCase):
    def test_rejections_preserve_reference_and_promotion_replaces_it(self):
        # The last challenger ties the original but loses against the promoted model.
        answers = {"a": [1, 0], "b": [0, 0], "c": [0, 0], "d": [1, 1], "e": [1, 0]}
        decisions, scored = [], []

        def choose(name, prior):
            decisions.append((name, prior))
            return "bcde"[len(prior)]

        def score(name, ids):
            self.assertEqual(ids.dtype, np.int64)
            with self.assertRaises(ValueError):
                ids.flags.writeable = True
            scored.append((name, sorted(ids.tolist())))
            return np.array(answers[name], dtype=bool)[ids]

        history = audit_offers([2], "a", 4, choose, score, policy="shared", seeds=[42])
        self.assertEqual(scored, [(name, [0, 1]) for name in "abcde"])
        self.assertEqual(
            decisions,
            [
                ("a", ()),
                ("a", ("block",)),
                ("a", ("block", "block")),
                ("d", ("block", "block", "ship")),
            ],
        )
        self.assertEqual([o.audit.outcome for o in history], ["block", "block", "ship", "block"])
        self.assertEqual([o.next_incumbent for o in history], list("aadd"))
        self.assertEqual([o.reference_misses for o in history], [2, 0, 0, 0])
        self.assertEqual([o.paid for o in history], [4, 2, 2, 2])
        self.assertEqual([o.reused for o in history], [0, 2, 2, 2])

    def test_partial_cache_matches_observed_question_sets_under_each_policy(self):
        for policy in ("fresh", "shared", "limited"):
            requests = []
            seen = set()

            def choose(name, prior):
                requests.append([])
                return "bcde"[len(prior)]

            def score(name, ids):
                for i in ids.tolist():
                    self.assertNotIn((name, i), seen)
                    seen.add((name, i))
                    requests[-1].append((name, i))
                return np.full(len(ids), name in ("a", "d"), dtype=bool)

            seeds = [17, 18, 19, 20] if policy == "fresh" else [17]
            with patch("src.incumbent.audit_pair", wraps=audit_pair) as paired:
                history = audit_offers([512], "a", 4, choose, score, policy=policy, seeds=seeds)
            self.assertEqual(
                [c.args[2] for c in paired.call_args_list],
                seeds if policy == "fresh" else seeds * 4,
            )
            factor = 2048 if policy == "limited" else 1
            self.assertEqual(
                [c.kwargs["den"] for c in paired.call_args_list],
                [160] + [160 * factor] * 3,
            )
            self.assertLess(history[0].audit.calls, 512)
            self.assertEqual([o.next_incumbent for o in history], list("aadd"))
            cached = set()
            for o, batch in zip(history, requests, strict=True):
                asked = {i for name, i in batch if name == o.challenger}
                missed = {i for name, i in batch if name == o.incumbent}
                self.assertEqual(missed, asked - cached)
                self.assertEqual(o.reference_misses, len(missed))
                self.assertEqual(o.reused, len(asked & cached))
                self.assertEqual(o.paid, len(batch))
                cached = asked if o.audit.outcome == "ship" else cached | missed
            if policy == "fresh":
                self.assertGreater(history[1].reference_misses, 0)
                self.assertGreater(history[1].reused, 0)
            else:
                self.assertEqual(history[1].reference_misses, 0)

    def test_every_two_task_two_offer_census_with_adaptive_second_offer(self):
        # Two one-question tasks. A single lost answer blocks even when the
        # other task improves. Derive the entire path without the pair auditor.
        for bits in product((False, True), repeat=8):
            answers = dict(zip("abcd", np.array(bits).reshape(4, 2), strict=True))

            def choose(incumbent, prior):
                return "b" if not prior else ("c" if prior[0] == "ship" else "d")

            history = audit_offers(
                [1, 1],
                "a",
                2,
                choose,
                lambda m, ids: answers[m][ids],
                policy="shared",
                seeds=[3],
            )
            old = "a"
            for i, o in enumerate(history):
                new = "b" if i == 0 else ("c" if old == "b" else "d")
                lost = [j for j in (0, 1) if answers[old][j] and not answers[new][j]]
                self.assertEqual((o.incumbent, o.challenger), (old, new))
                self.assertEqual(o.audit.outcome, "block" if lost else "ship")
                self.assertEqual(o.audit.group, lost[0] if lost else -1)
                old = old if lost else new
                self.assertEqual(o.next_incumbent, old)

    def test_hidden_seed_count_and_unavailable_callbacks(self):
        def choose(name, history):
            self.assertIsInstance(history, tuple)
            return "bc"[len(history)]

        def score(name, ids):
            return np.ones(len(ids), dtype=bool)

        for policy, draws in (("fresh", 2), ("shared", 1), ("limited", 1)):
            with patch("src.difference.randbelow", return_value=0) as random:
                audit_offers([2], "a", 2, choose, score, policy=policy)
            self.assertEqual([c.args for c in random.call_args_list], [(2,)] * draws)
        for controller, scorer in ((None, score), (choose, None)):
            with self.assertRaisesRegex(ValueError, "callback"):
                audit_offers([1], "a", 1, controller, scorer)

    def test_malformed_answers_abort_even_after_a_valid_reference(self):
        for bad in (
            None,
            [True],
            np.array([1]),
            np.array([[True]]),
            np.array([], dtype=bool),
            np.ma.array([True], mask=[True]),
        ):
            seen = []

            def score(name, ids):
                seen.append(name)
                return np.array([True]) if name == "a" else bad

            with self.assertRaisesRegex(ValueError, "Boolean"):
                audit_offers([1], "a", 2, lambda *_: "b", score, seeds=[5, 6])
            self.assertEqual(seen, ["a", "b"])

    def test_reused_names_bad_seeds_and_callback_errors(self):
        def score(name, ids):
            return np.ones(len(ids), dtype=bool)

        for bad in (None, 3, " ", "a", "b"):
            with self.assertRaisesRegex(ValueError, "identity"):
                audit_offers([1], "a", 2, lambda _, p: bad if p else "b", score, seeds=[5, 6])
        for policy, seeds in (
            ("fresh", [1, 1]),
            ("fresh", [1]),
            ("limited", [1, 2]),
            ("shared", []),
            ("unknown", [1]),
        ):
            with self.assertRaises(ValueError):
                audit_offers([1], "a", 2, lambda *_: "b", score, policy=policy, seeds=seeds)

        def fail(*args):
            raise RuntimeError("unavailable")

        for choose, scorer in ((fail, score), (lambda *_: "b", fail)):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                audit_offers([1], "a", 1, choose, scorer, seeds=[1])


if __name__ == "__main__":
    unittest.main()
