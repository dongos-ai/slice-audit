"""Check the live incumbent plan, public marks and private purchases."""

from collections import Counter, defaultdict
from itertools import permutations, product
import unittest
from unittest.mock import patch

import numpy as np

from scripts import anchor_study, least_study
from src.difference import _paired
from src.least import audit_least


def choose(incumbent, prior):
    return "bcdefg"[len(prior)]


class Anchor(unittest.TestCase):
    def test_promote_the_completed_plan_and_keep_it_across_rejections(self):
        # Three equal groups and one residual. The first three positions tie.
        first = (0, 1, 2, 3, 4, 5, 6)
        second = (1, 0, 2, 4, 3, 5, 6)
        third = (2, 0, 1, 5, 3, 4, 6)
        marks = (0, 1, 2, 0, 2, 1)
        reports, bought = [], {}

        def score(model, ids):
            self.assertNotIn(model, bought)
            self.assertFalse(ids.flags.writeable)
            bought[model] = tuple(ids.tolist())
            return np.full(len(ids), model in ("a", "c", "f"), dtype=bool)

        with (
            patch("src.least._draw", return_value=(np.array(first, dtype=np.int64),)),
            patch("src.least.randbelow", side_effect=marks),
            patch("src.incumbent._paired", wraps=_paired) as paired,
        ):
            rows = audit_least(
                [7],
                "a",
                6,
                choose,
                score,
                groups=[[0, 1, 2, 0, 1, 2, 3]],
                count=3,
                depth=3,
                anchor=True,
                disclose=reports.append,
            )
        self.assertEqual(reports, [(j,) for j in marks])
        self.assertEqual([r.next_incumbent for r in rows], list("acccff"))
        self.assertEqual([r.reference_misses for r in rows], [7, 0, 0, 0, 0, 0])
        expected = [first, second, third, first, third, second]
        self.assertEqual([bought[m] for m in "bcdefg"], expected)
        for call, plan in zip(paired.call_args_list, expected, strict=True):
            self.assertEqual(call.kwargs["den"], 240)
            (order,) = call.args[3]
            self.assertFalse(order.flags.writeable)
            self.assertEqual(tuple(order.tolist()), plan)

    def test_repeated_rejections_keep_the_whole_reference_union(self):
        # The three counts in the first two batches start at (0, 32, 96).
        # Returning to the same mark must return to exactly the same plan.
        initial = [
            *range(128, 160),
            *range(256, 352),
            *range(128),
            *range(160, 256),
            *range(352, 384),
        ]

        def run(anchor):
            seen, reports = set(), []

            def score(model, ids):
                for q in ids.tolist():
                    self.assertNotIn((model, q), seen)
                    seen.add((model, q))
                return np.full(len(ids), model == "a", dtype=bool)

            with (
                patch("src.least._draw", return_value=(np.array(initial, dtype=np.int64),)),
                patch("src.least.randbelow", side_effect=(0, 1, 2, 0, 1)),
            ):
                rows = audit_least(
                    [384],
                    "a",
                    5,
                    choose,
                    score,
                    groups=[np.arange(384) // 128],
                    count=3,
                    depth=128,
                    anchor=anchor,
                    disclose=reports.append,
                )
            self.assertTrue(all(r.audit.depths == (128,) and r.next_incumbent == "a" for r in rows))
            self.assertEqual(sum(r.paid for r in rows), len(seen))
            self.assertEqual(reports, [(0,), (1,), (2,), (0,), (1,)])
            return [r.reference_misses for r in rows]

        self.assertEqual(run(True), [128, 32, 64, 0, 0])
        self.assertEqual(run(False), [128, 32, 64, 0, 64])

    def test_uniform_third_order_given_prior_marks_with_adaptive_promotion(self):
        # Two prefix positions, three singleton labels, one residual. There
        # are one or two minimizers. Ignore the tie coin for a unique minimum.
        orders = list(permutations(range(4)))
        histograms = defaultdict(Counter)
        for order, coin, second, third in product(orders, range(2), range(3), range(3)):
            marks, submitted = [], {}
            draws = iter((coin, second, third))

            def select(old, history):
                self.assertEqual(len(marks), len(history))
                if len(history) == 1:
                    return "good" if marks[0] == (0,) else "bad"
                return f"test-{len(history)}"

            def score(key, ids):
                submitted[key] = tuple(ids.tolist())
                return np.full(len(ids), key in ("a", "good"), dtype=bool)

            with (
                patch("src.least._draw", lambda *args: (np.array(order, dtype=np.int64),)),
                patch("src.least.randbelow", lambda limit: next(draws) % limit),
            ):
                rows = audit_least(
                    [4],
                    "a",
                    3,
                    select,
                    score,
                    groups=[[0, 1, 2, 3]],
                    count=3,
                    depth=2,
                    anchor=True,
                    disclose=marks.append,
                )
            self.assertEqual(rows[2].incumbent, "good" if marks[0] == (0,) else "a")
            self.assertEqual(marks[1:], [(second,), (third,)])
            self.assertNotIn(third, submitted["test-2"][:2])
            histograms[tuple(marks[:2])][submitted["test-2"]] += 1
        self.assertEqual(len(histograms), 9)
        for counts in histograms.values():
            self.assertEqual(counts, Counter({order: 2 for order in orders}))

    def test_planned_minimum_can_differ_from_the_observed_minimum(self):
        # At depth 256 the counts are (64, 96, 96). The challenger is
        # rejected after only 128 scores, where the counts are (64, 0, 64).
        labels = [0] * 64 + [2] * 64 + [1] * 96 + [2] * 32 + [0] * 32
        reports = []
        with patch("src.least._draw", return_value=(np.arange(288, dtype=np.int64),)):
            (row,) = audit_least(
                [288],
                "a",
                1,
                choose,
                lambda key, ids: np.full(len(ids), key == "a"),
                groups=[labels],
                count=3,
                depth=256,
                anchor=True,
                disclose=reports.append,
            )
        self.assertEqual(row.audit.depths, (128,))
        self.assertEqual(reports, [(0,)])
        self.assertNotIn(1, labels[:128])

    def test_same_seeds_and_all_promotions_match_control_purchases(self):
        sizes = (321, 353)
        seeds = (2**75 + 3, 41, 42, 43, 44)
        args = sizes, "a", 4, choose
        groups = least_study.partition(sizes)

        def replay(promote_all=True, **options):
            reports, requests = [], []

            def score(name, ids):
                requests.append((name, tuple(ids.tolist())))
                return np.full(len(ids), promote_all or name in ("a", "d"), dtype=bool)

            rows = audit_least(
                *args,
                score,
                groups=groups,
                count=32,
                depth=256,
                seeds=seeds,
                disclose=reports.append,
                **options,
            )
            self.assertEqual(
                [r.next_incumbent for r in rows], list("bcde" if promote_all else "aadd")
            )
            return rows, reports, requests

        expected = replay()
        self.assertEqual(replay(anchor=False), expected)
        self.assertEqual(replay(anchor=True), expected)
        # Rejections can change the requests. The same seeds must still
        # give the same public marks as successive exchange.
        rejected = replay(False, anchor=True)
        self.assertEqual(rejected, replay(False, anchor=True))
        self.assertEqual(rejected[1], replay(False)[1])
        methods = anchor_study.schedules(sizes)
        self.assertEqual(tuple(methods), ("fresh", "least", "anchor", "shared"))
        self.assertEqual(anchor_study.CONTROLS, ("fresh", "least", "shared"))
        for method in ("least", "anchor"):
            rows = methods[method](*args, lambda name, ids: np.ones(len(ids), bool), seeds=seeds)
            self.assertEqual(rows, expected[0])
            rows = methods[method](
                *args, lambda name, ids: np.full(len(ids), name in ("a", "d")), seeds=seeds
            )
            self.assertEqual(rows, rejected[0] if method == "anchor" else replay(False)[0])

    def test_only_true_booleans_and_callable_choices(self):
        options = dict(groups=[[0, 1]], count=2, depth=1)
        for value in (0, 1, None, "false", np.bool_(True)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "anchor"):
                audit_least([2], "a", 1, self.fail, self.fail, anchor=value, **options)
        with self.assertRaises(ValueError):
            audit_least([2], "a", 1, None, self.fail, anchor=True, **options)


if __name__ == "__main__":
    unittest.main()
