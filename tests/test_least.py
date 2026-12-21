"""Finite checks for marked minima, transported ties and retained answer caches."""

from collections import Counter, defaultdict
from itertools import pairwise, permutations, product
import unittest
from unittest.mock import patch

import numpy as np

from src.difference import _paired
from src.incumbent import audit_offers
from src.least import audit_least


def choose(old, verdicts):
    return "bcde"[len(verdicts)]


def score(name, ids):
    return np.full(len(ids), name in ("a", "d"), dtype=bool)


def plans(groups, count, depth, seeds):
    """Independent replay by word substitution and one iterator per label."""
    result = [[] for _ in seeds[1:]]
    offset = 0
    for g, labels in enumerate(groups):
        draw = np.random.default_rng([seeds[0], g]).permutation(len(labels)).tolist()
        word = [labels[j] for j in draw]
        ranks = defaultdict(list)
        for j in draw:
            ranks[labels[j]].append(offset + j)
        for i, seed in enumerate(seeds[1:]):
            rng = np.random.default_rng([seed, g])
            if i == 0:
                counts = [word[:depth].count(k) for k in range(count)]
                ties = [k for k, n in enumerate(counts) if n == min(counts)]
                marker = ties[int(rng.integers(len(ties)))]
            else:
                new = int(rng.integers(count))
                swap = {marker: new, new: marker}
                word = [swap.get(x, x) for x in word]
                marker = new
            queues = {k: iter(ids) for k, ids in ranks.items()}
            result[i].append((marker, tuple(next(queues[x]) for x in word)))
        offset += len(labels)
    return result


class Least(unittest.TestCase):
    def test_order_uniform_given_every_pair_of_prior_reports(self):
        # 24 orders, two equally weighted tie coins and two further binary
        # markers. A unique first minimum ignores the redundant tie coin.
        orders = list(permutations(range(4)))
        labels = (0, 1, 0, 1)
        histograms = defaultdict(Counter)
        for first, coin, second, third in product(orders, range(2), range(2), range(2)):
            reports, requests, limits = [], [], []
            choices = iter((coin, second, third))

            def bounded(limit):
                limits.append(limit)
                return next(choices) % limit

            def adapt(old, verdicts):
                self.assertEqual(len(reports), len(verdicts))
                self.assertEqual(len(limits), len(verdicts))
                return f"model-{len(verdicts)}-{reports[-1] if reports else 'initial'}"

            def perfect(name, ids):
                if name != "a":
                    requests.append(tuple(ids.tolist()))
                return np.ones(len(ids), dtype=bool)

            def report(markers):
                self.assertEqual(len(requests), len(reports) + 1)
                self.assertIs(type(markers), tuple)
                self.assertEqual(len(markers), 1)
                self.assertIs(type(markers[0]), int)
                reports.append(markers[0])

            with (
                patch("src.least._draw", return_value=(np.array(first, dtype=np.int64),)) as draw,
                patch("src.least.randbelow", side_effect=bounded),
            ):
                audit_least(
                    [4], "a", 3, adapt, perfect, groups=[labels], count=2, depth=2, disclose=report
                )
            draw.assert_called_once_with((4,), None, 0)
            prefix = [labels[j] for j in first[:2]]
            ties = [0, 1] if len(set(prefix)) == 2 else [1 - prefix[0]]
            self.assertEqual(limits, [len(ties), 2, 2])
            self.assertEqual(reports, [ties[coin % len(ties)], second, third])
            self.assertEqual(requests[0], first)
            for order, marker in zip(requests, reports, strict=True):
                word = [labels[j] for j in order[:2]]
                self.assertLessEqual(word.count(marker), word.count(1 - marker))
                for k in range(2):
                    self.assertEqual(
                        [j for j in order if labels[j] == k], [j for j in first if labels[j] == k]
                    )
            for (a, b), old in zip(pairwise(requests), reports[:-1], strict=True):
                # With only the first prefix cached, every new purchase is
                # forced by the increased demand for the old minimum.
                delta = sum(labels[j] == old for j in b[:2]) - sum(labels[j] == old for j in a[:2])
                self.assertEqual(len(set(b[:2]) - set(a[:2])), delta)
            histograms[tuple(reports[:2])][requests[-1]] += 1
        self.assertEqual(len(histograms), 4)
        for counts in histograms.values():
            self.assertEqual(counts, Counter({order: 2 for order in orders}))

    def test_seeded_multitask_plans_and_paid_ids(self):
        sizes = (513, 257)
        groups = [
            [(2 * j + 1) % 3 for j in range(510)] + [3] * 3,
            [j % 3 for j in range(252)] + [3] * 5,
        ]
        seeds = [2**106 + 57, 21, 22, 23, 24]
        expected = plans(groups, 3, 271, seeds)
        reports, submissions = [], []

        def select(old, prior):
            # The input partition and replay schedule were committed before selection.
            groups[0][:] = [0] * sizes[0]
            seeds[:] = [1] * len(seeds)
            submissions.append([])
            return choose(old, prior)

        def answer(name, ids):
            self.assertFalse(ids.flags.writeable)
            submissions[-1].append((name, tuple(ids.tolist())))
            return score(name, ids)

        with patch("src.incumbent._paired", wraps=_paired) as paired:
            records = audit_least(
                np.array(sizes, dtype=np.uint64), "a", 4, select, answer,
                groups=groups, count=np.int64(3), depth=271, disclose=reports.append, seeds=seeds,
            )
        self.assertEqual([c.kwargs["den"] for c in paired.call_args_list], [160] * 4)
        self.assertEqual([r.next_incumbent for r in records], list("aadd"))
        self.assertLess(records[0].audit.depths[0], 271)
        self.assertEqual(reports, [tuple(m for m, order in run) for run in expected])
        purchased = set()
        for r, plan, actual in zip(records, expected, submissions, strict=True):
            batches = []
            for start in range(0, max(r.audit.depths), 64):
                ids = tuple(
                    item
                    for (_, order), d in zip(plan, r.audit.depths, strict=True)
                    for item in order[start : min(d, start + 64)]
                )
                for model in (r.incumbent, r.challenger):
                    missing = tuple(q for q in ids if (model, q) not in purchased)
                    if missing:
                        batches.append((model, missing))
                        purchased.update((model, q) for q in missing)
            self.assertEqual(actual, batches)
            self.assertEqual(r.paid, sum(len(ids) for _, ids in batches))
        self.assertEqual(sum(r.paid for r in records), len(purchased))

    def test_residual_never_wins_or_moves_and_equal_markers_do_nothing(self):
        # Label two is absent from the prefix and would be strictly least.
        labels = [0, 1, 0, 1, 2, 2, 2, 2, 2]
        orders, reports = [], []

        def answer(name, ids):
            if name != "a":
                orders.append(ids.tolist())
            return np.ones(len(ids), dtype=bool)

        with (
            patch("src.least._draw", return_value=(np.arange(9, dtype=np.int64),)),
            patch("src.least.randbelow", side_effect=[1, 1, 0]),
        ):
            audit_least(
                [9], "a", 3, choose, answer,
                groups=[labels], count=2, depth=2, disclose=reports.append,
            )
        self.assertEqual(reports, [(1,), (1,), (0,)])
        self.assertEqual(orders, [list(range(9)), list(range(9)), [1, 0, 3, 2, 4, 5, 6, 7, 8]])

    def test_one_group_is_shared_even_at_extreme_depths(self):
        expected = audit_offers([257], "a", 4, choose, score, policy="shared", seeds=[41])
        for depth in (0, 1000):
            reports = []
            records = audit_least(
                [257], "a", 4, choose, score, groups=[[0] * 257], count=1,
                depth=depth, disclose=reports.append, seeds=[41, 42, 43, 44, 45],
            )
            self.assertEqual(records, expected)
            self.assertEqual(reports, [(0,)] * 4)

    def test_reject_malformed_partitions_and_seed_lists_before_choice(self):
        valid = dict(groups=[[0, 0, 1, 1]], count=2, depth=2)
        for change in (
            dict(groups=[]), dict(groups=[[0, 1]]), dict(groups=[[0, 1, 2, 3]]),
            dict(groups=[[0, 0, 0, 1]]), dict(groups=[[2, 2, 2, 2]]),
            dict(groups=[[0, 1, 1, -1]]), dict(groups=[[False, 0, 1, 1]]),
            dict(groups=[[0, 0, 1, 2**90]]), dict(groups=[[0, 0, 1.0, 1]]),
            dict(count=0), dict(count=5), dict(count=True), dict(depth=-1), dict(depth=1.5),
            dict(depth=np.bool_(True)), dict(seeds=[1, 2]), dict(seeds=[1, 1, 2]),
            dict(seeds=[1, 2, 2]), dict(seeds=[1, 2, 3, 4]), dict(seeds=[1, 2, -1]),
            dict(seeds=[1, False, 2]), dict(disclose=3),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_least([4], "a", 2, self.fail, self.fail, **(valid | change))

    def test_callback_errors_abort_without_releasing_a_failed_vote(self):
        reports = []
        options = dict(groups=[[0, 1]], count=2, depth=1, seeds=(11, 12, 13))
        with self.assertRaisesRegex(ValueError, "Boolean"):
            audit_least(
                [2], "a", 2, choose, lambda key, ids: [True, True],
                disclose=reports.append, **options,
            )
        self.assertEqual(reports, [])

        def fail(markers):
            reports.append(markers)
            raise RuntimeError("disclosure failed")

        with self.assertRaisesRegex(RuntimeError, "disclosure failed"):
            audit_least([2], "a", 2, choose, score, disclose=fail, **options)
        self.assertEqual(len(reports), 1)


if __name__ == "__main__":
    unittest.main()
