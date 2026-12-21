"""Exhaustive small permutations and direct purchases for planned label disclosures."""

from collections import Counter, defaultdict, deque
from itertools import permutations, product
import unittest
from unittest.mock import patch

import numpy as np

from src.coverage import audit_coverage
from src.difference import _paired
from src.incumbent import audit_offers


def choose(incumbent, verdicts):
    return "bcde"[len(verdicts)]


def correct(model, ids):
    return np.full(len(ids), model in ("a", "d"), dtype=bool)


def reference(groups, shared, fresh):
    """A separate queue per label, filled and popped without sorting."""
    orders, words = [], []
    offset = 0
    for g, labels in enumerate(groups):
        buckets = defaultdict(deque)
        for i in np.random.default_rng([shared, g]).permutation(len(labels)):
            buckets[labels[i]].append(offset + int(i))
        draw = np.random.default_rng([fresh, g]).permutation(len(labels))
        word = tuple(labels[i] for i in draw)
        words.append(word)
        orders.append(tuple(buckets[label].popleft() for label in word))
        offset += len(labels)
    return orders, tuple(words)


class Coverage(unittest.TestCase):
    def test_uniform_second_order_given_each_disclosed_first_word(self):
        # Enumerate all 6^3 equiprobable hidden, first and second permutations.
        # The chooser actually branches on the first word. With a two-item
        # label, both audits must still preserve its same hidden ordering.
        permutations3 = list(permutations(range(3)))
        counts = defaultdict(Counter)
        labels = (7, 5, 7)
        for shared, first, second in product(permutations3, repeat=3):
            seen, reports = {}, []

            def adapt(old, prior):
                self.assertEqual(len(reports), len(prior))
                if not prior:
                    return "b"
                return "c" if reports[0][0][0] == 5 else "d"

            def score(name, ids):
                seen[name] = tuple(ids.tolist())
                return np.ones(len(ids), bool)

            draws = [(np.array(p, dtype=np.int64),) for p in (shared, first, second)]
            with patch("src.coverage._private_orders", side_effect=draws):
                result = audit_coverage(
                    [3], "a", 2, adapt, score, groups=[labels], disclose=reports.append
                )
            self.assertEqual(reports, [(tuple(labels[j] for j in p),) for p in (first, second)])
            next_model = "c" if labels[first[0]] == 5 else "d"
            self.assertEqual(result[-1].challenger, next_model)
            hidden = tuple(j for j in shared if labels[j] == 7)
            for model in ("b", next_model):
                self.assertEqual(tuple(j for j in seen[model] if labels[j] == 7), hidden)
            counts[reports[0]][seen[next_model]] += 1
        self.assertEqual(len(counts), 3)
        for histogram in counts.values():
            self.assertEqual(histogram, Counter({p: 12 for p in permutations3}))

    def test_endpoints_match_every_request_and_bill(self):
        sizes = (512, 193)
        seeds = (2**110 + 11, 32, 47, 58, 90)
        for policy, groups, replay in (
            ("shared", [[8] * n for n in sizes], seeds[:1]),
            ("fresh", [range(n - 1, -1, -1) for n in sizes], seeds[1:]),
        ):
            requests = []

            def score(name, ids):
                requests.append((name, tuple(ids.tolist())))
                return correct(name, ids)

            expected = audit_offers(sizes, "a", 4, choose, score, policy=policy, seeds=replay)
            paid = requests.copy()
            requests.clear()
            actual = audit_coverage(sizes, "a", 4, choose, score, groups=groups, seeds=seeds)
            self.assertEqual(actual, expected)
            self.assertEqual(requests, paid)
            self.assertEqual([r.next_incumbent for r in actual], list("aadd"))
            self.assertLess(actual[0].audit.calls, sum(sizes))

    def test_disclose_the_plan_and_charge_only_real_misses(self):
        sizes = (513, 263)
        groups = [
            [2**86 + i % 3 for i in range(sizes[0])],
            [0 if i % 7 else 2**86 + 1 for i in range(sizes[1])],
        ]
        seeds = [11, 20, 21, 22, 23]
        schedule = [reference(groups, seeds[0], s) for s in seeds[1:]]
        requests, reports = [], []

        def select(name, prior):
            # A caller can mutate the source containers during selection.
            # Neither that nor the hidden draw can change the frozen partition.
            groups[0][:] = [17] * sizes[0]
            seeds[:] = [0] * len(seeds)
            self.assertEqual(len(prior), len(reports))
            requests.append([])
            return choose(name, prior)

        def score(name, ids):
            self.assertFalse(ids.flags.writeable)
            requests[-1].append((name, tuple(ids.tolist())))
            return correct(name, ids)

        def disclose(words):
            self.assertTrue(requests[-1])
            self.assertIs(type(words), tuple)
            self.assertEqual(tuple(map(len, words)), sizes)
            for word in words:
                self.assertIs(type(word), tuple)
                self.assertTrue(all(type(x) is int for x in word))
                with self.assertRaises(TypeError):
                    word[0] = 999
            reports.append(words)

        with patch("src.incumbent._paired", wraps=_paired) as auditor:
            records = audit_coverage(
                np.array(sizes, np.uint64),
                "a",
                4,
                select,
                score,
                groups=groups,
                disclose=disclose,
                seeds=seeds,
            )
        self.assertEqual([c.kwargs["den"] for c in auditor.call_args_list], [160] * 4)
        self.assertEqual(reports, [words for _, words in schedule])
        self.assertLess(records[0].audit.depths[0], len(reports[0][0]))
        purchases = set()
        for row, (orders, _), actual in zip(records, schedule, requests, strict=True):
            expected = []
            for start in range(0, max(row.audit.depths), 64):
                ids = tuple(
                    q
                    for order, d in zip(orders, row.audit.depths, strict=True)
                    for q in order[start : min(d, start + 64)]
                )
                for model in (row.incumbent, row.challenger):
                    missing = tuple(q for q in ids if (model, q) not in purchases)
                    if missing:
                        expected.append((model, missing))
                        purchases.update((model, q) for q in missing)
            self.assertEqual(actual, expected)
            self.assertEqual(row.paid, sum(len(ids) for _, ids in expected))
        self.assertEqual(sum(r.paid for r in records), len(purchases))

    def test_private_draws_after_choice_and_disclosure_only_after_vote(self):
        log = []
        stream = iter([0, 0, 1, 2, 1, 1, 0, 1, 0])

        def bounded(n):
            log.append(("draw", n))
            return next(stream)

        def select(old, prior):
            log.append(("choose", prior))
            return choose(old, prior)

        def score(name, ids):
            log.append((name, ids.tolist()))
            return correct(name, ids)

        with patch("src.difference.randbelow", side_effect=bounded):
            audit_coverage(
                [3, 2],
                "a",
                2,
                select,
                score,
                groups=((10, 10, 11), (5, 6)),
                disclose=lambda words: log.append(("words", words)),
            )
        draws = [("draw", 3), ("draw", 2), ("draw", 2)]
        self.assertEqual(
            log,
            [
                ("choose", ()),
                *draws,
                *draws,
                ("a", [1, 0, 2, 3, 4]),
                ("b", [1, 0, 2, 3, 4]),
                ("words", ((10, 10, 11), (5, 6))),
                ("choose", ("block",)),
                *draws,
                ("c", [2, 1, 0, 4, 3]),
                ("words", ((11, 10, 10), (6, 5))),
            ],
        )

    def test_malformed_partition_or_replay_fails_before_choice(self):
        bad_groups = (
            None,
            [],
            [0, 1],
            [(0,)],
            [(0, 1, 2)],
            [(0, 1), (1,)],
            [(-1, 0)],
            [(0.0, 1)],
            [(True, 1)],
            [(0, np.bool_(True))],
            [{0, 1}],
            [{0: 1, 1: 2}],
            [np.ma.array([0, 1], mask=[0, 1])],
        )
        for groups in bad_groups:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                audit_coverage([2], "a", 2, self.fail, self.fail, groups=groups)
        for seeds in (0, [0, 1], [2, 1, 2], [1, 2, -1], [True, 1, 2], [1, 2, 3, 4]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                audit_coverage([2], "a", 2, self.fail, self.fail, groups=[[0, 1]], seeds=seeds)
        with self.assertRaises(ValueError):
            audit_coverage([1], "a", 1, self.fail, self.fail, groups=[[0]], disclose=0)

    def test_failures_abort_without_extra_queries_or_disclosures(self):
        reports = []
        with self.assertRaisesRegex(ValueError, "Boolean"):
            audit_coverage(
                [1],
                "a",
                2,
                choose,
                lambda key, ids: [True],
                groups=[[1]],
                disclose=reports.append,
            )
        self.assertEqual(reports, [])

        def fail(words):
            reports.append(words)
            raise RuntimeError("unavailable")

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            audit_coverage([1], "a", 2, choose, correct, groups=[[1]], disclose=fail)
        self.assertEqual(reports, [((1,),)])


if __name__ == "__main__":
    unittest.main()
