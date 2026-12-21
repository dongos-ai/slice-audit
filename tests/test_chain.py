"""Cold-chain regression tests using an independent set of purchased model/item pairs."""

from hashlib import sha256
from itertools import permutations, product
import unittest

import numpy as np

from scripts.chain_stats import cache_charges, prefix_floor
from src.chain import audit_chain, replay_seed


def minimum_with_fixed_marginals(depths):
    """Exhaust the matchings between repetitions, separately for each task."""
    cost = 0
    for task in range(len(depths[0][0])):
        edges = [[rep[i][task] for rep in depths] for i in range(len(depths[0]))]
        cost += sum(edges[0]) + sum(edges[-1])
        for left, right in zip(edges, edges[1:]):
            cost += min(sum(map(max, left, perm)) for perm in permutations(right))
    return cost


class ColdChain(unittest.TestCase):
    def test_real_purchases_and_resident_model(self):
        sizes = [1, 7, 19, 274, 66]
        keys = ("a", "b", "c", "d", "e")
        rng = np.random.default_rng(192056)
        hits = {
            k: rng.random(sum(sizes)) < p
            for k, p in zip(keys, (0.35, 0.95, 0.1, 0.5, 0.99), strict=True)
        }
        for shared, batch in product((False, True), (1, 13, 64, 500)):
            paths, total = [], 0
            for rep in range(3):
                with self.subTest(shared=shared, batch=batch, rep=rep):
                    markers = [None] if shared else list(range(len(keys) - 1))
                    seeds = [replay_seed("tiny", rep, i) for i in markers]
                    for marker, seed in zip(markers, seeds, strict=True):
                        tag = "all" if marker is None else str(marker)
                        digest = sha256(f"chain-1/tiny/{rep}/{tag}".encode()).digest()
                        self.assertEqual(seed, int.from_bytes(digest[:16], "big"))
                    submitted = []
                    billed = set()

                    def score(model, ids):
                        self.assertFalse(ids.flags.writeable)
                        self.assertEqual(ids.dtype, np.int64)
                        self.assertGreater(len(ids), 0)
                        for item in ids.tolist():
                            self.assertNotIn((model, item), billed)
                            billed.add((model, item))
                        submitted.append((model, ids.tolist()))
                        return hits[model][ids]

                    records = audit_chain(
                        sizes, keys, score, shared=shared, seeds=seeds, batch=batch
                    )
                    self.assertEqual(len(records), len(keys) - 1)
                    self.assertTrue(any(r.audit.outcome == "block" for r in records[:-1]))
                    self.assertEqual(sum(r.paid for r in records), len(billed))
                    self.assertLessEqual(len(billed), len(keys) * sum(sizes))
                    self.check_rounds(records, submitted, sizes, keys, batch, seeds, shared)
                    paths.append([r.audit.depths for r in records])
                    if shared:
                        self.assertEqual(prefix_floor(paths[-1:]), len(billed))
                    total += len(billed)
            self.assertLessEqual(prefix_floor(paths), total)
            self.assertEqual(prefix_floor(paths), minimum_with_fixed_marginals(paths))

    def check_rounds(self, records, submitted, sizes, keys, batch, seeds, shared):
        """Count model switches and check every submitted request against a set-based cache."""
        previously_paid = set()
        expected = []
        previous_masks = None
        resident = None
        for edge, row in enumerate(records):
            ref, candidate = keys[edge : edge + 2]
            seed = seeds[0 if shared else edge]
            self.assertEqual((row.previous, row.candidate, row.seed), (ref, candidate, seed))
            orders = [np.random.default_rng([seed, g]).permutation(n) for g, n in enumerate(sizes)]
            depths = row.audit.depths
            self.assertEqual(row.audit.calls, sum(depths))
            self.assertEqual(row.audit.rounds, (max(depths) + batch - 1) // batch)
            previous_masks, missing, submits, loads = cache_charges(
                orders, depths, previous_masks, batch
            )
            self.assertEqual(
                (row.reference_misses, row.submissions, row.model_loads), (missing, submits, loads)
            )
            actual = []
            for start in range(0, max(depths), batch):
                ids = []
                offset = 0
                for n, order, depth in zip(sizes, orders, depths, strict=True):
                    ids.extend((offset + order[start : min(start + batch, depth)]).tolist())
                    offset += n
                for key in (ref, candidate):
                    needed = [q for q in ids if (key, q) not in previously_paid]
                    if needed:
                        actual.append((key, needed))
                        previously_paid.update((key, q) for q in needed)
            purchased = sum(len(ids) for key, ids in actual if key == ref)
            self.assertEqual(row.reference_misses, purchased)
            self.assertEqual(row.reused, row.audit.calls - purchased)
            self.assertEqual(row.paid, sum(len(ids) for _, ids in actual))
            self.assertEqual(row.submissions, len(actual))
            switches = 0
            for key, _ in actual:
                switches += key != resident
                resident = key
            self.assertEqual(row.model_loads, switches)
            expected.extend(actual)
        self.assertEqual(submitted, expected)

    def test_round_zero_and_late_misses_charge_different_loads(self):
        order = [np.arange(4)]
        # The previous candidate starts resident. A late miss requires two
        # additional loads even though each case buys the same five responses.
        for previous, loads in [([False, True, True, True], 1), ([True, True, True, False], 3)]:
            _, misses, callbacks, recorded = cache_charges(
                order, (4,), [np.array(previous)], batch=2
            )
            self.assertEqual((misses, callbacks, recorded), (1, 3, loads))
        self.assertEqual(cache_charges(order, (4,), None, batch=2)[1:], (4, 4, 4))
        self.assertEqual(cache_charges(order, (4,), [np.ones(4, bool)], batch=2)[1:], (0, 2, 1))

    def test_shared_orders_reuse_a_prefix_after_a_block(self):
        def score(key, ids):
            return np.full(len(ids), key == "a", dtype=bool)

        first, second = audit_chain([8], ["a", "b", "c"], score, shared=True, seeds=[123], batch=2)
        self.assertEqual((first.audit.outcome, first.audit.calls, first.paid), ("block", 6, 12))
        self.assertEqual((second.audit.outcome, second.audit.calls), ("ship", 8))
        self.assertEqual((second.reused, second.reference_misses, second.paid), (6, 2, 10))
        self.assertEqual((second.submissions, second.model_loads), (5, 3))

    def test_malformed_scores_and_timeouts_abort_without_retry(self):
        cases = [
            np.ones(3, dtype=int),
            np.ones(2, bool),
            np.zeros((1, 3), bool),
            np.ma.masked_all(3, dtype=bool),
            [True] * 3,
            TimeoutError(),
        ]
        for bad in cases:
            calls = []

            def score(key, ids):
                calls.append(key)
                if key == "a":
                    return np.zeros(len(ids), bool)
                if isinstance(bad, Exception):
                    raise bad
                return bad

            expected = TimeoutError if isinstance(bad, Exception) else ValueError
            with self.subTest(reply=type(bad).__name__), self.assertRaises(expected):
                audit_chain([6], ["a", "b", "c"], score, seeds=[42, 43], batch=3)
            self.assertEqual(calls, ["a", "b"])

    def test_invalid_declarations_make_no_requests(self):
        default = dict(sizes=[8], checkpoints=["a", "b", "c"], score=self.fail, seeds=[11, 12])
        for change in (
            dict(sizes=[]),
            dict(sizes=[0]),
            dict(checkpoints=["a", "a", "c"]),
            dict(checkpoints=["a", " ", "b"]),
            dict(shared=True),
            dict(seeds=[11]),
            dict(seeds=[11, 11]),
            dict(seeds=[-1, 12]),
            dict(seeds=[True, 12]),
            dict(shared=1),
            dict(batch=0),
            dict(pct=100),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_chain(**(default | change))

    def test_empirical_floor_allows_better_matching_than_observed(self):
        # Interior depths (1,9) paired with (9,1) give a realized cost of 38.
        # Matching the two small and the two large depths gives 30.
        paths = [[[1], [9]], [[9], [1]]]
        self.assertEqual(prefix_floor(paths), 30)
        self.assertEqual(sum(prefix_floor([path]) for path in paths), 38)
        self.assertEqual(prefix_floor([[[7, 2]]]), 18)
        for invalid in ([], [[1, 2]], [[[-1]]], [[[1.5]]]):
            with self.assertRaises(ValueError):
                prefix_floor(invalid)
