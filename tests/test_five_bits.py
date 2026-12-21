"""Small independent counts and the actual 64-question paired auditor."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import comb
import unittest

import numpy as np

from scripts import five_bits as f
from src.difference import audit_pair


class StratumTests(unittest.TestCase):
    def test_minimum_tail_on_every_small_subset(self):
        for groups, width in ((2, 5), (3, 4), (4, 3)):
            n = groups * width
            for size in range(n + 1):
                counts = Counter()
                for sample in combinations(range(n), size):
                    bucket = Counter(i // width for i in sample)
                    minimum = min(bucket[g] for g in range(groups))
                    counts[minimum] += 1
                    first = next(g for g in range(groups) if bucket[g] == minimum)
                    self.assertEqual(f.least_sampled(sample, groups, width), first)
                for m in range(width + 2):
                    count = sum(v for j, v in counts.items() if j >= m)
                    self.assertEqual(
                        f.minimum_tail(groups, width, size, m), Fraction(count, comb(n, size))
                    )

    def test_tie_breaking_keeps_within_stratum_items_and_positions_uniform(self):
        # Three groups of three. First two items in each group are errors.
        # Only samples containing every group can have one selected loss.
        counts, positions = Counter(), Counter()
        for sample in permutations(range(9), 4):
            chosen = f.least_sampled(sample, 3, 3)
            here = [i for i, x in enumerate(sample) if x // 3 == chosen]
            if len(here) == 1:
                pos = here[0]
                counts[chosen] += 1
                positions[chosen, sample[pos] % 3, pos] += 1
        self.assertGreater(counts[0], counts[1])  # Ties favor the smaller index.
        for g, n in counts.items():
            for offset in range(3):
                for pos in range(4):
                    self.assertEqual(12 * positions[g, offset, pos], n)

    def test_all_singleton_positions_against_audit_pair(self):
        # Complete each path with 61 further errors past all paid draws.
        order = np.random.default_rng([41, 0]).permutation(2048)
        for i in range(1, 257):
            answers = np.ones((2, 2048), dtype=bool)
            answers[1, order[320:381]] = False
            answers[1, order[i - 1]] = False
            audit = audit_pair([2048], lambda ids: answers[:, ids], 41, den=80)
            depth = 256 if i <= 64 else 320
            self.assertEqual((audit.outcome, audit.reason, audit.calls), ("ship", "wealth", depth))
            trace = f.trace(i)
            self.assertEqual(trace[-1][0], depth)
            self.assertLess(max(w for _, _, w in trace[:-1]), 80 * 2**40)
            self.assertGreaterEqual(trace[-1][2], 80 * 2**40)

    def test_natural_message_replay_can_extend_past_the_first_audit(self):
        for seed, group, question, draw, second_depth in (
            (327, 3, 202, 34, 256),
            (101, 15, 986, 124, 320),
        ):
            seen = []

            def first(ids):
                seen.extend(map(int, ids))
                return np.ones((2, len(ids)), dtype=bool)

            initial = audit_pair([2048], first, seed, den=80)
            self.assertEqual((initial.outcome, initial.calls), ("ship", 256))
            message = f.least_sampled(reversed(seen))
            self.assertEqual(message, group)
            errors = f.error_ids(message)
            self.assertEqual(errors, set(range(64 * group, 64 * group + 62)))
            self.assertEqual(errors.intersection(seen), {question})
            self.assertEqual(seen[draw - 1], question)
            answers = np.ones((2, 2048), dtype=bool)
            answers[1, list(errors)] = False
            answers.flags.writeable = False
            second = audit_pair([2048], lambda ids: answers[:, ids], seed, den=80)
            self.assertEqual((second.outcome, second.calls), ("ship", second_depth))

    def test_singleton_paths_are_essential_to_the_bound(self):
        rows, single, lower = f.bound()
        self.assertEqual(single, (1 + 3 * Fraction(comb(1728, 61), comb(1792, 61))) / 4)
        zero = sum(p * z for _, p, z, _, _ in rows)
        self.assertLess(zero, Fraction(1, 40))
        self.assertEqual(lower, zero + single * sum(p * o for _, p, _, o, _ in rows))
        self.assertGreater(lower, Fraction(1, 40))
        self.assertEqual(int(10**12 * lower), 27_248_614_218)

    def test_invalid_messages_and_samples(self):
        for invalid in (True, -1, 32, (0, 2)):
            with self.assertRaises(ValueError):
                f.error_ids(invalid)
        for bad in ([0, 0], [-1], [2048]):
            with self.assertRaises(ValueError):
                f.least_sampled(bad)
