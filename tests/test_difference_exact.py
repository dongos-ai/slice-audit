"""Exact path checks for paired checkpoint decisions and shared order exposure."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import comb, floor
import unittest

import numpy as np

from src.chain import audit_chain
from src.difference import audit_pair


def oracle(word, *, batch=1, den=2, pct=3, groups=1, trace=None):
    """Read one complete ordered difference string using rational arithmetic.

    This uses no production stake, evidence, state or scheduling helpers.
    Read prefix sums directly from the word rather than carrying a mutable gap.
    """
    n = len(word)
    k = n * pct // 100 + 1
    scale = 2**40
    wealth = {1: scale, -1: scale}
    for start in range(0, n, batch):
        end = min(n, start + batch)
        h = sum(abs(x) for x in word[:start])
        for sign, boundary in ((1, k), (-1, 1 - k)):
            m = sign * sum(word[:start])
            u = Fraction(boundary - m, n - start)
            v = Fraction(m, start + 32)
            q = Fraction(h + 4, start + 32) - v**2
            a = min(230, max(0, floor(256 * (u - v) * (1 - u) / (q + (u - v) ** 2))))
            for t in range(start, end):
                lower = Fraction(boundary - sign * sum(word[:t]), n - t)
                if -1 <= lower < 1:
                    factor = 1 + Fraction(a, 256) * (lower - sign * word[t]) / (1 - lower)
                    wealth[sign] = floor(wealth[sign] * factor)
            if trace is not None and sign == 1:
                trace.append((end, a, wealth[sign]))
        total, left = sum(word[:end]), n - end
        if total - left >= k:
            return "block", end, "count"
        if total + left < k:
            return "ship", end, "count"
        if wealth[-1] >= den * groups * scale:
            return "block", end, "wealth"
        if wealth[1] >= den * scale:
            return "ship", end, "wealth"
    raise AssertionError("a census must resolve the comparison")


def run_words(*words, seed=919, **kwargs):
    """Relabel fixed rows so the driver's draw order realizes these words."""
    sizes = tuple(map(len, words))
    diff = np.empty(sum(sizes), dtype=np.int8)
    offset = 0
    for g, word in enumerate(words):
        order = np.random.default_rng([seed, g]).permutation(len(word))
        diff[offset + order] = word
        offset += len(word)
    # Exercise both sorts of zero, including pairs where both answers are wrong.
    tie = (diff == 0) & (np.arange(len(diff)) % 2 == 0)
    hits = np.stack(((diff > 0) | tie, (diff < 0) | tie))
    return audit_pair(sizes, lambda ids: hits[:, ids], seed, **kwargs)


class ExactDifference(unittest.TestCase):
    def test_every_five_item_path_including_both_error_directions(self):
        for batch, pct, den in ((1, 3, 2), (2, 3, 2), (3, 40, 3)):
            settings = dict(batch=batch, pct=pct, den=den)
            paths, errors = Counter(), Counter()
            for word in product((-1, 0, 1), repeat=5):
                expected = oracle(word, **settings)
                got = run_words(word, **settings)
                self.assertEqual((got.outcome, got.calls, got.reason), expected, (word, settings))
                key = word.count(1), word.count(-1)
                paths[key] += 1
                errors[key] += int((got.outcome == "block") != (sum(word) > 5 * pct // 100))
            # Conditional on the fixed population, distinct words are equiprobable.
            directions = set()
            for (losses, gains), count in paths.items():
                self.assertEqual(count, comb(5, losses) * comb(5 - losses, gains))
                risk = Fraction(errors[losses, gains], count)
                self.assertLessEqual(risk, Fraction(1, den))
                if risk:
                    directions.add(losses - gains > 5 * pct // 100)
            if batch == 1:
                self.assertEqual(directions, {True, False})

    def test_two_tasks_retire_or_block_at_different_rounds(self):
        # An early loss can conceal a later recovery. Both permutations are
        # independent, so enumerate their Cartesian product, including ties.
        passing = set(permutations((1, -1, 0, 0, 0, 0)))
        failing = set(permutations((1, 0, 0, 0, 0)))
        local = {w: oracle(w, groups=2) for w in passing | failing}
        for second in (passing, failing):
            errors = 0
            for a, b in product(passing, second):
                decisions = local[a], local[b]
                blocks = [(d, g) for g, (choice, d, _) in enumerate(decisions) if choice == "block"]
                if blocks:
                    rounds, group = min(blocks)
                    outcome = "block"
                else:
                    rounds, group = max(d for _, d, _ in decisions), -1
                    outcome = "ship"
                depths = tuple(min(d, rounds) for _, d, _ in decisions)
                got = run_words(a, b, den=2, batch=1)
                self.assertEqual(
                    (got.outcome, got.group, got.rounds, got.depths),
                    (outcome, group, rounds, depths),
                    (a, b),
                )
                self.assertEqual(got.calls, sum(depths))
                errors += int((got.outcome == "block") != (max(sum(a), sum(b)) >= 1))
            self.assertLessEqual(Fraction(errors, len(passing) * len(second)), Fraction(1, 2))

    def test_fixed_three_model_chain_shares_rows_and_has_dependent_errors(self):
        # Each edge loses one *different* row. There are 30 equally likely
        # ordered pairs of loss positions in a common six-item permutation.
        seed = 511
        order = np.random.default_rng([seed, 0]).permutation(6)
        outcomes = Counter()
        for i, j in permutations(range(6), 2):
            hits = np.ones((3, 6), dtype=bool)
            hits[1:, order[i]] = False
            hits[2, order[j]] = False
            paid = set()
            depths = []
            errors = []
            for edge in range(2):

                def ask(ids):
                    paid.update((model, int(row)) for model in (edge, edge + 1) for row in ids)
                    return hits[edge : edge + 2, ids]

                got = audit_pair([6], ask, seed, den=4, batch=1)
                depths.append(got.calls)
                errors.append(got.outcome == "ship")
            outcomes[tuple(errors)] += 1
            self.assertEqual(len(paid), sum(depths) + max(depths))
        # A loss in the last position is missed. Both losses cannot be last.
        self.assertEqual(outcomes, {(False, False): 20, (True, False): 5, (False, True): 5})
        self.assertLessEqual(Fraction(10, 30), Fraction(2, 4))

    def test_adaptive_candidate_breaks_the_guarantee_without_knowing_the_seed(self):
        # Use the actual 40E risk denominator and the actual round size.
        n = 2048
        k = 3 * n // 100 + 1
        trace = []
        expected = oracle((0,) * n, batch=64, den=80, trace=trace)
        self.assertEqual(expected, ("ship", 256, "wealth"))
        self.assertEqual(
            trace,
            [
                (64, 59, 1752599290845),
                (128, 181, 7601094079480),
                (192, 230, 51994222560527),
                (256, 230, 380975253248825),
            ],
        )
        for seed in (0, 29, 1 << 99):
            exposed = set()

            def first(ids):
                exposed.update(map(int, ids))
                return np.ones((2, len(ids)), dtype=bool)

            initial = audit_pair([n], first, seed, den=80)
            self.assertEqual((initial.outcome, initial.calls, initial.reason), expected)
            self.assertEqual(len(exposed), 256)
            # This model is deliberately selected AFTER the first audit.
            hits = np.ones((2, n), dtype=bool)
            hits[1, sorted(set(range(n)) - exposed)[:k]] = False
            self.assertEqual(hits[0].sum() - hits[1].sum(), k)
            reused = audit_pair([n], lambda ids: hits[:, ids], seed, den=80)
            self.assertEqual(reused, initial)
            # Replay the exposed design through the actual two-vector cache.
            # It may save work but must not change the paired audit's result.
            purchased = {model: set() for model in ("A", "B", "C")}

            def score(model, ids):
                self.assertTrue(purchased[model].isdisjoint(ids))
                purchased[model].update(map(int, ids))
                return hits[int(model == "C"), ids]

            chain = audit_chain([n], tuple(purchased), score, shared=True, seeds=[seed])
            self.assertEqual([r.audit for r in chain], [initial, reused])
            self.assertEqual([r.paid for r in chain], [512, 256])
            self.assertTrue(all(ids == exposed for ids in purchased.values()))

    def test_sorting_is_a_relaxation_when_task_depths_are_coupled(self):
        # Each pair is a vector of two task depths. Rows index repetitions.
        left = ((1, 1), (2, 2))
        right = ((1, 2), (2, 1))

        def summed_maxima(a, b):
            return sum(max(x, y) for x, y in zip(a, b, strict=True))

        lower = 0
        for a, b in zip(zip(*left), zip(*right), strict=True):
            marginal = summed_maxima(sorted(a), sorted(b))
            self.assertEqual(marginal, min(summed_maxima(a, p) for p in permutations(b)))
            lower += marginal
        joint = min(
            sum(summed_maxima(a, b) for a, b in zip(left, p, strict=True))
            for p in permutations(right)
        )
        self.assertEqual((lower, joint), (6, 7))
