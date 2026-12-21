"""A finite counterexample to reusing an order after full disclosure.

The toy controller below uses the real paired auditor. The test checks the
statistical argument, not the incumbent implementation or scorer isolation.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb, floor
import unittest

import numpy as np

from src.difference import audit_pair

N, BATCH, PCT, DEN = 17, 7, 12, 40 * 3
IDS = tuple(range(N))
PERFECT = frozenset()


def oracle(losses):
    """One perfect reference, with loss positions in draw order.

    Evaluate the published rational factors from the complete word's
    prefixes. The production integer helpers do not enter this calculation.
    """
    k = PCT * N // 100 + 1
    scale = 2**40
    wealth = {1: scale, -1: scale}
    word = tuple(int(i in losses) for i in IDS)
    for start in range(0, N, BATCH):
        end = min(start + BATCH, N)
        seen = sum(word[:end])
        if seen - (N - end) >= k:
            return "block", "count", end
        if seen + (N - end) < k:
            return "ship", "count", end
        h = sum(word[:start])
        for sign, bound in ((1, k), (-1, 1 - k)):
            u = Fraction(bound - sign * h, N - start)
            v = Fraction(sign * h, start + 32)
            q = Fraction(h + 4, start + 32) - v * v
            a = min(230, max(0, floor(256 * (u - v) * (1 - u) / (q + (u - v) ** 2))))
            for t in range(start, end):
                lower = Fraction(bound - sign * sum(word[:t]), N - t)
                if -1 <= lower < 1:
                    factor = 1 + Fraction(a, 256) * (lower - sign * word[t]) / (1 - lower)
                    wealth[sign] = floor(wealth[sign] * factor)
        if wealth[-1] >= DEN * scale:
            return "block", "wealth", end
        if wealth[1] >= DEN * scale:
            return "ship", "wealth", end
    raise AssertionError("unresolved census")


# Relabel a fixed production permutation to realize each desired order. This
# represents all orders by counting positions, without sampling many seeds.
SEED = 41
ORDER = np.random.default_rng([SEED, 0]).permutation(N)


def audit(order, incumbent_errors, challenger_errors, cache):
    """Toy scorer with a surviving cache and a fresh identity for each challenger."""
    labels = np.empty(N, dtype=np.int64)
    labels[ORDER] = order
    reference = dict(cache)
    challenger = {}

    def ask(ids):
        keys = labels[ids].tolist()
        for i in keys:
            if i not in reference:
                reference[i] = i not in incumbent_errors
            challenger[i] = i not in challenger_errors
        return np.array([[answers[i] for i in keys] for answers in (reference, challenger)])

    result = audit_pair([N], ask, SEED, den=DEN, batch=BATCH, pct=PCT)
    survivor = challenger if result.outcome == "ship" else reference
    return result, survivor, len(reference) - len(cache)


class RestartProof(unittest.TestCase):
    def test_every_three_loss_word_and_the_all_tie_prefix(self):
        self.assertEqual(oracle(PERFECT), ("ship", "wealth", 14))
        for losses in combinations(IDS, 3):
            # Only the completely unseen triple escapes the auditor.
            truth = ("ship", "wealth", 14) if losses == IDS[-3:] else ("block", "count", 17)
            self.assertEqual(oracle(losses), truth, losses)
            result, _, _ = audit(IDS, PERFECT, losses, {})
            self.assertEqual((result.outcome, result.reason, result.calls), truth, losses)

    def test_first_error_under_restart_and_disclosed_order_reuse(self):
        # Relabel the original revealed order to 0,...,13. Any such history
        # has precisely the same conditional experiment after the restart.
        first, survivor, _ = audit(IDS, PERFECT, PERFECT, {})
        self.assertEqual((first.outcome, first.calls), ("ship", 14))
        disclosed = tuple(survivor)
        self.assertEqual(disclosed, IDS[:14])
        unseen = frozenset(IDS).difference(disclosed)
        other = frozenset(disclosed[:3])

        def continuation(order):
            second, saved, misses = audit(order, PERFECT, unseen, survivor)
            # The third offer uses the earlier disclosure and just the second
            # verdict. A promoted model really does become the next reference.
            promoted = second.outcome == "ship"
            reference = unseen if promoted else PERFECT
            challenger = PERFECT if promoted else other
            third, _, more = audit(order, reference, challenger, saved)
            self.assertEqual(misses, 0 if promoted else 3)
            self.assertEqual(more, 0)
            self.assertEqual(set(saved), set(order[:14]) if promoted else set(IDS))
            self.assertTrue(all(saved.values()))
            return promoted, third.outcome != ("ship" if promoted else "block")

        # Each unordered suffix stands for 14! 3! orders. The previous test
        # verifies that within-prefix positions do not change this verdict.
        errors = Counter()
        for suffix in combinations(IDS, 3):
            prefix = tuple(i for i in IDS if i not in suffix)
            errors[continuation(prefix + suffix)] += 1
        self.assertEqual(errors, {(True, False): 1, (False, True): 1, (False, False): 678})
        total = comb(N, 3)
        self.assertEqual(sum(errors.values()), total)
        self.assertLess(Fraction(2, total), Fraction(3, DEN))
        # Conditioning on a correct second verdict removes one suffix.
        conditional = Fraction(errors[False, True], total - errors[True, False])
        self.assertGreater(conditional, Fraction(1, total))
        self.assertEqual(continuation(IDS), (True, False))
        self.assertEqual(tuple(survivor), disclosed)
