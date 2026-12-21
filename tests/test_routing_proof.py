"""Independent enumerations of likelihoods, pilot reuse and release decisions."""

import itertools
import unittest
from fractions import Fraction
from functools import lru_cache
from math import comb, perm
from unittest.mock import patch

import numpy as np

from src.bounds import BLOCK, MORE, SHIP
from src.profile import decide, support
from src.race import race


def all_states(n):
    for m in range(n + 1):
        for x in range(m + 1):
            yield n, m, x


def brute_decision(a, b, k, pivot, hint, den):
    """Count ordered draws of distinguishable items for every possible allocation."""
    if a[2] + b[2] >= k:
        return BLOCK
    if a[2] + b[2] + a[0] - a[1] + b[0] - b[1] < k:
        return SHIP

    def count(cell, f):
        n, m, x = cell
        return perm(f, x) * perm(n - f, m - x)

    paths = {(f, g): count(a, f) * count(b, g) for f in range(a[0] + 1) for g in range(b[0] + 1)}
    # Share only the specific prior grid. No production likelihood, mode
    # search or profile likelihood code enters this independent calculation.
    for clear, factor, vote in [(True, den, SHIP), (False, 2 * den, BLOCK)]:
        prior = support(a[0], b[0], k, clear, pivot, hint)
        null = max(x for (i, j), x in paths.items() if (i + j >= k) == clear)
        num = sum(w * paths[i, j] for i, j, w in prior)
        if num >= factor * sum(w for _, _, w in prior) * null:
            return vote
    return MORE


def draw(n, f, count):
    """Batch transition probabilities from a fixed remaining population."""
    for x in range(max(0, count + f - n), min(f, count) + 1):
        yield x, Fraction(comb(f, x) * comb(n - f, count - x), comb(n, count))


def exact_risk(na, nb, fa, fb, width, k, den, paired, hint):
    """Integrate over a uniform pilot and all adaptive continuations of one task.

    A fixed external pilot has chosen the branch and optional hint. Even in
    the uniform branch, the pilot is first generated as a mix of A and B.
    """
    wrong_vote = SHIP if fa + fb >= k else BLOCK
    n = (na, nb) if paired else (0, na + nb)
    f = (fa, fb) if paired else (0, fa + fb)

    @lru_cache(maxsize=None)
    def error(m0, x0, m1, x1):
        state = ((n[0], m0, x0), (n[1], m1, x1))
        action = decide(*state, k, 2, den, nb, hint)
        if action != MORE:
            return Fraction(action == wrong_vote)
        if m0 + m1 == na + nb:
            raise AssertionError("Undecided after a census")
        # Independently implement allocation, using observed counts only.
        unseen = [i for i, (size, m, _) in enumerate(state) if size and m == 0]
        if unseen:
            j = unseen[0]
        else:
            scores = []
            for size, m, x in state:
                p = (x + 0.5) / (m + 1)
                scores.append(size * (p * (1 - p)) ** 0.5 / (m + width / 2) if m < size else 0)
            j = int(scores[1] > scores[0])
        size, m, x = state[j]
        batch = min(width, size - m)
        probability = Fraction(0)
        for hits, weight in draw(size - m, f[j] - x, batch):
            child = [m0, x0, m1, x1]
            child[2 * j] += batch
            child[2 * j + 1] += hits
            probability += weight * error(*child)
        return probability

    total = probability = Fraction(0)
    for m, weight in draw(na + nb, na, width):
        for u, pa in draw(na, fa, m):
            for v, pb in draw(nb, fb, width - m):
                start = (m, u, width - m, v) if paired else (0, 0, width, u + v)
                probability += weight * pa * pb * error(*start)
                total += weight * pa * pb
    if total != 1:
        raise AssertionError("Pilot weights must sum to one")
    return probability


class RoutedProof(unittest.TestCase):
    def test_likelihood_against_ordered_draws_and_full_scan(self):
        # Include empty cells, unobserved strata, flat modes and impossibilities.
        for na, nb, pivot in [(0, 7, 3), (4, 3, 3), (6, 0, 0)]:
            for a, b in itertools.product(all_states(na), all_states(nb)):
                for k in range(pivot + 1, na + nb + 1):
                    for den in (2, 40):
                        for hint in (None, 0, 3000) if na else (None,):
                            self.assertEqual(
                                decide(a, b, k, 2, den, pivot, hint),
                                brute_decision(a, b, k, pivot, hint, den),
                                (a, b, k, pivot, hint, den),
                            )

    def test_both_statistical_exits_before_certainty(self):
        # Both truth labels are still compatible with each observed prefix.
        self.assertEqual(decide((50, 40, 0), (50, 0, 0), 54, 2, 40, 50, 0), SHIP)
        self.assertEqual(decide((500, 80, 75), (500, 80, 75), 531, 2, 40, 500, 7500), BLOCK)

    def test_random_pilot_with_every_allocation(self):
        # The relaxed denominator deliberately exercises early decisions on
        # small populations. The last three use the public error budget.
        worst = {SHIP: Fraction(0), BLOCK: Fraction(0)}
        for na, nb, width, k, den in [
            (5, 3, 2, 4, 2),
            (7, 4, 3, 5, 40),
            (9, 6, 3, 8, 40),
            (11, 4, 2, 7, 40),
        ]:
            for fa, fb in itertools.product(range(na + 1), range(nb + 1)):
                bound = Fraction(1, den if fa + fb >= k else 2 * den)
                for paired, hint in [(False, None), (True, None), (True, 0), (True, 3000)]:
                    risk = exact_risk(na, nb, fa, fb, width, k, den, paired, hint)
                    self.assertLessEqual(risk, bound, (na, nb, fa, fb, paired, hint))
                    if den == 40:
                        error = SHIP if fa + fb >= k else BLOCK
                        worst[error] = max(worst[error], risk)
        self.assertEqual(worst, {SHIP: Fraction(61, 17325), BLOCK: Fraction(1, 715)})

    def test_both_routes_in_real_scheduler_for_all_permutations(self):
        # Two four-item tasks. Hold the candidate fixed and control *only*
        # the two original uniform orders. There are exactly 24^2 paths.
        groups = [np.arange(4), np.arange(4, 8)]
        reference = np.array([True, True, False, False] * 2)
        wrong = np.array([True, False, True, False, True, True, True, False])
        orders = list(itertools.permutations(range(4)))
        branches = set()
        mistakes = 0
        for pair in itertools.product(orders, repeat=2):
            visited = []
            hints = []

            class Preset:
                def __init__(self, entropy):
                    _, self.group, self.cell = entropy

                def permutation(self, rows):
                    if not len(rows):
                        return rows.copy()
                    if self.cell != 1:
                        raise AssertionError("A routed pilot must start uniformly")
                    return rows[list(pair[self.group])]

            def observe(ids):
                visited.extend(ids.tolist())
                return wrong[ids]

            def track(a, b, k, count, den, pivot, hint):
                hints.append(hint)
                return decide(a, b, k, count, den, pivot, hint)

            with patch("src.race.np.random.default_rng", Preset), patch("src.race.decide", track):
                record = race(
                    groups,
                    np.zeros(8),
                    observe,
                    0,
                    batch=2,
                    targets=[3, 3],
                    baseline=reference,
                    pool=True,
                    route=0.5,
                    detail=True,
                )
            self.assertEqual(record.calls, len(visited))
            self.assertEqual(record.calls, len(set(visited)))
            mistakes += int(record.outcome != BLOCK)
            for g in (0, 1):
                own = groups[g][list(pair[g][:2])]
                other = groups[1 - g][list(pair[1 - g][:2])]
                flips = int((reference[other] != ~wrong[other]).sum())
                branches.add(flips)
                use_pair = flips <= 1
                event = record.checks[g]
                self.assertEqual(event["group"], g)
                self.assertEqual(event["cell"], -1 if use_pair else 1)
                positive = other[reference[other]]
                expected = None
                if use_pair and len(positive):
                    # With two pilot rows, possible rates are 0, 1/2 and 1.
                    expected = 10000 * int(wrong[positive].sum()) // len(positive)
                self.assertEqual(hints[g], expected)
                for name, yes in (("a", True), ("b", False)):
                    sampled = own[reference[own] == yes] if use_pair else (own[:0] if yes else own)
                    size = 2 if use_pair else (0 if yes else 4)
                    self.assertEqual(event[name], (size, len(sampled), int(wrong[sampled].sum())))
        self.assertEqual(branches, {0, 1, 2})
        self.assertLessEqual(Fraction(mistakes, len(orders) ** 2), Fraction(1, 40))
