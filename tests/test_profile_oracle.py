"""Differentials for the standalone scored-reference likelihood check."""

from fractions import Fraction
from itertools import product
from math import comb
import unittest
from unittest.mock import patch

from scripts import profile_oracle as oracle
from src import profile


def states(n):
    for drawn in range(n + 1):
        for wrong in range(drawn + 1):
            yield n, drawn, wrong


def placements(cell):
    """Place errors uniformly into slots. The ordered observed slots are fixed."""
    n, m, x = cell
    return {
        f: Fraction(comb(n - m, f - x), comb(n, f))
        for f in range(x, x + n - m + 1)
    }


class ProfileOracle(unittest.TestCase):
    def test_all_small_null_peaks_against_exact_placement_probabilities(self):
        # Audit every feasible boundary, even ones the reference grid never uses.
        cases = [s for n in range(5) for s in states(n)]
        for a, b in product(cases, repeat=2):
            left, right = placements(a), placements(b)
            laws = {(i, j): left[i] * right[j] for i in left for j in right}
            seen = a[2] + b[2]
            for limit in range(seen + 1, max(left) + max(right) + 1):
                passing = max(w for (i, j), w in laws.items() if i + j < limit)
                failing = max(w for (i, j), w in laws.items() if i + j >= limit)
                peak = oracle._boundary(a, b, limit - seen)
                label = a, b, limit
                if passing == failing:
                    self.assertIsNone(peak, label)
                    continue
                vote, i, j = peak
                self.assertEqual(vote, "ship" if passing > failing else "block", label)
                self.assertEqual(i + j, limit if vote == "ship" else limit - 1, label)
                self.assertEqual(laws[i, j], min(passing, failing), label)

    def test_mixture_multiplicities_after_rounding_and_clipping(self):
        # Exercise half-even shifts in both directions, odd basis points,
        # coincident rates, zero-width cells and clipping at the population.
        for na, nb, pivot, limit in (
            (0, 1172, 700, 736), (50, 87, 87, 90), (9, 0, 0, 1), (5, 7, 7, 12)
        ):
            for hint, vote in product((None, 0, 100, 1251, 8000, 10000), ("ship", "block")):
                tickets = dict(oracle._grid(na, nb, pivot, limit, hint, vote))
                source = profile.support(na, nb, limit, vote == "ship", pivot, hint)
                self.assertEqual(tickets, {(i, j): w for i, j, w in source})
                self.assertEqual(sum(tickets.values()), 28 if hint is None else 76)

    def match(self, a, b, pivot, limit, hint, den=200, groups=2):
        actual = oracle.action(a, b, pivot, limit, hint, den, groups)
        expected = profile.decide(a, b, limit, groups, den, pivot, hint)
        self.assertEqual(actual, expected, (a, b, pivot, limit, hint, den, groups))
        return actual

    def test_every_small_scored_reference_state(self):
        for n in range(1, 6):
            for pivot in range(n):
                for na in (0, n - pivot):
                    hints = (None, 0, 3000) if na else (None,)
                    for a, b, limit, hint in product(
                        states(na), states(n - na), range(pivot + 1, n + 1), hints
                    ):
                        for den, groups in ((2, 1), (3, 2), (200, 2)):
                            self.match(a, b, pivot, limit, hint, den, groups)

    def test_equality_at_both_thresholds(self):
        # One correct answer out of two gives likelihood ratio 2 against f>=1.
        a = (0, 0, 0)
        self.assertEqual(oracle.action(a, (2, 1, 0), 0, 1, None, 2), "ship")
        self.assertEqual(oracle.action(a, (2, 1, 0), 0, 1, None, 3), "more")
        # The block mixture has totals 3,3,5,5. One error in the first
        # position gives ratio 4 against f<=1, exactly den * groups.
        self.assertEqual(oracle.action(a, (5, 1, 1), 1, 2, None, 2, 2), "block")
        self.assertEqual(oracle.action(a, (5, 1, 1), 1, 2, None, 2, 3), "more")

    def test_arc_sized_synthetic_states(self):
        # These are constructed counts, independent of all measured answers.
        outcomes = set()
        for n, pivot in ((1172, 700), (2376, 840)):
            delta = 3 * n // 100 + 1
            limit = pivot + delta
            for paired, depth, scale in product((False, True), (1, 4, 9, 14), (-1, 0, 1, 4)):
                na = n - pivot if paired else 0
                nb = n - na
                total = pivot + scale * delta
                fa = max(0, total - nb)
                a = na, na * depth // 16, fa * depth // 16
                b = nb, nb * depth // 16, (total - fa) * depth // 16
                for hint in ((None, 300, 7500) if paired else (None,)):
                    vote = self.match(a, b, pivot, limit, hint)
                    if 0 < limit - a[2] - b[2] <= n - a[1] - b[1]:
                        outcomes.add(vote)
        self.assertEqual(outcomes, {"ship", "block", "more"})

    def test_logarithmic_partition(self):
        with patch.object(oracle, "_gain", wraps=oracle._gain) as gain:
            self.match((1536, 36, 2), (840, 28, 21), 840, 912, 300)
            self.assertLessEqual(gain.call_count, 2 * (840 - 28).bit_length() + 2)

    def test_reject_invalid_inputs(self):
        good = ((10, 5, 2), (6, 2, 1), 6, 7, None, 200, 2)
        for field, invalid in enumerate(((10, 1, 2), (6, 7, 1), 5, 6, 10001, 1, 0)):
            args = list(good)
            args[field] = invalid
            with self.subTest(args=args), self.assertRaises(ValueError):
                oracle.action(*args)


if __name__ == "__main__":
    unittest.main()
