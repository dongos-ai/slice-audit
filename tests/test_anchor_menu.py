"""Exhaust the small item subsets, label assignments and disclosure histories."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
import unittest
from unittest.mock import patch

from scripts import anchor_menu as menu


@lru_cache(maxsize=32)
def population(g, s, b):
    """Each item subset has one vote, split equally across its tied marks."""
    counts = Counter()
    for ids in combinations(range(g * s), b):
        x = [0] * g
        for q in ids:
            x[q // s] += 1
        counts[tuple(x)] += 1
    shapes, marked = Counter(), Counter()
    for x, count in counts.items():
        p = Fraction(count, comb(g * s, b))
        shapes[tuple(sorted(x))] += p
        ties = [j for j in range(g) if x[j] == min(x)]
        for j in ties:
            marked[x, j] = p / len(ties)
    return shapes, marked


def transfers(shapes):
    """Use the original whole-profile probabilities, even for overlapping pairs."""
    for x, p in sorted(shapes.items()):
        lo, hi = x[0], x[-1]
        if len(x) >= 3 and x.count(lo) == x.count(hi) == 1 and hi - lo >= 3:
            y = tuple(sorted((*x[1:-1], lo + 1, hi - 1)))
            yield x, y, min(p, len(x) * shapes[y])


def original(x):
    rows = []
    for i in range(len(x)):
        row = list(x)
        row[0], row[i] = row[i], row[0]
        rows.append(tuple(row))
    return tuple(rows)


@lru_cache(maxsize=256)
def extra(rows, turns, anchored):
    """Count actual IDs in the union. The private item order in each group is fixed."""
    labels = range(len(rows))
    b = sum(rows[0])
    ids = [{(g, i) for g, n in enumerate(x) for i in range(n)} for x in rows]
    if turns is None:
        return len(set.union(*ids)) - b
    start = ids[0] if anchored else set()
    draws = turns - int(anchored)
    total = sum(
        len(start.union(*(ids[j] for j in marks))) - b for marks in product(labels, repeat=draws)
    )
    return Fraction(total, len(rows) ** draws)


class Menu(unittest.TestCase):
    def plans(self, g, s, b):
        shapes, _ = population(g, s, b)
        left = shapes.copy()
        menus = []
        by_extrema = Counter()
        for x, y, w in transfers(shapes):
            rows = menu.menu(x)
            self.assertEqual(len(rows), g)
            for j, row in enumerate(rows):
                self.assertEqual(tuple(sorted(row)), y if j == g - 1 else x)
                self.assertEqual(row[j], min(row))
                left[tuple(sorted(row))] -= w / g
            self.assertGreaterEqual(min(left.values()), 0, x)
            by_extrema[x[0], x[-1]] += w
            menus.append((rows, w, False))
        claimed = menu.masses(g, s, b)
        self.assertEqual(len(claimed), len(by_extrema))
        self.assertEqual({(m, h): w for m, h, w in claimed}, by_extrema)
        plans = menus + [(original(x), w, True) for x, w in left.items() if w]
        self.assertEqual(sum(w for _, w, _ in plans), 1)
        return plans

    def test_whole_profile_budgets_and_grouped_probabilities(self):
        for g, s in ((2, 4), (3, 3), (4, 3), (3, 5)):
            for b in range(g * s + 1):
                with self.subTest(g=g, s=s, b=b):
                    self.plans(g, s, b)
        # One profile is both an incoming image and an outgoing source.
        links = {(x, y) for x, y, _ in transfers(population(3, 5, 7)[0])}
        self.assertIn(((0, 2, 5), (1, 2, 4)), links)
        self.assertIn(((1, 2, 4), (2, 2, 3)), links)

    def test_cap_really_binds_with_tied_extremes(self):
        # At extrema 2 and 5 the ten interior counts must be five 3s and
        # five 4s. The image has six of each. Count both directly.
        x = 12 * 11 * comb(10, 5) * comb(7, 2) ** 2 * comb(7, 3) ** 10
        y = comb(12, 6) * comb(7, 3) ** 12
        self.assertEqual(Fraction(12 * y, x), Fraction(25, 27))
        self.assertEqual(menu._mass(12, 7, 42, 2, 5), 12 * y)

    def test_marked_law_under_fixed_relabeling_and_prior_reports(self):
        for g, s, b in ((3, 5, 7), (4, 3, 6), (5, 3, 7)):
            target = population(g, s, b)[1]
            plans = self.plans(g, s, b)
            labels = tuple(permutations(range(g)))
            # A menu's hidden permutation is independent of every reported
            # label. The fallback pins just the first report to slot zero.
            # Subsequent iid reports put no more restrictions on either.
            for first in (None, *range(g)):
                actual = Counter()
                for rows, weight, anchored in plans:
                    for j in range(g):
                        anchor = j if first is None else first
                        maps = [p for p in labels if not anchored or p[anchor] == 0]
                        for p in maps:
                            row = rows[p[j]]
                            x = tuple(row[i] for i in p)
                            actual[x, j] += weight / (g * len(maps))
                self.assertEqual(actual, target, (g, first))

    def test_finite_horizon_certificates_and_exact_limit(self):
        for g, s, b in ((3, 3, 4), (3, 5, 7), (4, 3, 6)):
            shapes = population(g, s, b)[0]
            for t in (1, 2, 3, 4, 5, 6, None):
                baseline = {x: extra(original(x), t, True) for x in shapes}
                price = sum(w * baseline[x] for x, w in shapes.items())
                claimed = realized = 0
                for x, y, w in transfers(shapes):
                    # Isolate the selection rule for this pair of extrema.
                    with patch.object(menu, "masses", return_value=((x[0], x[-1], w),)):
                        bound = menu.reduction(g, s, b, t)
                    if not bound and t is not None:
                        continue
                    old = Fraction((g - 1) * baseline[x] + baseline[y], g)
                    saving = w * (old - extra(menu.menu(x), t, False))
                    self.assertLessEqual(bound, saving, (x, t))
                    if t is None:
                        self.assertEqual(bound, saving)
                    claimed += bound
                    realized += saving
                result = menu.bounds(g, s, b, turns=t)
                self.assertEqual(result["anchor"], price)
                self.assertEqual(result["gain"], claimed)
                self.assertLessEqual(result["lower"], price - realized)
                self.assertLessEqual(price - realized, result["upper"])
        self.assertEqual(menu.reduction(3, 3, 4, 5), Fraction(1, 81))
        self.assertEqual(menu.bounds(3, 3, 4)["upper"], Fraction(61, 42))

    def test_reject_ineligible_profiles(self):
        for x in ((0, 3), (0, 0, 4), (0, 3, 3), (0, 1, 2), (0, 4, 1), (-1, 2, 4), (0, True, 4)):
            with self.assertRaises(ValueError):
                menu.menu(x)


if __name__ == "__main__":
    unittest.main()
