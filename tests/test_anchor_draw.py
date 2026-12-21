"""Exact finite checks for the private menu sampler, without Monte Carlo tolerances."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, islice, permutations, product
from math import comb, factorial
import unittest
from unittest.mock import patch

from scripts import anchor_draw as d
from scripts import anchor_menu


def population(g, s, b):
    shapes, marked = Counter(), Counter()
    for ids in combinations(range(g * s), b):
        x = [0] * g
        for i in ids:
            x[i // s] += 1
        shapes[tuple(sorted(x))] += 1
        minima = [j for j in range(g) if x[j] == min(x)]
        for j in minima:
            marked[tuple(x), j] += Fraction(1, len(minima) * comb(g * s, b))
    return shapes, marked


class Coins:
    """Fix bounded draws and optionally fix the two shuffled words."""

    def __init__(self, choices, words=None):
        self.choices = iter(choices)
        self.words = None if words is None else iter(words)

    def randrange(self, n):
        i = next(self.choices)
        if not 0 <= i < n:
            raise AssertionError("wrong draw range")
        return i

    def shuffle(self, labels):
        if self.words is not None:
            fixed = next(self.words)
            if sorted(labels) != sorted(fixed):
                raise AssertionError("wrong multiplicity")
            labels[:] = fixed


class MenuDraw(unittest.TestCase):
    def test_all_tickets_preserve_the_price_calculators_selected_mass(self):
        # The middle shape (1,2,4) both funds its predecessor and starts a menu.
        g, s, b = 3, 5, 7
        shapes, _ = population(g, s, b)
        for turns in (1, 2, 5, 8, None):
            got, want = Counter(), Counter()
            for x, n in shapes.items():
                routes = d._routes(x, s, turns)
                self.assertEqual(sum(k for _, k in routes), g * n)
                self.assertTrue(all(k > 0 for _, k in routes))
                for source, weight in routes:
                    if source is not None:
                        got[source] += weight
                m, h = x[0], x[-1]
                if x.count(m) > 1 or x.count(h) > 1 or h - m < 3:
                    continue
                with patch.object(anchor_menu, "masses", return_value=((m, h, Fraction(1)),)):
                    if anchor_menu.reduction(g, s, b, turns) > 0:
                        y = (m + 1, *x[1:-1], h - 1)
                        want[x] = g * min(n, g * shapes[y])
            self.assertEqual(got, want)
        routes = d._routes((1, 2, 4), 5, None)
        self.assertEqual(len(routes), 3)
        n = sum(k for _, k in routes)
        self.assertEqual(Counter(d._choose(routes, Coins([i])) for i in range(n)), dict(routes))

    def test_tied_target_can_fund_exactly_one_capped_menu(self):
        x = (48, 49, 49, 49, 50, 50, 50, 51)
        y = (49,) * 4 + (50,) * 4
        cap = 8 * d._weight(y, 100)
        self.assertLess(cap, d._weight(x, 100))
        self.assertEqual(d._routes(y, 100, None), [(x, cap)])
        self.assertEqual(dict(d._routes(x, 100, None))[x], 7 * cap)

    def test_third_mark_and_counts_given_every_previous_report_pair(self):
        # Exhaust profile routes, private labelings and mark coins. Within-label
        # ranks and slot shuffles cannot change counts, so hold them fixed here.
        g, s, b = 3, 3, 4
        shapes, target = population(g, s, b)
        queues = [range(j * s, (j + 1) * s) for j in range(g)]
        for turns in (3, 5, None):
            observed = defaultdict(Counter)
            for x in shapes:
                for source, tickets in d._routes(x, s, turns):
                    # For an original plan the first mark comes from the
                    # hidden relabeling. One redundant coin integrates to one.
                    p = Fraction(tickets, g * comb(g * s, b) * factorial(g) * g**3)
                    for names in permutations(range(g)):
                        for coins in product(range(g), repeat=3):
                            samples = d._orders(x, source, names, queues, Coins(coins))
                            first, second, third = islice(samples, 3)
                            labels = [i // s for i in third.order[:b]]
                            counts = tuple(labels.count(j) for j in range(g))
                            observed[first.mark, second.mark][counts, third.mark] += p
            self.assertEqual(set(observed), set(product(range(g), repeat=2)))
            for row in observed.values():
                self.assertEqual({k: v * g**2 for k, v in row.items()}, target)

    def test_visiting_every_role_reproduces_the_infinite_horizon_price(self):
        # Relabeling, rank shuffles and slot shuffles do not affect this bill.
        g, s, b = 3, 3, 4
        shapes, _ = population(g, s, b)
        queues = [range(j * s, (j + 1) * s) for j in range(g)]
        extra = Fraction()
        for x in shapes:
            for source, tickets in d._routes(x, s, None):
                roles = (1, 2) if source is None else (0, 1, 2)
                stream = d._orders(x, source, (2, 0, 1), queues, Coins(roles))
                draws = list(islice(stream, g))
                self.assertEqual({r.mark for r in draws}, {0, 1, 2})
                seen = {q for r in draws for q in r.order[:b]}
                extra += Fraction(tickets * (len(seen) - b), g * comb(g * s, b))
                if source:
                    minima = [sum(q // s == r.mark for q in r.order[:b]) for r in draws]
                    self.assertEqual(minima, [0, 0, 1])
        self.assertEqual(extra, Fraction(61, 42))
        self.assertEqual(extra, anchor_menu.bounds(g, s, b)["upper"])

    def test_prefix_suffix_and_private_queues_span_every_compatible_order_once(self):
        # Row zero of this menu has counts (0,1,3). Uniform multiset shuffles
        # and uniform item queues must produce every compatible permutation.
        x = (0, 1, 3)
        prefixes = set(permutations((1, 2, 2, 2)))
        suffixes = set(permutations((0, 0, 0, 1, 1)))
        ranks = [list(permutations(range(i, i + 3))) for i in (0, 3, 6)]
        orders = set()
        for prefix, suffix in product(prefixes, suffixes):
            for queues in product(*ranks):
                rng = Coins([0], [prefix, suffix])
                sample = next(d._orders(x, x, (0, 1, 2), queues, rng))
                self.assertEqual(sample.mark, 0)
                self.assertEqual(sorted(sample.order), list(range(9)))
                orders.add(sample.order)
        self.assertEqual(len(orders), comb(3, 1) * factorial(4) * factorial(5))

    def test_demo_replay_fixed_ranks_and_edge_cases(self):
        for g, s, b in ((1, 2, 0), (2, 2, 4), (3, 3, 4), (32, 64, 256)):
            rows = list(d.draw(g, s, b, 5, seed=19))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows, list(d.draw(g, s, b, 5, seed=19)))
            for mark, order in rows:
                self.assertEqual(sorted(order), list(range(g * s)))
                labels = [q // s for q in order[:b]]
                self.assertEqual(labels.count(mark), min(labels.count(j) for j in range(g)))
                for j in range(g):
                    self.assertEqual(
                        [q for q in order if q // s == j],
                        [q for q in rows[0].order if q // s == j],
                    )
        self.assertEqual(len(list(islice(d.draw(3, 3, 4, seed=7), 16))), 16)
        for kwargs in (dict(g=0), dict(s=-1), dict(b=2049), dict(turns=0), dict(seed=True)):
            with self.assertRaises(ValueError):
                d.draw(**kwargs)


if __name__ == "__main__":
    unittest.main()
