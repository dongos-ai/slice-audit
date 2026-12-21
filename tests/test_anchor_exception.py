"""Tiny exact laws for three groups of two and repeated four-item purchases."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
import unittest

from scripts import anchor_exception as ex


def item_union(path):
    # Fixed private order in each group. Reversing one queue never changes
    # how many distinct IDs consecutive prefixes cover.
    queues = ((1, 0), (2, 3), (5, 4))
    bought = set()
    for counts, _ in path:
        for q, n in zip(queues, counts, strict=True):
            bought.update(q[:n])
    return len(bought)


class AnchorException(unittest.TestCase):
    def test_all_marked_words_given_every_report_history(self):
        # Build the target from all 720 item orders, independently of the
        # omitted-pair formulas. Group words have eight underlying item orders.
        words = defaultdict(set)
        target = Counter()
        for ids in permutations(range(6)):
            word = tuple(i // 2 for i in ids)
            x = tuple(word[:4].count(j) for j in range(3))
            words[x].add(word)
            ties = [i for i in range(3) if x[i] == min(x)]
            for j in ties:
                target[word, j] += Fraction(1, 720 * len(ties))
        for law in (
            ex.swaps(),
            ex.swaps(anchor=False),
            ex.exception(),
            ex.optimal(),
            ex.swaps(4),
            ex.swaps(4, anchor=False),
            ex.common(4),
        ):
            actual = defaultdict(Counter)
            length = len(next(iter(law)))
            for path, mass in law.items():
                history = ()
                for x, j in path:
                    for w in words[x]:
                        actual[history][w, j] += mass / len(words[x])
                    history += (j,)
            for t in range(length):
                for history in product(range(3), repeat=t):
                    conditional = {k: p * 3**t for k, p in actual[history].items()}
                    self.assertEqual(conditional, target, history)

    def test_anchor_attains_the_fixed_minimum_bound_on_each_path(self):
        for length in (2, 3, 4):
            law = ex.swaps(length)
            price, profile, _ = ex.check(law, length)
            self.assertEqual(price, ex.fixed_floor(length))
            self.assertEqual(
                profile, {(0,) * length: Fraction(1, 5), (1,) * length: Fraction(4, 5)}
            )
            for path in law:
                final = path[-1][0]
                floor = max(final[j] for _, j in path[:-1]) - min(path[0][0])
                self.assertEqual(item_union(path) - 4, floor)

    def test_equal_mass_exchange_and_minimum_profiles(self):
        price, _, histogram = ex.check(ex.swaps(), 3)
        successive, _, other = ex.check(ex.swaps(anchor=False), 3)
        self.assertEqual(price, Fraction(24, 5))
        self.assertEqual((successive, other), (price, histogram))
        changed, profile, union = ex.check(ex.exception(), 3)
        self.assertEqual(price - changed, Fraction(1, 135))
        self.assertEqual(profile[0, 1, 0], Fraction(1, 135))
        self.assertEqual(profile[1, 0, 1], Fraction(1, 135))
        self.assertEqual(union[4], histogram[4])
        self.assertEqual(union[5] - histogram[5], Fraction(1, 135))
        self.assertEqual(histogram[6] - union[6], Fraction(1, 135))

    def test_optimum_conditions_on_both_first_marks(self):
        law = ex.optimal()
        mean, minima, union = ex.check(law, 3)
        self.assertEqual(mean, ex.unrestricted_floor())
        self.assertEqual(mean, Fraction(212, 45))
        self.assertEqual(union, {4: Fraction(1, 3), 5: Fraction(28, 45), 6: Fraction(2, 45)})
        self.assertEqual(sum(p for m, p in minima.items() if len(set(m)) > 1), Fraction(14, 45))
        for a, b in product(range(3), repeat=2):
            first, second = Counter(), Counter()
            extra = 0
            for path, p in law.items():
                if (path[0][1], path[1][1]) != (a, b):
                    continue
                first[path[0][0]] += 9 * p
                second[path[1][0]] += 9 * p
                chosen = path[1 if a != b else 2][0]
                charge = item_union(path) - 4
                self.assertEqual(charge, chosen[a] - min(path[0][0]))
                extra += 9 * p * charge
            self.assertEqual(extra, Fraction(8 if a == b else 12, 15))
            for column, j in ((first, a), (second, b)):
                expected = {ex.counts(j, k): Fraction(1 if j == k else 2, 5) for k in range(3)}
                self.assertEqual(column, expected)

    def test_four_offers_separate_successive_swaps(self):
        anchor = ex.swaps(4)
        successive = ex.swaps(4, anchor=False)
        price = ex.check(anchor, 4)[0]
        self.assertEqual(price, Fraction(668, 135))
        self.assertEqual(ex.check(successive, 4)[0] - price, Fraction(4, 135))
        for law, expected in ((anchor, 5), (successive, 6)):
            selected = [
                p for p in law if p[0][0] == (1, 2, 1) and tuple(j for _, j in p) == (0, 1, 2, 0)
            ]
            self.assertEqual(len(selected), 1)
            self.assertEqual(law[selected[0]], Fraction(2, 405))
            self.assertEqual(item_union(selected[0]), expected)

    def test_table_has_the_required_marginals_and_minimum_possible_union(self):
        # Every table assigning one possible prefix to each mark covers
        # five items or more. The exhibited random table attains five
        # on every realization, with the correct distribution per column.
        columns = [[state for state in ex.initial() if state[1] == j] for j in range(3)]
        self.assertEqual(min(map(item_union, product(*columns))), 5)
        marginals = Counter()
        for plans, weight in ex.tables():
            self.assertEqual(tuple(j for _, j in plans), (0, 1, 2))
            self.assertEqual(item_union(plans), 5)
            for state in plans:
                marginals[state] += weight / 3
        self.assertEqual(marginals, ex.initial())

    def test_horizon_formulas_and_exact_limits(self):
        for length in range(1, 6):
            anchor, successive, common, lower = ex.prices(length)
            for law, bill in (
                (ex.swaps(length), anchor),
                (ex.swaps(length, anchor=False), successive),
                (ex.common(length), common),
            ):
                self.assertEqual(ex.check(law, length)[0], bill)
                self.assertEqual(sum(p * item_union(path) for path, p in law.items()), bill)
                self.assertLessEqual(lower, bill)
            missed = sum(len(set(js)) < 3 for js in product(range(3), repeat=length))
            self.assertEqual(lower, 5 - Fraction(missed, 3**length))
            self.assertEqual(common, 5 - Fraction(11 + 2 ** (length + 1), 5 * 3**length))
        self.assertLess(ex.prices(4)[2], ex.prices(4)[0])
        self.assertGreater(ex.prices(5)[0], 5)
        self.assertEqual(ex.limits(), (Fraction(26, 5), 6, 5, 5))
        # The gap to the unrestricted limit is bounded explicitly at every T.
        _, _, table, floor = ex.prices(60)
        self.assertLess(floor, table)
        self.assertLess(table, 5)
        self.assertLess(5 - floor, Fraction(1, 10**9))

    def test_correct_individual_marginals_can_fail_after_disclosure(self):
        repeated = {(state,) * 3: mass for state, mass in ex.initial().items()}
        with self.assertRaisesRegex(ValueError, "conditional marked law"):
            ex.check(repeated, 3)


if __name__ == "__main__":
    unittest.main()
