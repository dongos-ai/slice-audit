"""Compare insertion inequalities with exact tiny prefix certificates."""

from fractions import Fraction
from itertools import permutations, product
from unittest import TestCase

from scripts import insertion_floor as floor


def decide(bits, q, batch):
    """Direct finite-completion decision after each batch."""
    for start in range(0, len(bits), batch):
        prefix = bits[: start + batch]
        possible = {
            sum(prefix) + sum(tail) >= q for tail in product((0, 1), repeat=len(bits) - len(prefix))
        }
        if len(possible) == 1:
            return len(prefix), possible.pop()
    raise AssertionError("complete task is undecided")


def case(sizes, logger, offers, models, batch=1):
    log = dict(sizes=sizes, order=logger, batch=batch, runs=[dict(offers=offers)])
    return floor.bound(log, [models])


class InsertionFloor(TestCase):
    def test_bound_at_every_partial_batch_against_all_completions(self):
        for n in range(1, 6):
            for q in range(1, n + 1):
                for batch in (1, 2, 4):
                    bills = {}
                    for raw in product((0, 1), repeat=n):
                        depth, passed = decide(raw, q, batch)
                        bills[bytes(raw)] = (depth, depth + 3 * passed)
                    for bits, (depth, _) in bills.items():
                        expected = []
                        for d in [*range(0, depth, batch), depth]:
                            values = [p for x, (_, p) in bills.items() if x[:d] == bits[:d]]
                            expected.append((d, min(values)))
                        self.assertEqual(floor._curve(bits, q, batch, 3), expected)

    def test_nonconcave_gain_and_short_final_batches(self):
        # The first row gains 12 in 10, skipping its inferior interior point.
        # The second gains 4 in 2, then 1 in 7. Buy 4 then 5 more units.
        curves = [[(0, 3), (4, 4), (10, 15)], [(0, 2), (2, 6), (5, 6), (9, 7)]]
        self.assertEqual(floor._fractional(curves, 9), Fraction(37, 6))
        with self.assertRaisesRegex(ValueError, "complete retrieval"):
            floor._fractional(curves, 18)
        for n in (5, 6, 7, 9):
            batch = 3
            choices = [*range(0, n, batch), n]
            for ends in product(choices[1:], repeat=3):
                cells = [[(d, d) for d in choices if d <= end] for end in ends]
                totals = {sum(point[0] for point in combination) for combination in product(*cells)}
                for j in range(2 * sum(ends) + 1):
                    target = Fraction(j, 2)
                    self.assertEqual(
                        floor._attainable(cells, n, batch, target),
                        min(total for total in totals if total >= target),
                    )

    def test_the_winner_can_be_known_before_its_price_is_known(self):
        # B passes and A fails on the first offer. B then fails and hides A.
        # A first is always optimal, even when the second A passes, but
        # its exact pooled bill depends on that task's decisive prefix.
        log = [[7, [2, 2], [1, 2], 0], [1, [2, 2], [0, 1], 1]]
        totals = set()
        for raw in product((0, 1), repeat=2):
            rows = [bytes([1] * 4), bytes([0, 0, 1, 1]), bytes(raw) + bytes(2)]
            result = case((2, 2), (1, 0), log, rows)
            totals.add(result["total"])
            self.assertEqual(result["order"], [0, 1])
            self.assertEqual(result["mandatory"], 1 + raw[0])
        self.assertEqual(totals, {6, 7, 8})

    def test_distinct_insertions_add_but_multiple_rivals_for_one_task_do_not(self):
        # Each lexicographically earlier task can tie the one-item blocker
        # with a miss. One actual hit on each of the two tasks rules it out.
        sizes = (2, 2, 1)
        models = [bytes([1] * 5), bytes([1, 1, 1, 1, 0])]
        result = case(sizes, (2, 1, 0), [[6, sizes, [0, 0, 1], 2]], models)
        self.assertEqual(result["order"], [2, 0, 1])
        self.assertEqual(result["mandatory"], 0)
        self.assertEqual([p["additional"] for p in result["per_task"]], [1, 1, 0])
        self.assertEqual(result["floor"], 2)

    def test_one_batch_proves_the_order_and_price_despite_32_batches_to_pass(self):
        # A complete pass costs 2,048. The first 64 hits already preclude
        # tying B's 64 misses. A first wins a tie by task index.
        models = [bytes([1] * 2102 + [0] * 62), bytes([1] * 2100 + [0] * 64)]
        log = [[2228, [2037, 1], [0, 64], 1]]
        result = case((2100, 64), (1, 0), log, models, 64)
        self.assertEqual(result["order"], [1, 0])
        self.assertEqual(result["per_task"][0]["target"], 2229)
        self.assertEqual(result["per_task"][0]["fractional"], "1")
        self.assertEqual((result["mandatory"], result["ceil_floor"], result["floor"]), (0, 1, 64))

    def test_all_true_histories_against_the_exact_cheapest_certificate(self):
        # C, B, A logging. C fails immediately on the first offer and
        # passes on the second, where B fails. Three two-bit cells remain
        # free. Enumerate all 64 completions and every purchase vector.
        sizes = (2, 2, 1)
        for batch in (1, 2):
            log = [[6, sizes, [0, 0, 1], 2], [1 + batch, sizes, [0, batch, 1], 1]]
            truth = {}
            histories = {}
            for raw in product((0, 1), repeat=6):
                hidden = tuple(bytes(raw[j : j + 2]) for j in (0, 2, 4))
                a, b, c = hidden
                offers = [(a, b, bytes(1)), (c, bytes(2), bytes([1]))]
                histories[hidden] = [bytes([1] * 5), *(b"".join(row) for row in offers)]

                def bill(order):
                    total = 5
                    for row in offers:
                        for t in order:
                            depth, passed = decide(row[t], sizes[t], batch)
                            total += depth
                            if not passed:
                                break
                    return total

                truth[hidden] = min((bill(seq), seq) for seq in permutations(range(3)))
            # For each observable prefix transcript collect the set of
            # (bill, lex-first order) answers over its consistent histories.
            exact = {}
            for choice in product(range(0, 3, batch), repeat=3):
                groups = {}
                for key, answer in truth.items():
                    prefix = tuple(bits[:d] for bits, d in zip(key, choice, strict=True))
                    groups.setdefault(prefix, []).append(key)
                for group in groups.values():
                    if len({truth[key] for key in group}) == 1:
                        for key in group:
                            exact[key] = min(exact.get(key, 6), sum(choice))
            for key, rows in histories.items():
                out = case(sizes, (2, 1, 0), log, rows, batch)
                self.assertEqual((out["total"], tuple(out["order"])), truth[key])
                self.assertLessEqual(out["mandatory"], out["ceil_floor"])
                self.assertLessEqual(out["ceil_floor"], out["floor"])
                self.assertLessEqual(out["floor"], exact[key])
