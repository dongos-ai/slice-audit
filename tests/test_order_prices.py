"""Constructed Record bills and independent possible-completion pricing."""

from fractions import Fraction
from itertools import accumulate, pairwise, permutations
from math import factorial
import unittest

from scripts.order_prices import costs


def direct(sizes, run, order, batch):
    """Visit batches until every possible tail implies the same required reply."""
    spans = list(pairwise(accumulate(sizes, initial=0)))
    thresholds = [0] * len(sizes)
    receipts = []
    paid = 0
    for i, model in enumerate(run):
        cells = [model[a:b] for a, b in spans]
        seen = [0] * len(sizes)

        def learn(t, reply):
            nonlocal paid
            while True:
                low = sum(cells[t][:seen[t]])
                missing = sizes[t] - seen[t]
                possible = {reply(value) for value in range(low, low + missing + 1)}
                if len(possible) == 1:
                    return possible.pop()
                width = min(batch, missing)
                seen[t] += width
                paid += width

        failed = None
        if i:
            for t in order:
                if not learn(t, lambda value, q=thresholds[t]: value >= q):
                    failed = t
                    break
        if failed is None:
            for t, n in enumerate(sizes):
                thresholds[t] = learn(
                    t, lambda value, q=thresholds[t], d=3 * n // 100: max(q, value - d)
                )
        if i:
            receipts.append((paid, failed))
            paid = 0
    return receipts


class OrderPrices(unittest.TestCase):
    def test_eight_tasks_against_uniform_first_failure_identity(self):
        # With f failing tasks the f+1 gaps of passes are exchangeable.
        # The mean position of the first failure is therefore 9/(f+1).
        counts = (1, 2, 4, 8)
        run = [bytes([1]) * 8] * 2
        run += [bytes(f) + bytes([1]) * (8 - f) for f in counts]
        panel = costs((1,) * 8, [run])
        total = 0
        for expected, (order, bill) in zip(permutations(range(8)), panel.prices(), strict=True):
            self.assertEqual(order, expected)
            total += bill
        mean = 16 + sum(Fraction(9, f + 1) for f in counts)
        self.assertEqual(Fraction(total, factorial(8)), mean)

    def test_greedy_can_lose_and_exhaustive_ties_are_lexicographic(self):
        # All three tasks cost one question. A fails most frequently but
        # B and C have disjoint failure sets that cover every rejection.
        run = [b"\1\1\1"]
        run += [b"\0\0\1"] * 3 + [b"\0\1\0"] * 3
        run += [b"\1\0\1"] * 2 + [b"\1\1\0"] * 2
        panel = costs([1, 1, 1], [run])
        self.assertEqual(panel.greedy, (0, 1, 2))
        self.assertEqual(panel.price(panel.greedy), 19)
        entries = list(panel.prices())
        self.assertEqual([order for order, _ in entries], list(permutations(range(3))))
        self.assertEqual([price for _, price in entries], [19, 19, 20, 18, 20, 18])
        self.assertEqual(min(entries, key=lambda pair: pair[1]), ((1, 2, 0), 18))
        self.assertEqual(panel.details([1, 2, 0])[0][0], (4, 1))

    def test_rates_charge_passes_and_tie_zero_failures_even_with_no_work(self):
        # Task 1 has two cheap failures but a six-answer pass. Task 2 has
        # one failure in three visits. Task 0 costs zero, task 3 costs three.
        initial = bytes([0] + [1] * 8)
        first = bytes([1, 0] + [1] * 7)
        last = bytes([1] * 7 + [0, 1])
        panel = costs((1, 6, 1, 1), [[initial, first, first, last]], batch=1)
        self.assertEqual(panel.greedy, (2, 1, 0, 3))
        self.assertEqual(panel.details(panel.greedy), [[(11, 1), (2, 1), (1, 2)]])
        self.assertEqual(panel.price(panel.greedy), 14)

    def test_zero_initial_hurdle_cleanup_and_later_decline(self):
        low = bytes(33) + b"\1"
        run = [low, b"\1\1\1" + bytes(31), b"\1\1" + bytes(32), low]
        single = costs((34,), [run], 1)
        self.assertEqual(single.details((0,)), [[(67, None), (33, None), (33, 0)]])
        self.assertEqual(list(single.prices()), [((0,), 133)])
        # A short final batch must be purchased even when it overshoots.
        partial = costs((34,), [run], 8)
        self.assertEqual(partial.details((0,)), [[(68, None), (34, None), (34, 0)]])

    def test_every_order_multiple_runs_and_counterfactual_completions(self):
        sizes = (34, 5, 3)

        def models(scores):
            result = []
            for shift, row in enumerate(scores):
                chunks = []
                for n, correct in zip(sizes, row, strict=True):
                    bits = bytes([1]) * correct + bytes(n - correct)
                    cut = shift % n
                    chunks.append(bits[cut:] + bits[:cut])
                result.append(b"".join(chunks))
            return result

        runs = [
            models([(3, 3, 1), (2, 3, 1), (1, 5, 2), (3, 4, 0), (22, 5, 2), (20, 2, 1)]),
            models([(1, 0, 0), (0, 0, 0), (3, 2, 3), (2, 1, 3), (1, 3, 3)]),
        ]
        for batch in (1, 3, 8, 64):
            # The source iterators cannot be read for a second order.
            panel = costs(iter(sizes), (iter(run) for run in runs), batch)
            entries = list(panel.prices())
            self.assertEqual(len(entries), 6)
            for order, bill in entries:
                expected = [direct(sizes, run, order, batch) for run in runs]
                self.assertEqual(panel.details(iter(order)), expected)
                self.assertEqual(bill, sum(x for run in expected for x, _ in run))
                self.assertEqual(panel.price(order), bill)
            self.assertEqual(entries, list(panel.prices()))

    def test_no_rejections_and_bad_permutations(self):
        panel = costs([1, 2, 3], [[bytes(6), bytes(6)]])
        self.assertEqual(panel.greedy, (0, 1, 2))
        self.assertEqual(list(panel.prices()), [(p, 12) for p in permutations(range(3))])
        for method in (panel.price, panel.details):
            for bad in (None, [0, 1], [0, 1, 1], [False, 1, 2], [-1, 1, 2], [0, 1, 3]):
                with self.subTest(order=bad), self.assertRaises(ValueError):
                    method(bad)

    def test_refuse_invalid_measurements(self):
        valid = [[b"\0", b"\1"]]
        for sizes, panel in (
            ([], valid), ([True], valid), ([0], valid), ([1], []), ([1], [[]]),
            ([1], [[b"\1"]]), ([1], [[b"\1", b"\2"]]), ([1], [[b"\1", b""]]),
            ([1], [[b"\1", [True]]]), ([1], None), ([1], [None]),
        ):
            with self.subTest(sizes=sizes, panel=panel), self.assertRaises(ValueError):
                costs(sizes, panel)
        for batch in (0, True, 65, -3, 1.0):
            with self.assertRaises(ValueError):
                costs([1], valid, batch)


if __name__ == "__main__":
    unittest.main()
