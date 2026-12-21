"""Compare the joint bounds with complete binary response tables."""

from itertools import permutations, product
import unittest

from scripts.censored_bound import verify_prices
from scripts.shared_log import interval


def visit(order, bits, q, batch):
    """Operational oracle. Read whole batches until the next task or rejection."""
    depths = [0] * len(bits)
    for t in order:
        hits = 0
        while hits < q[t]:
            start = depths[t]
            block = bits[t][start : start + batch]
            hits += sum(block)
            depths[t] += len(block)
            if hits + len(bits[t]) - depths[t] < q[t]:
                return sum(depths), q, tuple(depths), t
    raise AssertionError("an observed failure must still block")


class SharedLog(unittest.TestCase):
    def test_all_order_pairs_under_every_hidden_answer(self):
        sizes, logged = (2, 3, 2), (0, 1, 2)
        orders = list(permutations(logged))
        for b, c, batch in product(range(4), range(3), (1, 2, 64)):
            q = (1, b, c)
            costs = []
            receipts = set()
            for fill in product((0, 1), repeat=5):
                bits = ((0, 0), fill[:3], fill[3:])
                receipts.add(visit(logged, bits, q, batch))
                costs.append({o: visit(o, bits, q, batch)[0] for o in orders})
            self.assertEqual(len(receipts), 1)
            for left, right in product(orders, repeat=2):
                differences = [row[left] - row[right] for row in costs]
                self.assertEqual(
                    interval(sizes, logged, receipts, left, right, batch),
                    (min(differences), max(differences)),
                    (q, batch, left, right),
                )

    def test_common_first_task_removes_a_spurious_reversal(self):
        # If B fails the two paths stop together. Otherwise C either
        # replaces the equally expensive A, or adds two to the bill.
        sizes, logged = (2, 3, 2), (0, 1, 2)
        left, right = (1, 2, 0), (1, 0, 2)
        rows = [[9, [1, 1, 1], [2, 0, 0], 0]]  # Includes seven initial answers.
        prices = verify_prices(sizes, logged, rows, {"L": left, "R": right})["prices"]
        a, b = prices["L"], prices["R"]
        self.assertEqual((a[0] - b[1], a[1] - b[0]), (-2, 4))
        self.assertEqual(interval(sizes, logged, rows, left, right), (0, 2))
        self.assertEqual(interval(sizes, logged, rows, right, left), (-2, 0))

    def test_known_pass_and_independent_rejections_with_a_promotion(self):
        sizes, q, logger = (2, 3, 2), (1, 2, 1), (0, 1, 2)
        left, right = (2, 1, 0), (1, 0, 2)
        # A fails on the first rejection. On the second A passes after
        # two questions and B fails in the final one-question batch.
        rows = [(9, q, (2, 0, 0), 0), (7, q, sizes, None), (5, q, (2, 3, 0), 1)]
        differences = []
        for fill in product((0, 1), repeat=7):
            first = ((0, 0), fill[:3], fill[3:5])
            second = ((0, 1), (0, 1, 0), fill[5:])
            self.assertEqual(visit(logger, second, q, 2), rows[-1])
            differences.append(
                sum(
                    visit(left, bits, q, 2)[0] - visit(right, bits, q, 2)[0]
                    for bits in (first, second)
                )
            )
        self.assertEqual(
            interval(sizes, logger, iter(rows), left, right, 2),
            (min(differences), max(differences)),
        )
        self.assertEqual(interval(sizes, logger, rows[1:2], left, right, 2), (0, 0))

    def test_invalid_design(self):
        order = (0, 1)
        with self.assertRaises(ValueError):
            interval((1, 1), order, [], (0, 0), order)
        with self.assertRaises(ValueError):
            interval((1, 1), order, [], order, order, batch=True)
