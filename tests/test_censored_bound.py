"""Exhaustively vary unread answers and rerun the resulting complete offers."""

from itertools import permutations, product
import json
from math import factorial
import unittest

from scripts.censored_bound import verify_prices


def simulate(models, order, batch):
    """Ask until all possible totals give the same answer to the next question."""
    thresholds = [0] * len(order)
    rows = []
    paid = 0
    for i, cells in enumerate(models):
        depths = [0] * len(order)

        def learn(t, decide):
            while True:
                known = sum(cells[t][: depths[t]])
                unseen = len(cells[t]) - depths[t]
                replies = {decide(x) for x in range(known, known + unseen + 1)}
                if len(replies) == 1:
                    return replies.pop()
                depths[t] += min(batch, unseen)

        failed = None
        if i:
            for t in order:
                if not learn(t, lambda x, q=thresholds[t]: x >= q):
                    failed = t
                    break
        if failed is None:
            for t in order:
                d = 3 * len(cells[t]) // 100
                thresholds[t] = learn(t, lambda x, q=thresholds[t], d=d: max(q, x - d))
        paid += sum(depths)
        if i:
            rows.append((paid, tuple(thresholds), tuple(depths), failed))
            paid = 0
    return tuple(rows)


def completions():
    # Log task 2, then 0, then 1. The first rejection hides two tasks.
    # A promotion raises two thresholds. The next rejection hides one task.
    for bits in product((0, 1), repeat=8):
        yield [
            ((1, 0), (1, 1, 0), (1,)),
            (bits[:2], bits[2:5], (0,)),
            ((1, 1), (1, 1, 1), (1,)),
            ((1, 0), bits[5:], (1,)),
            ((1, 1), (1, 1, 0), (1,)),
        ]


class CensoredBound(unittest.TestCase):
    def test_every_completion_and_every_order_with_threshold_updates(self):
        original = (2, 0, 1)
        orders = {str(p): p for p in permutations(range(3))}
        for batch in (1, 2, 64):
            observed = simulate(next(completions()), original, batch)
            totals = {name: [] for name in orders}
            changed = {name: set() for name in orders}
            for models in completions():
                self.assertEqual(simulate(models, original, batch), observed)
                for name, order in orders.items():
                    rows = simulate(models, order, batch)
                    totals[name].append(sum(r[0] for r in rows))
                    for i, (logged, rerun) in enumerate(zip(observed, rows, strict=True)):
                        self.assertEqual(logged[1], rerun[1])
                        if logged[-1] != rerun[-1]:
                            changed[name].add(i)
            prices = {
                name: [min(costs), max(costs), len(changed[name])] for name, costs in totals.items()
            }
            all_bills = sorted((prices[name][1], p) for name, p in orders.items())
            preserving = [(cost, p) for cost, p in all_bills if not changed[str(p)]]
            expected = dict(
                robust=list(all_bills[0][1]),
                preserve=list(preserving[0][1]),
                best=all_bills[0][0],
                kept=preserving[0][0],
                tied=sum(cost == all_bills[0][0] for cost, _ in all_bills),
                preserving=len(preserving),
                prices=prices,
            )
            report = verify_prices((2, 3, 1), original, iter(observed), orders, batch)
            self.assertEqual(report, expected)
            self.assertEqual(json.loads(json.dumps(report)), expected)

    def test_preserving_the_first_failure_can_cost_more(self):
        # After a failure on 0 the unseen task 1 could also fail. Two other
        # offers are known to pass on 0 then fail on 1.
        rows = [
            (3, (1, 1), (1, 0), 0),
            (2, (1, 1), (1, 1), 1),
            (2, (1, 1), (1, 1), 1),
        ]
        names = {"logged": [0, 1], "proposed": [1, 0]}
        report = verify_prices((1, 1), (0, 1), rows, names)
        self.assertEqual(
            report,
            dict(
                robust=[1, 0],
                preserve=[0, 1],
                best=6,
                kept=7,
                tied=1,
                preserving=1,
                prices={"logged": [7, 7, 0], "proposed": [5, 6, 1]},
            ),
        )

    def test_cheapest_can_pass_then_fail_and_zero_threshold_is_free(self):
        row = (13, (2, 1, 3, 0), (2, 0, 0, 0), 0)
        orders = {"early": (3, 1, 2, 0), "free": (3, 0, 1, 2)}
        report = verify_prices((2, 5, 3, 1), range(4), [row], orders, batch=2)
        # Eleven initial answers are fixed. Failing on 1 costs five. Passing
        # there in two and failing on 2 in two is cheaper. Both can also pass
        # only in their short final batches, revealing 5+3+2 answers.
        self.assertEqual(report["prices"], {"early": [15, 21, 1], "free": [13, 13, 0]})
        self.assertEqual((report["tied"], report["preserving"]), (8, 8))

    def test_every_permutation_can_tie_while_only_one_preserves(self):
        logged = tuple(reversed(range(8)))
        unit = (1,) * 8
        one_run = [
            (i + 1 + (8 if not i else 0), unit, tuple(int(t >= f) for t in range(8)), f)
            for i, f in enumerate(logged)
        ]
        report = verify_prices(unit, logged, one_run * 50, {"reverse": range(8)})
        # Every task is the sole known failure once per run. In the worst
        # completion each position is paid once as the final visit.
        self.assertEqual(report["robust"], list(range(8)))
        self.assertEqual(report["preserve"], list(logged))
        self.assertEqual((report["tied"], report["preserving"]), (factorial(8), 1))
        self.assertEqual(report["prices"]["reverse"], [50 * 16, 50 * 44, 50 * 7])
        self.assertEqual((report["best"], report["kept"]), (50 * 44, 50 * 44))

    def test_approvals_use_their_full_bills_and_original_indices_break_ties(self):
        rows = [(12, (0, 2, 1), (3, 2, 1), None), (6, (2, 2, 1), (3, 2, 1), None)]
        report = verify_prices([3, 2, 1], [2, 0, 1], rows, {"trial": [2, 1, 0]})
        self.assertEqual(report["robust"], [0, 1, 2])
        self.assertEqual(report["preserve"], [0, 1, 2])
        self.assertEqual((report["tied"], report["preserving"]), (6, 6))
        self.assertEqual(report["prices"], {"trial": [18, 18, 0]})

    def test_reject_malformed_orders_and_impossible_logs(self):
        for sizes in ([], [1] * 9, [True], [0]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                verify_prices(sizes, range(len(sizes)), [], {})
        for order in ([0], [0, 0], [0, 2], [False, 1], None):
            with self.subTest(order=order), self.assertRaises(ValueError):
                verify_prices([2, 2], order, [], {})
            with self.assertRaises(ValueError):
                verify_prices([2, 2], [1, 0], [], {"invalid": order})
        q = (1, 1)
        for bad in (
            (2, q, (2,), 0),
            (2, (0, 1), (2, 0), 0),
            (2, (3, 1), (2, 0), 0),
            (2, q, (2, 0), False),
            (2, q, (2, 0), 2),
            (1, q, (2, 0), 0),
            (2, q, (1, 0), 0),
            (2, q, (0, 2), 1),
            (4, q, (2, 2), 0),
        ):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                verify_prices([2, 2], [0, 1], [bad], {})
        for batch in (0, True, 65, 1.5):
            with self.assertRaises(ValueError):
                verify_prices([1], [0], [], {}, batch)
