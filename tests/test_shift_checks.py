"""Constructed histories with multiple simultaneous failures and unequal bills."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from scripts.censored_bound import verify_prices
from scripts.shift_checks import analyze


ORDERS = dict(
    large=[0, 1, 2, 3],
    small=[3, 2, 1, 0],
    robust=[0, 2, 1, 3],
    preserve=[0, 1, 3, 2],
    trained=[0, 2, 3, 1],
)


class ShiftChecks(unittest.TestCase):
    def setUp(self):
        # Each task fits in one batch. The initial models cost 10 each.
        # Actual failure sets in order are {0,3}, {1,2}, {}, {1,3}, {2}, {3}.
        self.sizes = (1, 2, 3, 4)
        q = [1] * 4
        self.log = [
            [11, q, [1, 0, 0, 0], 0],
            [3, q, [1, 2, 0, 0], 1],
            [10, q, [1, 2, 3, 4], None],
            [13, q, [1, 2, 0, 0], 1],
            [6, q, [1, 2, 3, 0], 2],
            [10, q, [1, 2, 3, 4], 3],
        ]
        self.details = dict(
            large=[[(11, 0), (3, 1), (10, None)], [(13, 1), (6, 2), (10, 3)]],
            small=[[(14, 3), (7, 2), (10, None)], [(14, 3), (7, 2), (4, 3)]],
            robust=[[(11, 0), (4, 2), (10, None)], [(16, 1), (4, 2), (10, 3)]],
            preserve=[[(11, 0), (3, 1), (10, None)], [(13, 1), (10, 2), (7, 3)]],
            trained=[[(11, 0), (4, 2), (10, None)], [(18, 3), (4, 2), (8, 3)]],
        )

    def test_pooled_envelope_once_and_attribution_by_reference(self):
        with patch("scripts.shift_checks.verify_prices", wraps=verify_prices) as check:
            r = analyze(ORDERS, self.details, self.log, self.sizes)
            check.assert_called_once_with(self.sizes, ORDERS["large"], self.log, ORDERS)
        self.assertEqual(json.loads(json.dumps(r)), r)
        self.assertEqual(
            [r[k] for k in ("runs", "offers", "promotions", "rejections")], [2, 6, 1, 5]
        )
        self.assertEqual(r["prices"]["large"], [53, 53, 0])
        self.assertEqual(r["prices"]["robust"], [53, 57, 2])
        self.assertEqual(r["paid"]["robust"], 55)
        self.assertEqual(r["changed"], dict(large=0, small=3, robust=1, preserve=0, trained=2))
        self.assertEqual(r["delta"]["small"], [-1, -2, 1, 2])
        a, b = r["large_to_robust"], r["robust_to_trained"]
        self.assertEqual((a["prefix"], a["inside"], a["beyond"], a["saved"]), ([0], 1, 4, -2))
        self.assertEqual(a["by_task"][1], dict(rejections=2, saved=-4, changed=1))
        self.assertEqual(a["by_task"][2], dict(rejections=1, saved=2, changed=0))
        self.assertEqual((b["prefix"], b["inside"], b["beyond"], b["changed"]), ([0, 2], 3, 2, 1))
        self.assertEqual([row["saved"] for row in b["by_task"]], [0, -2, 0, 2])
        self.assertEqual(b["saved"], 0)

    def test_no_rejections(self):
        details = {k: [[(20, None)]] for k in ORDERS}
        result = analyze(ORDERS, details, [[20, [1] * 4, self.sizes, None]], self.sizes)
        self.assertEqual(result["robust_to_trained"]["beyond"], 0)
        self.assertTrue(all(value == [20, 20, 0] for value in result["prices"].values()))

    def test_same_hidden_prefix_cannot_have_two_prices(self):
        # The logger misses on task 1. Either 64 or 65 questions could
        # prove a task-2 failure given its hurdle 2. Both orders reach it
        # immediately after 0, so individually valid charges must agree.
        sizes = (1, 2, 65, 4)
        log = [[75, [1, 1, 2, 1], [1, 2, 0, 0], 1]]
        details = dict(
            large=[[(75, 1)]],
            small=[[(76, 3)]],
            robust=[[(137, 2)]],
            trained=[[(137, 2)]],
            preserve=[[(75, 1)]],
        )
        analyze(ORDERS, details, log, sizes)
        details["trained"][0][0] = (138, 2)
        with self.assertRaisesRegex(ValueError, "shared prefix"):
            analyze(ORDERS, details, log, sizes)

    def test_bad_alignment_and_impossible_offers(self):
        for method, index, receipt in (
            ("large", 1, (4, 1)),
            ("small", 1, (7, None)),
            ("trained", 1, (4, True)),
            ("robust", 2, (11, None)),
            ("small", 1, (7, 0)),
        ):
            bad = deepcopy(self.details)
            bad[method][0][index] = receipt
            with self.subTest(receipt=receipt), self.assertRaises(ValueError):
                analyze(ORDERS, bad, self.log, self.sizes)
        bad = deepcopy(self.details)
        bad["small"][0][1] = (8, 2)
        bad["small"][1][1] = (6, 2)
        with self.assertRaisesRegex(ValueError, "impossible charge"):
            analyze(ORDERS, bad, self.log, self.sizes)
        bad = deepcopy(self.details)
        bad["small"][1].insert(0, bad["small"][0].pop())
        with self.assertRaises(ValueError):
            analyze(ORDERS, bad, self.log, self.sizes)
        for rows in (self.log[:-1], self.log + self.log[:1]):
            with self.assertRaises(ValueError):
                analyze(ORDERS, self.details, rows, self.sizes)

    def test_reject_inconsistent_reference_envelope(self):
        for envelope in ([53, 54, 2], [53, 57, 0]):
            checks = verify_prices(self.sizes, ORDERS["large"], self.log, ORDERS)
            checks["prices"]["robust"] = envelope
            with patch("scripts.shift_checks.verify_prices", return_value=checks):
                with self.assertRaisesRegex(ValueError, "envelope"):
                    analyze(ORDERS, self.details, self.log, self.sizes)
