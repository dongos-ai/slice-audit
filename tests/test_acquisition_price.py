"""Can a cheaper prefix already identify every reordered bill?"""

from itertools import product
from unittest import TestCase

from scripts.acquisition_price import price


def transcript(name, offers):
    return dict(name=name, models=[str(i + 1) for i in range(1 + len(offers))], offers=offers)


def reordered(bits, q, batch):
    """Hidden task first, followed by a known one-answer failure."""
    for bought in range(batch, len(bits) + batch, batch):
        prefix = bits[:bought]
        outcomes = {
            sum(prefix) + sum(tail) >= q for tail in product((0, 1), repeat=len(bits) - len(prefix))
        }
        if len(outcomes) == 1:
            return len(prefix) + int(outcomes.pop())
    raise AssertionError("full prefix not decisive")


class AcquisitionPrice(TestCase):
    def test_minimal_extra_depth_for_every_hidden_answer_vector(self):
        # With only two tasks, the observed bill and one other order are
        # the complete price table. Ask directly which prefixes identify it.
        for n in range(1, 6):
            for q in range(1, n + 1):
                initial = bytes([1] * (1 + q) + [0] * (n - q))
                log = transcript("one", [[n + 2, [1, q], [1, 0], 0]])
                for batch in (1, 2, 3):
                    bills = {
                        bytes(bits): reordered(bits, q, batch) for bits in product((0, 1), repeat=n)
                    }
                    depths = [*range(0, n, batch), n]
                    required = [
                        min(
                            d
                            for d in depths
                            if len({bill for x, bill in bills.items() if x[:d] == bits[:d]}) == 1
                        )
                        for bits in bills
                    ]
                    for bits, depth in zip(bills, required, strict=True):
                        runs = [("one", [1, 2], [initial, bytes(1) + bits])]
                        stats = price((1, n), (0, 1), runs, [log], batch)
                        self.assertEqual(stats["actual"], depth)
                        self.assertEqual(stats["cheapest"], min(required))
                        self.assertEqual(stats["worst"], max(required))

    def test_logging_order_changes_only_the_split_between_paid_and_retrieved(self):
        sizes = (1, 3, 2, 1)
        hits = [bytes([1, 1, 1, 0, 1, 1, 0]), bytes([0, 0, 1, 0, 1, 1, 1]), bytes([1] * 7)]
        runs = [("t", [1, 2, 3], hits)]
        promote = [7, sizes, sizes, None]
        left = transcript("t", [[8, [1, 2, 2, 0], [1, 0, 0, 0], 0], promote])
        right = transcript("t", [[12, [1, 2, 2, 0], [0, 3, 2, 0], 1], promote])
        a = price(sizes, (0, 1, 2, 3), runs, [left], 2)
        b = price(sizes, (3, 2, 1, 0), runs, [right], 2)
        self.assertEqual((a["skipped"], a["free"], a["hidden_fails"]), (2, 1, 1))
        self.assertEqual((a["seen"], a["actual"], a["retrieved"], a["census"]), (15, 5, 20, 21))
        self.assertEqual((b["seen"], b["actual"], b["retrieved"]), (19, 1, 20))
        right["offers"][0][1][1] = 1
        with self.assertRaisesRegex(ValueError, "altered log"):
            price(sizes, (3, 2, 1, 0), runs, [right], 2)

    def test_clipped_threshold_and_truncated_last_batch(self):
        # The clipped hurdle is 20, two fewer than the initial hit count.
        initial = bytes([1] * 23 + [0] * 45)
        row = bytes(48) + bytes([1] * 20)
        log = transcript("n", [[69, [1, 20], [1, 0], 0]])
        result = price((1, 67), (0, 1), [("n", [1, 2], [initial, row])], [log], 4)
        self.assertEqual((result["cheapest"], result["actual"], result["worst"]), (20, 67, 67))
        self.assertEqual(result["hidden_fails"], 0)

    def test_model_identity_uses_checkpoint_and_run_not_answer_equality(self):
        hits = [bytes([1, 1]), bytes(2)]
        logs = [transcript(name, [[3, [1, 1], [1, 0], 0]]) for name in ("a", "b")]
        runs = [(name, [1, 2], hits) for name in ("a", "b")]
        stats = price((1, 1), (0, 1), runs, logs)
        self.assertEqual((stats["repeated_vectors"], stats["actual"]), (2, 2))
        for invalid in ([runs[0], runs[0]], [("a", [1, 1], hits)]):
            with self.assertRaises(ValueError):
                price((1, 1), (0, 1), invalid, logs)
