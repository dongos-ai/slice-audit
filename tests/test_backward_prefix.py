"""Check backward prices directly against possible completions of unread bits."""

from itertools import product
import unittest

from scripts.backward_prefix import minimum


def matches(rows, events):
    peak = sum(rows[0])
    for row, event in zip(rows[1:], events[1:], strict=True):
        if event == "skip":
            continue
        score = sum(row)
        passes = 100 * (peak - score) <= 3 * len(row)
        if passes != (event in ("ship", "clear")):
            return False
        if event == "ship":
            peak = max(peak, score)
    return True


def brute(rows, events, batch):
    """Visit certificates by cost and enumerate every Boolean tail literally."""
    n = len(rows[0])
    depths = [*range(0, n, batch), n]
    for ks in sorted(product(depths, repeat=len(rows)), key=sum):
        options = [
            [row[:k] + bytes(tail) for tail in product(range(2), repeat=n - k)]
            for k, row in zip(ks, rows, strict=True)
        ]
        if all(matches(table, events) for table in product(*options)):
            return sum(ks)
    raise AssertionError("full observations must suffice")


class BackwardPrice(unittest.TestCase):
    def test_every_two_item_three_model_table_and_consistent_event_sequence(self):
        models = [bytes(bits) for bits in product(range(2), repeat=2)]
        labels = ("ship", "clear", "fail", "skip")
        seen = set()
        for rows in product(models, repeat=3):
            for pair in product(labels, repeat=2):
                events = ("initial", *pair)
                if not matches(rows, events):
                    continue
                seen.add(pair)
                for batch in (1, 64):
                    self.assertEqual(
                        minimum(rows, events, batch), brute(rows, events, batch),
                        (rows, events, batch),
                    )
        self.assertEqual(seen, set(product(labels, repeat=2)))

    def test_short_last_batch_and_pending_demands_across_promotions(self):
        # The cases include promotions above the peak and ties at the peak.
        for tokens, suffix in (
            (("100", "101", "001", "110"), ("ship", "fail", "clear")),
            (("110", "011", "111", "001"), ("ship", "ship", "fail")),
            (("001", "111", "010", "000"), ("clear", "ship", "fail")),
            (("101", "001", "011", "100"), ("fail", "ship", "fail")),
        ):
            rows = [bytes(map(int, word)) for word in tokens]
            events = ["initial", *suffix]
            self.assertTrue(matches(rows, events))
            self.assertEqual(minimum(rows, events, 2), brute(rows, events, 2))

    def test_a_nonrecord_can_be_the_cheapest_witness(self):
        # With tolerance one, B's two early hits clear against A's 31
        # misses. B can then witness the failure of C after all 34 misses.
        # Forcing A to witness instead costs two additional bits overall.
        rows = [bytes(31) + b"\1\1\1", b"\1\1" + bytes(32), bytes(34)]
        self.assertEqual(minimum(rows, ["initial", "ship", "fail"], 1), 31 + 2 + 34)
        self.assertEqual(minimum(rows, ["initial", "clear", "fail"], 1), 69)

    def test_tie_at_tolerance_and_no_required_future(self):
        rows = [bytes([1]) * 100, bytes([1]) * 97 + bytes(3)]
        self.assertEqual(minimum(rows, ["initial", "ship"], 1), 97)
        self.assertEqual(minimum(rows, ["initial", "clear"], 64), 100)
        self.assertEqual(minimum(rows, ["initial", "skip"], 1), 0)
        self.assertEqual(minimum(rows[:1], ["initial"], 64), 0)
        with self.assertRaises(ValueError):
            minimum(rows, ["initial", "fail"], 1)

    def test_shared_failure_witness_and_zero_threshold(self):
        # A single paid initial prefix witnesses all three failures.
        # At single-item granularity, extending the initial witness by one
        # saves one miss on every failure. A batch of 64 already suffices.
        rows = [bytes([1]) * 100] + [bytes(100)] * 3
        events = ["initial", "fail", "fail", "fail"]
        self.assertEqual(minimum(rows, events, 1), 100 + 3 * 4)
        self.assertEqual(minimum(rows, events, 64), 4 * 64)
        # All zeros. The first two prefixes must rule out any hurdle
        # above zero. No bit of the last model is required.
        self.assertEqual(minimum(rows[1:], ["initial", "ship", "ship"], 1), 2 * 97)

    def test_full_width_closed_form(self):
        # Every passing row faces a perfect initial peak. At unit cost
        # complete the first promotion once to witness all 17 failures.
        n = 3270
        perfect, miss = bytes([1]) * n, bytes(n)
        rows = [perfect] + [perfect, miss, perfect] * 17
        events = ["initial"] + ["ship", "fail", "clear"] * 17
        self.assertEqual(minimum(rows, events, 1), n + 33 * 3172 + 17 * 99)
        # At 64 per batch, 3,264 hits plus 128 misses already exceed
        # 3,270+98. The final six items buy no further reduction.
        # Just 3,200 hits would instead require 192 misses per failure.
        self.assertEqual(minimum(rows, events, 64), 3264 + 33 * 3200 + 17 * 128)

    def test_invalid_inputs_and_inconsistent_census(self):
        for rows, events in (
            ([], []),
            ([b""], ["initial"]),
            ([b"\2"], ["initial"]),
            ([b"\1", b""], ["initial", "skip"]),
            ([b"\1", b"\1"], ["initial"]),
            ([b"\1"], ["ship"]),
            ([b"\1", b"\1"], ["initial", "initial"]),
            ([b"\1", b"\1"], ["initial", "unknown"]),
            ([b"\1", b"\0"], ["initial", "ship"]),
            ([b"\1", b"\0"], ["initial", "clear"]),
            ([b"\0", b"\1", b"\0"], ["initial", "clear", "fail"]),
        ):
            with self.subTest(rows=rows, events=events), self.assertRaises(ValueError):
                minimum(rows, events, 1)
        for batch in (0, -1, True, 1.0):
            with self.assertRaises(ValueError):
                minimum([b"\1"], ["initial"], batch)


if __name__ == "__main__":
    unittest.main()
