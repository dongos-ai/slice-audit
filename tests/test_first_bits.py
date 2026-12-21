"""Compare arbitrary-bit receipts with all possible reveals and completions."""

from itertools import product
import unittest

from scripts.first_bits import solve


def consistent(n, scores, events):
    """Apply the task rule to one complete answer table, with the supplied path."""
    peak = scores[0]
    for c, event in zip(scores[1:], events[1:], strict=True):
        passes = 100 * (peak - c) <= 3 * n
        if event == "fail" and passes:
            return False
        if event in ("ship", "clear") and not passes:
            return False
        if event == "ship":
            peak = max(peak, c)
    return True


def forces(n, pairs, events):
    # Every integer between the disclosed lower and upper scores is attainable.
    completions = product(*(range(a, n - b + 1) for a, b in pairs))
    return all(consistent(n, scores, events) for scores in completions)


def brute(n, counts, events):
    options = [tuple(product(range(c + 1), range(n - c + 1))) for c in counts]
    best = n * len(counts) + 1
    for pairs in product(*options):
        cost = sum(map(sum, pairs))
        if cost < best and forces(n, pairs, events):
            best = cost
    return best


class FirstBits(unittest.TestCase):
    def receipt(self, n, counts, events, expected):
        cost, pairs = solve(n, counts, events)
        self.assertEqual(cost, expected)
        self.assertEqual(sum(map(sum, pairs)), cost)
        self.assertEqual(len(counts), len(pairs))
        accepted = []
        for i, (c, (a, b), event) in enumerate(zip(counts, pairs, events, strict=True)):
            self.assertTrue(type(a) is int and type(b) is int)
            self.assertTrue(0 <= a <= c and 0 <= b <= n - c)
            if event in ("ship", "clear"):
                self.assertTrue(all(a + pairs[j][1] >= n - 3 * n // 100 for j in accepted))
            if event == "fail":
                self.assertTrue(any(b + pairs[j][0] > n + 3 * n // 100 for j in accepted))
            if event == "skip":
                self.assertEqual((a, b), (0, 0))
            if event in ("initial", "ship"):
                accepted.append(i)
        return pairs

    def test_exhaustive_reveals_and_completions(self):
        for n, length in ((1, 4), (2, 3), (3, 3)):
            for counts in product(range(n + 1), repeat=length):
                for tail in product(("ship", "clear", "fail", "skip"), repeat=length - 1):
                    events = ("initial", *tail)
                    with self.subTest(n=n, counts=counts, events=events):
                        if not consistent(n, counts, events):
                            with self.assertRaises(ValueError):
                                solve(n, counts, events)
                            continue
                        pairs = self.receipt(n, counts, events, brute(n, counts, events))
                        self.assertTrue(forces(n, pairs, events))

    def test_first_failure_adds_a_clearance_on_an_earlier_task(self):
        scores = [90, 93, 87, 97]
        events = ["initial", "ship", "fail", "clear"]
        self.receipt(100, scores, events, 205)
        self.receipt(100, scores, events[:-1] + ["skip"], 108)
        self.assertEqual(solve(100, scores, events), solve(100, tuple(scores), tuple(events)))

    def test_below_peak_can_be_the_cheapest_witness(self):
        pairs = self.receipt(100, [90, 89, 85], ["initial", "ship", "fail"], 112)
        self.assertEqual(pairs, [(0, 8), (89, 0), (0, 15)])

    def test_open_once_reuse_and_tight_later_hurdle(self):
        events = ["initial", "ship", "fail", "fail", "ship"]
        pairs = self.receipt(100, [90, 93, 89, 89, 90], events, 219)
        self.assertEqual(pairs[1], (93, 7))
        self.assertEqual(pairs[2:4], [(0, 11), (0, 11)])
        self.receipt(100, [90, 87, 87], ["initial", "clear", "clear"], 184)

    def test_rejected_models_never_become_witnesses(self):
        for event in ("skip", "clear"):
            with self.assertRaises(ValueError):
                solve(100, [90, 99, 95], ["initial", event, "fail"])
        # A later accepted high cannot witness an earlier failure either.
        with self.assertRaises(ValueError):
            solve(100, [90, 87, 99], ["initial", "fail", "ship"])
        self.receipt(100, [90, 99, 80], ["initial", "clear", "fail"], 201)

    def test_floor_clipping_and_large_integer_grid(self):
        self.receipt(34, [1, 0], ["initial", "ship"], 33)
        self.receipt(33, [1, 0], ["initial", "fail"], 34)
        self.receipt(34, [0, 34, 0], ["initial", "skip", "skip"], 0)
        self.receipt(100, [79], ["initial"], 0)
        n = 10**18 + 9
        d = 3 * n // 100
        self.receipt(n, [n, n - d, 0], ["initial", "ship", "fail"], n + d + 1)

    def test_malformed_inputs(self):
        for args in (
            (False, [0], ["initial"]), (0, [0], ["initial"]), (1, [], []),
            (1, [0], []), (1, [0], ["ship"]), (1, [1, 1], ["initial", "initial"]),
            (1, [1, 1], ["initial", "block"]), (1, [1, False], ["initial", "skip"]),
            (2, [1.0], ["initial"]), (2, [-1], ["initial"]), (2, [3], ["initial"]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                solve(*args)


if __name__ == "__main__":
    unittest.main()
