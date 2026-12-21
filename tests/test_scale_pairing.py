"""Drive the production screening policy on small, constructed correctness patterns."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np

from scripts import scale_pairing as pairing
from scripts.scale import N, run_policy, seed
import verify_scale as check


SIZE, REP = "70m", 0
SEED = seed(SIZE, REP)


def exercise(flips):
    """Balance each pilot and suffix so a split changes the next requested IDs."""
    orders = [check.permutation(SEED, task) for task in (0, 1)]
    prior = np.zeros(N, dtype=bool)
    for order in orders:
        prior[order[::2]] = True
    current = prior.copy()
    for order, count in zip(orders, flips, strict=True):
        current[order[:count]] ^= True
    rows = []
    for method in ("uniform", "routed"):
        seen = []

        def score(ids):
            seen.extend(ids)
            return ~current[list(ids)]

        decision, reason, batches = run_policy(prior, method, SEED, score)
        if seen != [i for batch in batches for i in batch]:
            raise AssertionError("policy transcript lost an issued request")
        row = dict(
            method=method, rep=REP, seed=SEED, batches=batches, decision=decision,
            reason=reason, questions=len(seen), choices=4 * len(seen), seconds=1.0,
        )
        # Cross-check the real NumPy policy against the independent stdlib order.
        check.sequential(row, prior.tobytes(), current.tobytes())
        rows.append(row)
    return (*rows, prior.tobytes(), current.tobytes())


class Routing(unittest.TestCase):
    def test_seven_flips_route_the_other_task_and_eight_do_not(self):
        for flips, eligible in (((7, 8), "E"), ((8, 7), "C"), ((7, 7), "CE"), ((8, 8), "")):
            with self.subTest(flips=flips):
                u, r, prior, current = exercise(flips)
                pair = pairing.compare(SIZE, REP, u, r, prior, current)
                self.assertEqual(pair.flips, flips)
                self.assertEqual(pair.split, eligible)
                self.assertEqual(u["batches"][0], r["batches"][0])
                if eligible:
                    self.assertFalse(pair.same_batches)
                    self.assertGreaterEqual(pair.prefix, 128)
                else:
                    self.assertEqual(u["batches"], r["batches"])
                    self.assertEqual(pair.prefix, pair.aligned)
                    self.assertEqual(pair.both, pair.union)
                    self.assertEqual(pair.both, u["questions"])
                    self.assertEqual((pair.saved, pair.choice_saving), (0, 0))

    def test_unsplit_controls_must_agree(self):
        u, r, prior, current = exercise((8, 9))
        other = [*r["batches"][:-1], r["batches"][-1][::-1]]
        for change in ({"reason": "different"}, {"batches": other}):
            with self.assertRaisesRegex(ValueError, "unsplit"):
                pairing.compare(SIZE, REP, u, r | change, prior, current)


class Accounting(unittest.TestCase):
    """Isolate set and sequence arithmetic from seeded scheduling."""

    def setUp(self):
        self.bits = bytes(N)
        self.pilot = [*range(64), *range(1172, 1236)]

    def row(self, method, *batches):
        count = 128 + sum(map(len, batches))
        return dict(
            seed=SEED, rep=REP, method=method, batches=[self.pilot, *batches],
            questions=count, choices=4 * count, decision="ship", reason="all_clear", seconds=2.0,
        )

    def compare(self, u, r):
        return pairing.compare(SIZE, REP, u, r, self.bits, self.bits)

    def test_shared_and_distinct_ids_and_time(self):
        u = self.row("uniform", [64, 65, 66, 67, 68, 69])
        r = self.row("routed", [64, 66, 65, 67, 70])
        r["seconds"] = 1.5
        pair = self.compare(u, r)
        self.assertEqual((pair.prefix, pair.aligned), (129, 130))
        self.assertEqual((pair.both, pair.union), (132, 135))
        self.assertEqual((pair.avoided, pair.extra, pair.saved), (2, 1, 1))
        self.assertEqual((pair.choice_saving, pair.time_saving), (4, 0.25))
        reversed_work = self.compare(r | {"method": "uniform"}, u | {"method": "routed"})
        self.assertEqual((reversed_work.saved, reversed_work.choice_saving), (-1, -4))
        output = StringIO()
        with redirect_stdout(output):
            pairing.report([pair])
        self.assertIn("132/135", output.getvalue())
        self.assertIn("Cache credit is zero", output.getvalue())

    def test_equal_flat_lists_can_have_different_request_boundaries(self):
        u = self.row("uniform", [64, 65])
        r = self.row("routed", [64], [65])
        pair = self.compare(u, r)
        self.assertEqual((pair.prefix, pair.aligned, pair.both, pair.union), (130,) * 4)
        self.assertFalse(pair.same_batches)

    def test_invalid_pairings(self):
        u = self.row("uniform", [64, 65])
        r = self.row("routed", [64, 65])
        for change in (
            {"seed": SEED + 1},
            {"rep": 1},
            {"method": "uniform"},
            {"questions": 42},
            {"batches": [self.pilot[::-1], [64, 65]]},
            {"batches": [self.pilot, [64, 64]]},
            {"batches": [self.pilot, [64, -1]]},
            {"batches": [self.pilot, [64, N]]},
            {"batches": [], "questions": 0},
        ):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                self.compare(u, r | change)


if __name__ == "__main__":
    unittest.main()
