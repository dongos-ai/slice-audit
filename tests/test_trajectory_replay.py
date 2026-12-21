"""Differential tests of the offline, standard-library trajectory reconstruction."""

import csv
from fractions import Fraction
import gzip
from itertools import islice
import unittest
import zlib

import numpy as np

from scripts.scale_schedule import Stratum
from scripts.trajectory_replay import allocation, expand, profile, shuffle, trials
from src.race import Cell, next_chunk, race
from src.releases import target_sets
import verify_trajectories as verify


class TrajectoryReplay(unittest.TestCase):
    def test_padding_can_share_words_but_not_the_shuffle(self):
        for seed in (0, 7, 2**32 - 1):
            for g in (0, 7):
                a = list(islice(verify.pcg_words(seed, g), 100))
                b = list(islice(verify.pcg_words(seed, g, 0), 100))
                self.assertEqual(a, b)
                self.assertEqual(
                    a,
                    np.random.default_rng([seed, g, 0])
                    .integers(1 << 32, size=100, dtype=np.uint32)
                    .tolist(),
                )
        seed = 2**112 + 5
        self.assertNotEqual(
            list(islice(verify.pcg_words(seed, 1), 10)),
            list(islice(verify.pcg_words(seed, 1, 0), 10)),
        )

    def compare_reads(self, sizes, before, after, method):
        """Use increasing priorities to expose every paid ID in its original order."""
        rule = target_sets(sizes, np.frombuffer(before, dtype=bool))
        now = np.frombuffer(after, dtype=bool)
        batches = []

        def ask(ids):
            batches.append(ids.tolist())
            return ~now[ids]

        result = race(
            rule.groups,
            np.zeros(len(before)),
            ask,
            None,
            _priorities=np.arange(len(before)),
            **rule.args(method),
        )
        orders = [g.tolist() for g in rule.groups]
        splits = [([q for q in g if before[q]], [q for q in g if not before[q]]) for g in orders]
        reads = []

        class Candidate:
            def __getitem__(self, q):
                reads.append(q)
                return after[q]

        observed = profile(orders, splits, before, Candidate(), method)
        self.assertEqual(reads, [q for batch in batches for q in batch])
        self.assertEqual(
            observed, (result.calls, result.rounds, result.outcome, result.reason, result.group)
        )
        return batches

    def test_only_paid_pilot_reads_including_cross_cell_routing(self):
        # In the all-wrong case every policy blocks at its first round. The
        # 64th reference hit falls beyond the uniform pilot and stays hidden.
        before = bytes(i % 3 != 0 for i in range(256))
        for method in ("uniform", "paired", "pooled", "routed"):
            for after in (bytes(256), before):
                with self.subTest(method=method, unchanged=after == before):
                    paid = self.compare_reads((128, 128), before, after, method)
                    if not any(after):
                        self.assertEqual(len(paid), 1)

    def test_focus_rounds_one_ulp_below_exact_boundary(self):
        # A=(193,64,15), B=(307,64,59). Exact arithmetic would focus on
        # task zero alone. The archived scheduler requests both third batches.
        self.assertEqual(Fraction(193 * 15 - 307 * 5, 68 * 16), Fraction(5, 4))
        self.assertLess((193 * 15 / 68 - 307 * 5 / 68) / 16, 1.25)
        before = (b"\1" * 193 + bytes(307)) * 2
        after = b"".join(bytes(x) + b"\1" * (193 - x + 5) + bytes(302) for x in (15, 14))
        batches = self.compare_reads((500, 500), before, after, "paired")
        self.assertEqual(len(batches[2]), 128)

    def test_cell_priority_preserves_rounded_and_exact_ties(self):
        # Complementary error counts have equal rational priority. In binary64
        # the estimated variances can differ through the subtraction 1-p.
        for x, y, expected in ((64, 0, 1), (12, 12, 0)):
            cells = [Stratum(range(250), 64, value) for value in (x, y)]
            self.assertEqual(cells[0].priority(), cells[1].priority())
            historical = [Cell(np.arange(250), 64, value) for value in (x, y)]
            self.assertEqual(next_chunk(historical, 64), (expected, 64))
            self.assertEqual(max(range(2), key=lambda i: allocation(cells[i])), expected)

    def test_independent_cells_and_singletons(self):
        for seed in (0, 27, 2**32 - 1):
            for g in (0, 1, 7):
                for j in (None, 0, 1):
                    for n in (1, 19, 500):
                        entropy = [seed, g] if j is None else [seed, g, j]
                        x = np.random.default_rng(entropy).permutation(n).tolist()
                        self.assertEqual(x, shuffle(verify.pcg_words(seed, g, j), range(n)))
        for cell in (-1, 2):
            with self.assertRaises(ValueError):
                next(verify.pcg_words(14, 0, cell))

    def test_reference_failure_and_no_change(self):
        for sizes in ((95,), (67, 79), (500, 643, 538, 1267), (2304, 1193)):
            n = sum(sizes)
            rng = np.random.default_rng(345)
            prior = rng.random(n) > 0.34
            for k, rate in enumerate((0, 0.04, 0.119, 0.18, 0.30, 1)):
                after = prior ^ (rng.random(n) < rate)
                with self.subTest(sizes=sizes, rate=rate):
                    self.assert_replays(sizes, prior, after, seed=16456 + k)

    def test_uneven_pilot_and_empty_cells(self):
        sizes = (511, 600, 610)
        prior = np.ones(sum(sizes), dtype=bool)
        prior[24:511] = False
        after = prior.copy()
        after[::19] ^= True
        self.assert_replays(sizes, prior, after, seed=17)

    def assert_replays(self, sizes, prior, after, seed):
        reconstructed = trials(sizes, prior.tobytes(), after.tobytes(), seed, verify.pcg_words)
        rule = target_sets(sizes, prior)
        self.assertEqual(tuple(reconstructed), verify.METHODS)
        for method, value in reconstructed.items():
            actual = rule.run(method, lambda ids: ~after[ids], seed)
            self.assertEqual(
                value,
                (actual.calls, actual.rounds, actual.outcome, actual.reason, actual.group),
                method,
            )

    def test_one_real_draw_for_all_five_methods(self):
        name = "dclm-baseline-1B-2"
        root = verify.ROOT / "results"
        path = root / "checkpoints" / (name + ".npz")
        _, frames = verify.panel(path, verify.SCHEDULE["1B", 2])
        sizes = tuple(verify.TASKS.values())
        prior, current = (expand(row, sizes) for row in frames[:2])
        seed = zlib.crc32(f"{verify.SEED}/{name}/0/1/0".encode())
        actual = trials(sizes, prior, current, seed, verify.pcg_words)
        with gzip.open(
            root / "trajectory" / (name + ".csv.gz"), "rt", encoding="utf8", newline=""
        ) as f:
            ledger = list(islice(csv.DictReader(f), 0, verify.REPS * 5, verify.REPS))
        self.assertEqual([r["method"] for r in ledger], list(verify.METHODS))
        for r in ledger:
            self.assertEqual(r["seed"], str(seed))
            self.assertEqual(
                actual[r["method"]],
                (
                    int(r["calls"]),
                    int(r["rounds"]),
                    r["outcome"],
                    r["reason"],
                    int(r["task"]),
                ),
            )


if __name__ == "__main__":
    unittest.main()
