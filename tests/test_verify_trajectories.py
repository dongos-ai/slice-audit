"""Read real records and mutate only in-memory copies."""

import csv
import gzip
import io
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch
import zlib

import verify_trajectories as v


class LedgerChecks(unittest.TestCase):
    def test_stream_matches_known_bounded_draws(self):
        self.assertEqual(
            list(itertools.islice(v.bounded(10, 12345), 10)), [6, 2, 7, 3, 2, 7, 6, 6, 9, 3]
        )

    def test_raw_trial_identity_reason_and_round_mutations(self):
        name = "dclm-baseline-1B-2"
        path = v.ROOT / "results" / "trajectory" / (name + ".csv.gz")
        with gzip.open(path, "rt", encoding="utf8", newline="") as f:
            rows = csv.reader(f)
            self.assertEqual(next(rows), v.HEADER)
            trial = next(rows)
        seed = str(zlib.crc32(f"615005/{name}/0/1/0".encode()))
        expected = ("next", "2500", "5000", seed, "fixed")
        tasks = [{"correct": 200}] * 8
        self.assertEqual(v.audit_record(trial, expected, tasks, [])[0], int(trial[5]))
        for i, changed in [
            (0, "anchor"),
            (1, "1250"),
            (3, "999"),
            (4, "paired"),
            (5, "1025"),
            (6, "8"),
            (7, "unknown"),
            (8, "invalid"),
            (9, "17"),
        ]:
            with self.subTest(index=i):
                bad = trial.copy()
                bad[i] = changed
                with self.assertRaises(ValueError):
                    v.audit_record(bad, expected, tasks, [])

    def test_invalid_count_witness_and_unpaid_pilot(self):
        identity = ("next", "1", "2", "3", "routed")
        tasks = [{"correct": 400}] * 8
        row = [*identity, "512", "1", "block", "count", "2"]
        with self.assertRaisesRegex(ValueError, "count witness"):
            v.audit_record(row, identity, tasks, [])
        with self.assertRaisesRegex(ValueError, "insufficient draws"):
            v.audit_record(row, identity, tasks, [2])
        row[5] = "511"
        with self.assertRaisesRegex(ValueError, "profile rounds"):
            v.audit_record(row, identity, tasks, [2])

    def test_net_loss_exactly_at_tolerance(self):
        old = [(1 << 150) - 1] * len(v.TASKS)
        key = dict(run="example", mode="next", ref=1, step=2)
        current = old.copy()
        # OpenBookQA has 500 items. A 15-item loss passes net accuracy and fails retention.
        current[4] >>= 15
        result, _, failed = v.census(key, old, current, False)
        self.assertEqual((result["truth"], result["retention"], failed), ("ship", "block", []))
        current[4] >>= 1
        self.assertEqual(v.census(key, old, current, False)[2], [4])

    def test_inconsistent_matrix_identity(self):
        p = v.ROOT / "results" / "checkpoints" / "dclm-baseline-1B-2.npz"
        spec = v.SCHEDULE["1B", 2]
        steps, matrix = v.panel(p, spec)
        self.assertEqual((steps[0], steps[-1]), (2500, 69369))
        self.assertEqual(sum(task.bit_count() for task in matrix[0]), 6895)
        with patch.object(v, "SUITE", "wrong"):
            with self.assertRaisesRegex(ValueError, "suite identity"):
                v.panel(p, spec)

    def test_chain_and_summary_mutations(self):
        sequence = [
            dict(
                run="dclm-baseline-1B-2",
                mode="next",
                ref=i,
                **{m + "_calls": cost for m in v.METHODS},
            )
            for i, cost in enumerate((1100, 2300, 3100))
        ]
        bills = {b["scenario"]: b for b in v.prices(sequence) if b["method"] == "routed"}
        self.assertEqual(bills["chain"]["total_calls"], 3 * v.N + 3100)
        self.assertEqual(bills["chain_reused"]["completion_calls"], 2 * v.N - 3400)
        self.assertEqual(bills["chain_complete"]["total_calls"], 4 * v.N)
        with self.assertRaisesRegex(ValueError, "completion_calls"):
            v.compare(bills["chain"], bills["chain"] | {"completion_calls": 0}, "chain")
        with self.assertRaisesRegex(ValueError, "extra record"):
            with patch.object(Path, "open", return_value=io.StringIO("n\n10\n11\n")):
                v.check_table(Path("example.csv"), [{"n": 10}])

    def test_ambiguous_or_missing_summary_numbers(self):
        with self.assertRaisesRegex(ValueError, "repeated report field"):
            v.unique_fields([("false_block", 0), ("false_block", 1)])
        for wrong in (False, float("nan"), 1e-14):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                v.compare(0, wrong, "false blocks")

    def test_known_missed_block_reconstructed_from_one_raw_ledger(self):
        name = "dclm-baseline-750M-14"
        folder = v.ROOT / "results"
        packed = folder / "checkpoints" / (name + ".npz")
        frames = v.panel(packed, v.SCHEDULE["750M", 14])
        misses = []
        rows = list(v.replay(name, frames, folder / "trajectory" / (name + ".csv.gz"), misses))
        self.assertEqual(len(rows), 22 + 18)
        event = next(m for m in misses if m["mode"] == "next" and m["seed"] == "994446897")
        self.assertEqual((event["ref"], event["step"], event["calls"]), (26250, 27500, 6976))
        t = event["task"]
        self.assertEqual((t["task"], t["lost"], t["recovered"]), ("openbookqa", 38, 22))
