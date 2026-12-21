"""Tiny independent price tables, queried prefixes and forged transcripts."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import learn_certificate as cert
from verify_censored import recover


def digest(records):
    lines = [json.dumps(row, separators=(",", ":")) + "\n" for row in records]
    return sha256("".join(lines).encode("utf8")).hexdigest()


def cheapest(row, order):
    """Try each possible blocker after paying for all preceding passes."""
    return min(row[t][1] + sum(row[prior][0] for prior in order[:j]) for j, t in enumerate(order))


class LearnCertificate(TestCase):
    def test_necessary_evidence_is_only_the_winner_prefix(self):
        sizes = (2, 2, 2)
        initial = bytes([1] * 6)
        x = bytes([0, 0, 1, 1, 0, 0])
        y = bytes([1, 1, 1, 1, 1, 1])
        log = {"runs": [{"offers": recover([initial, x, y], (0, 1, 2), sizes)}]}
        runs = cert.costs(sizes, [[initial, x, y]])._runs
        self.assertEqual(cert.necessary(log, runs, (0, 1, 2)), (0, 0))
        self.assertEqual(cert.necessary(log, runs, (2, 1, 0)), (1, 2))
        self.assertEqual(cert.necessary(log, runs, (1, 2, 0)), (2, 4))

    def test_every_lower_price_before_and_after_incremental_changes(self):
        rng = Random(714)
        for k in range(1, 7):
            sizes = tuple(range(2, k + 2))
            inf = sum(sizes) + 1
            table = cert._Lower(sizes, 9)
            orders = list(permutations(range(k)))
            rows = []
            for _ in range(8):
                blocker = rng.randrange(k)
                row = []
                for i, n in enumerate(sizes):
                    d = rng.randint(1, n)
                    if i == blocker:
                        row.append((inf, d))
                    else:
                        row.append(rng.choice([(0, inf), (inf, d), (d, inf), (d, n - d + 1)]))
                rows.append(tuple(row))
            rows.append(rows[0])
            previous = Counter()
            while rows:
                update = Counter(rows)
                update.subtract(previous)
                decision = table.update(update)
                bills = [9 + sum(cheapest(row, order) for row in rows) for order in orders]
                self.assertEqual(decision, (orders[bills.index(min(bills))], min(bills)))
                value = 0
                for change, expected in zip(table.changes[:-1], bills, strict=True):
                    value += change
                    self.assertEqual(value, expected)
                previous = Counter(rows)
                rows.pop()

    def test_positive_acquisition_can_be_the_final_round(self):
        # Both plans have lower price four. Trying task 0 first reveals
        # one miss, immediately tying the known first failure on task 1.
        run = dict(name="r", models=["1", "2"], offers=[[4, [2, 1], [0, 1], 1]])
        log = dict(sizes=[2, 1], order=[1, 0], batch=1, runs=[run])

        def ask(*args):
            self.assertEqual(args, (0, "2", 0, 1))
            return bytes(1)

        proof, stats = cert.replay(log, ask)
        self.assertEqual(proof["rounds"], [[[0, 1], 4, 4, 1]])
        self.assertEqual(proof["calls_sha256"], digest([[0, "2", 0, 1, "0"]]))
        self.assertEqual(stats, dict(cells=1, calls=1, seen=4, acquired=5))
        with self.assertRaisesRegex(ValueError, "batch response"):
            cert.replay(log, lambda *_: bytes([2]))

    def test_certifying_an_order_can_cost_less_than_resolving_its_cells(self):
        # On 64 unseen misses A would fail for 64, tying B. A wins ties.
        # After one purchased all-hit batch, no completion can still tie
        # because A needs 64 misses or 2,037 hits and B always costs 64.
        # The stipulated learner keeps paying until A actually passes.
        run = dict(name="r", models=["1", "2"], offers=[[2228, [2037, 1], [0, 64], 1]])
        log = dict(sizes=[2100, 64], order=[1, 0], batch=64, runs=[run])
        result, stats = cert.replay(log, lambda *args: bytes([1] * args[-1]))
        self.assertEqual(result["rounds"], [[[0, 1], 2228, 4276, 2048], [[1, 0], 2228, 2228, 0]])
        self.assertEqual(stats["calls"], 32)
        tie, _ = cert.replay(log, lambda *args: bytes(args[-1]))
        self.assertEqual(tie["order"], [0, 1])
        self.assertEqual(tie["extra"], 64)

    def test_call_order_zero_hurdle_partial_batch_and_final_cached_round(self):
        runs = []
        calls = []
        for index in range(2):
            offers = [[paid, [0, 3, 2, 1], [0, 0, 0, 2], 3] for paid in (10, 2)]
            runs.append(dict(name=str(index), models=["1", "2", "3"], offers=offers))
            for model in ("2", "3"):
                calls.extend(
                    [
                        [index, model, 1, 2, "11"],
                        [index, model, 3, 1, "1"],
                        [index, model, 4, 2, "00"],
                    ]
                )
        log = dict(sizes=[1, 3, 2, 2], order=[3, 2, 1, 0], batch=2, runs=runs)
        remaining = iter(calls)

        def ask(*args):
            *expected, bits = next(remaining)
            self.assertEqual(args, tuple(expected))
            return bytes(map(int, bits))

        proof, stats = cert.replay(log, ask)
        self.assertIsNone(next(remaining, None))
        self.assertEqual(proof["rounds"], [[[0, 1, 2, 3], 24, 36, 20], [[0, 2, 1, 3], 24, 24, 0]])
        self.assertEqual(proof["calls_sha256"], digest(calls))
        self.assertEqual(stats, dict(cells=8, calls=12, seen=24, acquired=44))

    def test_archive_round_trip_and_forged_learning_proofs(self):
        # Task 0 passes, task 1 fails. Either task alone costs two. The
        # large logger never sees the pass, so optimism tries it first.
        sizes = (2, 2)
        bits = [bytes([1] * 4), bytes([1, 1, 0, 0])]
        data = [("r", "", "", (1, 2), bits, None)]
        with (
            TemporaryDirectory() as tmp,
            patch.object(cert, "SIZES", sizes),
            patch.object(cert, "ORDER", (0, 1)),
            patch.object(cert, "history", return_value=data),
            patch.object(cert, "recover", side_effect=lambda rows, seq: recover(rows, seq, sizes)),
        ):
            folder = Path(tmp) / "new"
            folder.mkdir()
            logs = Path(tmp) / "censored"
            logs.mkdir()
            for logger in ("large", "small"):
                large = logger == "large"
                for panel in ("fit", "test"):
                    name = f"{logger}-{panel}.json"
                    offer = [6, [2, 2], [0, 2], 1] if large else [8, [2, 2], [2, 2], 1]
                    run = dict(name="r", models=["1", "2"], offers=[offer])
                    log = dict(
                        panel=panel,
                        order=[1, 0] if large else [0, 1],
                        batch=64,
                        sizes=sizes,
                        runs=[run],
                    )
                    (logs / (name + ".gz")).write_bytes(gzip.compress(json.dumps(log).encode()))
                    rounds = [[[1, 0], 6, 6, 0]]
                    if large:
                        rounds.insert(0, [[0, 1], 6, 8, 2])
                    receipt = dict(
                        panel=panel,
                        logger=logger,
                        order=[1, 0],
                        total=6,
                        extra=2 if large else 0,
                        rounds=rounds,
                        calls_sha256=digest([[0, "2", 0, 2, "11"]] if large else []),
                    )
                    (folder / name).write_text(json.dumps(receipt), encoding="ascii")
            result = cert.verify(tmp, folder=folder)
            self.assertEqual(result["large"]["fit"]["tied"], 1)
            self.assertEqual(result["small"]["test"]["calls"], 0)
            path = folder / "large-fit.json"
            original = json.loads(path.read_text(encoding="ascii"))
            for field, value in (
                ("calls_sha256", digest([])),
                ("order", [True, 0]),
                ("rounds", original["rounds"][:-1]),
                ("extra", 0),
                ("total", 8),
            ):
                path.write_text(json.dumps({**original, field: value}), encoding="ascii")
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "certificate"):
                    cert.verify(tmp, folder=folder)
            path.write_text('{"order":[0,1],"order":[1,0]}', encoding="ascii")
            with self.assertRaisesRegex(ValueError, "repeated"):
                cert.verify(tmp, folder=folder)
