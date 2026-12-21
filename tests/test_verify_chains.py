"""Independent toy examples and in-memory record corruptions for the offline checker."""

import csv
import io
import unittest
from collections import Counter
from itertools import islice, permutations
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import verify_chains as v

DATA = Path(v.__file__).resolve().parent / "results"


class ChainChecks(unittest.TestCase):
    def test_single_word_compatibility_and_multiword_seed(self):
        # Padding [seed] and [seed,0] produces identical four-word entropy.
        self.assertEqual(
            list(islice(v.pcg_words(12345), 8)), list(islice(v.pcg_words(12345, 0), 8))
        )
        self.assertEqual(list(islice(v.bounded(10, 12345), 10)), [6, 2, 7, 3, 2, 7, 6, 6, 9, 3])
        self.assertEqual(v.permutation(*v.MISS, 0)[:7], [414, 192, 494, 1016, 547, 157, 741])
        with self.assertRaises(ValueError):
            next(v.pcg_words(1 << 128, 0))
        with self.assertRaises(ValueError):
            next(v.pcg_words(1 << 32))

    def test_threshold_uses_net_correct_answers(self):
        start = v.OFFSETS[4]  # OpenBookQA, exactly 500 items
        a, b = bytearray(v.N), bytearray(v.N)
        a[start : start + 20] = b"\1" * 20
        b[start + 20 : start + 25] = b"\1" * 5
        self.assertEqual(v.census([a, b])[0][4], v.LIMIT[4] - 1)
        b[start + 20] = 0
        self.assertEqual(v.census([a, b])[0][4], v.LIMIT[4])

    def test_window_mask_agrees_with_item_sets_and_actual_model_switches(self):
        # A saturated task needs no further purchases. Several tasks trigger
        # the same window, with one intervening window fully cached.
        previous = (64, 256, 512, 64, 500, 384, 448, 1267)
        current = (128, 384, 64, 128, 500, 448, 64, 1267)
        for old in (None, previous):
            for w in v.WINDOWS[1:]:
                resident, loads, submissions, misses = ("A" if old else None), 0, 0, 0
                for t in range(0, max(current), w):
                    ids = {
                        (g, j)
                        for g, d in enumerate(current)
                        if t < d
                        for j in range(t, min(t + w, v.SIZES[g]))
                        if old is None or j >= old[g]
                    }
                    submissions += bool(ids)
                    misses += len(ids)
                    for model in "AB" if ids else "B":
                        loads += resident != model
                        resident = model
                self.assertEqual(v.prefix(old, current, w), (misses, submissions, loads))

    def test_exact_purchases_charge_nonempty_rounds_and_replace_the_cache(self):
        orders = [list(range(130)), list(range(69))]
        depths = (130, 69)
        cache, *bill = v.purchases(orders, depths, None)
        self.assertEqual(bill, [199, 6, 6])
        self.assertEqual(v.purchases(orders, depths, cache)[1:], (0, 3, 1))

        # Two missing reference IDs in the final partial round require a
        # return visit. Put them first instead and the reference is resident.
        old = [frozenset(range(128)), frozenset(range(69))]
        self.assertEqual(v.purchases(orders, depths, old)[1:], (2, 4, 3))
        shifted = [[128, 129, *range(128)], orders[1]]
        self.assertEqual(v.purchases(shifted, depths, old)[1:], (2, 4, 1))
        # Both tasks need a first-round request. Only one needs a third.
        old = [frozenset(range(64, 128)), frozenset(range(1, 69))]
        self.assertEqual(v.purchases(orders, depths, old)[1:], (67, 5, 3))
        short, *bill = v.purchases(orders, (64, 64), cache)
        self.assertEqual(bill, [0, 1, 1])
        self.assertEqual(short, [frozenset(range(64))] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            v.purchases([[0, 0]], (2,), None)

    def test_exact_replays_both_policies_and_rejects_a_feasible_fresh_bill(self):
        # Preserve the full chain length for its risk denominator. Read only
        # three measured edges from each policy for this small regression.
        out = DATA / "chains"
        with (out / "decisions.csv").open(encoding="utf8", newline="") as stream:
            rows = list(islice(csv.DictReader(stream), 30))
        name = "dolma1.7-no-code-1B-2"
        with ZipFile(DATA / "chain_inputs" / (name + ".npz")) as archive:
            raw = v.array(archive, "hits", (28, v.N))
            steps = v.array(archive, "steps", (28,))
        hits = [raw[i : i + v.N] for i in range(0, len(raw), v.N)]
        losses = v.census(hits)
        for policy, start in (("fresh", 0), ("shared", 27)):
            replay = v.seeded_path(name, 0, policy, hits)
            old = None
            for i in range(3):
                expected = next(replay)
                row = rows[start + i]
                current = v.check_edge(row, losses[i], old, expected)
                with self.assertRaisesRegex(ValueError, "exact replay of reason"):
                    changed = "count" if row["reason"] == "wealth" else "wealth"
                    v.check_edge(dict(row, reason=changed), losses[i], old, expected)
                old = current

        # Balance every cost column. This remains feasible under the quick
        # bounds but has one more miss than these two seeded prefixes allow.
        rows[2] = dict(rows[2], reference="4213", paid="13365", reuse="4939")
        previous = tuple(int(rows[1][t]) for t in v.TASKS)
        v.check_edge(rows[2], losses[2], previous)
        identity = (name, "dolma1.7-no-code", "1B", 2)
        with self.assertRaisesRegex(ValueError, "fresh rep 0 edge 2 exact replay of reference"):
            v.replay(identity, steps, hits, iter(rows), out, exact=True)

    def test_floor_against_all_matchings(self):
        # Each replicate requests one task on three edges. Exhaust all
        # couplings of the other two columns relative to the first.
        a, b, c = (2, 6, 4), (5, 1, 4), (8, 3, 1)
        best = min(
            sum(x + max(x, y) + max(y, z) + z for x, y, z in zip(a, p, q))
            for p in permutations(b)
            for q in permutations(c)
        )
        paths = [[(x,), (y,), (z,)] for x, y, z in zip(a, b, c)]
        self.assertEqual(v.floor_cost(paths), best)

    def test_cost_preserving_ledger_mutations(self):
        with (DATA / "chains/decisions.csv").open(encoding="utf8", newline="") as f:
            rows = csv.DictReader(f)
            cold, warm = next(rows), next(rows)
        losses = (0,) * 8
        old = v.check_edge(cold, losses, None)
        d = v.check_edge(warm, losses, old)
        for change in (
            dict(reason="count"),
            dict(group=1),
            dict(rounds=21),
            dict(loads=1),
            dict(submissions=0),
            dict(arc_challenge=767),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                v.check_edge({**warm, **change}, losses, old)
        with self.assertRaisesRegex(ValueError, "seeded fresh overlap"):
            v.check_edge(dict(warm, reference=3976, reuse=2301, paid=10253), losses, old)
        # Adjust every dependent count together. Arithmetic still balances,
        # but a common prefix has a unique overlap.
        misses, batches, loads = v.prefix(old, d, 64)
        row = dict(
            warm,
            policy="shared",
            reference=misses,
            reuse=sum(d) - misses,
            paid=sum(d) + misses,
            submissions=int(warm["rounds"]) + batches,
            loads=loads,
        )
        self.assertEqual(v.check_edge(row, losses, old), d)
        row.update(reference=misses + 1, reuse=sum(d) - misses - 1, paid=sum(d) + misses + 1)
        with self.assertRaisesRegex(ValueError, "prefix overlap"):
            v.check_edge(row, losses, old)
        row.update(
            policy="fresh",
            reference=0,
            reuse=sum(d),
            paid=sum(d),
            submissions=row["rounds"],
            loads=1,
        )
        with self.assertRaisesRegex(ValueError, "fresh overlap"):
            v.check_edge(row, losses, old)

    def test_each_observation_rounds_down(self):
        # With stake 199/256 the factors are 1991/1792 and 3128/1536.
        self.assertEqual(v.bet(42, 8, 0, 0, 0, 1, [0, -1]), (93, 199))
        self.assertEqual(42 * 1991 * 3128 // (1792 * 1536), 95)

    def test_boolq_miss_exact_integer_and_answer_binding(self):
        folder = DATA / "chains"
        with ZipFile(DATA / "chain_inputs/fineweb-pro-750M-2.npz") as z:
            raw = v.array(z, "hits", (51, v.N))
        pair = [raw[i * v.N : (i + 1) * v.N] for i in (37, 38)]
        order = (folder / "miss_order.csv").read_text(encoding="utf8")
        evidence = (folder / "miss_evidence.csv").read_text(encoding="utf8")
        counts = Counter(r["task"] for r in csv.DictReader(io.StringIO(order)))
        d = tuple(counts[t] for t in v.TASKS)
        args = (folder, *pair, d, v.census(pair)[0], 2000)
        v.check_miss(*args)
        changed = evidence.replace("7043542783257128", "7043542783257129")
        self.assertNotEqual(evidence, changed)
        with patch.object(Path, "open", side_effect=[io.StringIO(order), io.StringIO(changed)]):
            with self.assertRaisesRegex(ValueError, "wealth_integer"):
                v.check_miss(*args)
        # Both rows contain the same task, round and correctness bits. A
        # substitution preserves all bets but violates the public seed.
        rows = order.splitlines(keepends=True)
        rows[1], rows[2] = rows[2], rows[1]
        with patch.object(Path, "open", return_value=io.StringIO("".join(rows))):
            with self.assertRaisesRegex(ValueError, "miss_order.csv"):
                v.check_miss(*args)
        pair[0] = bytearray(pair[0])
        pair[0][int(next(csv.DictReader(io.StringIO(order)))["id"])] ^= 1
        with self.assertRaisesRegex(ValueError, "reference_correct"):
            v.check_miss(folder, *pair, d, v.census(pair)[0], 2000)

    def test_risk_denom_counts_eligible_chains_and_strict_inequality(self):
        row = dict(
            edges=4,
            blocked=2,
            wrong_clear=0,
            wrong_block=0,
            paid=10,
            uncached=14,
            loads=7,
            census=20,
        )
        archive = [row] * 39 + [dict(row, wrong_clear=2)] + [dict(row, blocked=0)] * 20
        result = v.charges(archive)
        self.assertEqual((result["false_clear"], result["chains_false_clear"]), (2, 1))
        self.assertFalse(result["errors_below_cap"])  # exactly 1/40
        self.assertTrue(v.charges([*archive, row])["errors_below_cap"])

    def test_fineweb_interval_resamples_runs(self):
        with (DATA / "chains/runs.csv").open(encoding="utf8", newline="") as f:
            group = [
                {k: float(row[k]) for k in ("effect", "versus_full", "versus_references")}
                for row in csv.DictReader(f)
                if row["mixture"] == "fineweb-pro"
            ]
        estimates = v.effects(group)
        self.assertEqual(estimates["runs"], 6)
        self.assertEqual(
            [f"{estimates[k]:.2%}" for k in ("mean", "lo", "hi")], ["13.86%", "13.03%", "14.70%"]
        )


if __name__ == "__main__":
    unittest.main()
