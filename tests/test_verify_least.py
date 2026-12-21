"""Synthetic marked permutations and independent purchase counts, without NumPy."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_chains
import verify_coverage as common
import verify_decisions as v
import verify_least as check


class Marks(unittest.TestCase):
    def test_rank_draw_and_rejection(self):
        self.assertEqual(check.index(12345, 0, 10), 6)
        # A zero low word falls in the overhang for a range of ten.
        with patch.object(check, "pcg_words", return_value=iter((0, 2**32 - 1))) as stream:
            self.assertEqual(check.index(92, 7, 10), 9)
            stream.assert_called_once_with(92, 7)

    def test_swap_suffix_keep_residual_and_carry_tie(self):
        shared = [6, 1, 2, 4, 0, 3, 5]
        q = check.Marked(shared, groups=3, prefix=4)
        with patch.object(check, "index", side_effect=[1, 2, 2, 0]) as draw:
            self.assertEqual(q.offer(10, 0), shared)
            self.assertEqual(q.mark, 1)
            second = [6, 1, 4, 2, 0, 5, 3]
            self.assertEqual(q.offer(11, 0), second)
            self.assertEqual(q.offer(12, 0), second)
            self.assertEqual(q.offer(13, 0), [6, 4, 1, 2, 5, 0, 3])
            self.assertEqual([c.args[2] for c in draw.call_args_list], [3, 3, 3, 3])

    def test_initial_tie_is_eligible_only_and_in_ascending_order(self):
        # Missing labels 0 and 2 tie. The unobserved residual is ineligible.
        q = check.Marked([3, 2, 1, 0, 4, 5, 6], groups=3, prefix=2)
        with patch.object(check, "index", side_effect=[1, 1]) as draw:
            q.offer(71, 2)
            self.assertEqual(q.mark, 2)
            q.offer(72, 2)
            self.assertEqual(q.mark, 1)
            self.assertEqual([c.args for c in draw.call_args_list], [(71, 2, 2), (72, 2, 3)])

    def test_paired_runs_and_unbalanced_costs(self):
        rows = [
            dict(run="a", policy="least", paid="75"),
            dict(run="b", policy="words", paid="1000"),
            dict(run="a", policy="words", paid="100"),
            dict(run="b", policy="least", paid="1100"),
        ]
        p = check.primary(rows)
        self.assertAlmostEqual(p["mean"], 0.075)
        self.assertAlmostEqual(p["lo"], -0.1)
        self.assertAlmostEqual(p["hi"], 0.25)
        self.assertAlmostEqual(p["min"], -0.1)
        self.assertAlmostEqual(p["max"], 0.25)
        self.assertEqual(p["wins"], 1)
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaisesRegex(ValueError, "paired total"):
                check.primary(invalid)


def save(path, rows):
    writer = gzip.open if path.suffix == ".gz" else open
    with writer(path, "wt", encoding="utf8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


class Archive(unittest.TestCase):
    def setUp(self):
        suite = patch.multiple(
            v, N=500, SIZES=(500,), TASKS={"task": 500}, LIMIT=(16,), OFFSETS=(0, 500),
            HEADER=v.HEADER[:15] + ["task"], REPS=1,
        )
        suite.start()
        self.addCleanup(suite.stop)
        sizes = patch.object(verify_chains, "SIZES", (500,))
        sizes.start()
        self.addCleanup(sizes.stop)
        self.steps = (100, 101, 102, 103)
        self.hits = [bytes(500), bytes([1]) * 500, bytes(500), bytes(500)]
        # Independently encode the seed namespace. Pick the last initial tie,
        # then labels 5 and 17 using the high five bits of the raw word.
        words = {}
        for i, value in enumerate((2**32 - 1, 5 << 27, 17 << 27)):
            digest = sha256(f"chain-1/release/tiny/0/{i}".encode()).digest()
            words[int.from_bytes(digest[:16], "big")] = value

        def stream(seed, task):
            self.assertEqual(task, 0)
            return iter((words[seed],))

        raw = patch.object(check, "pcg_words", side_effect=stream)
        raw.start()
        self.addCleanup(raw.stop)
        self.ledger = {p: [] for p in check.POLICIES}
        self.orders = []
        caches = {p: set() for p in check.POLICIES}
        shared = v.draw("tiny", 0)[0]

        def group(item):
            return item // 15 if item < 480 else 32

        def materialize(labels):
            # Stable slot sorting, independent of cursors and byte translation.
            slots = sorted(range(500), key=labels.__getitem__)
            order = [None] * 500
            for slot, item in zip(slots, sorted(shared, key=group), strict=True):
                order[slot] = item
            return order

        plan = list(map(group, shared))
        counts = [plan[:256].count(j) for j in range(32)]
        old = max(j for j in range(32) if counts[j] == min(counts))
        for i, new in enumerate((old, 5, 17)):
            exchange = {old: new, new: old}
            plan = [exchange.get(x, x) for x in plan]
            old = new
            fresh = v.draw("tiny", 0, i)[0]
            orders = dict(
                fresh=fresh, words=materialize(list(map(group, fresh))),
                least=materialize(plan), shared=shared,
            )
            self.orders.append(orders)
            # Against a perfect improvement the clearing stake wins in one
            # batch. For all losses the block stake starts at zero, then wins.
            depth = 128 if i else 64
            verdict = "block" if i else "ship"
            for p, order in orders.items():
                ids = set(order[:depth])
                reuse = len(caches[p] & ids)
                caches[p].update(ids)
                row = dict(
                    run="tiny", rep=0, policy=p, offer=i, ref=101 if i else 100, step=101 + i,
                    truth=verdict, decision=verdict, group=0 if i else -1, reason="wealth",
                    rounds=depth // 64, reference=depth - reuse, candidate=depth,
                    paid=2 * depth - reuse, reuse=reuse, task=depth,
                )
                self.ledger[p].append({key: str(x) for key, x in row.items()})

    def rows(self, count, policies=check.POLICIES):
        return [row for p in policies for row in self.ledger[p][:count]]

    def replay(self, count, exact=False):
        return common.check_run(
            "tiny", self.steps[:count + 1], self.hits[:count + 1], iter(self.rows(count)),
            iter(self.rows(count, common.CONTROLS)), exact=exact, reps=1, study=check.STUDY,
        )

    def test_all_planned_slots_even_after_stopping(self):
        for expected, actual in zip(self.orders, check.plans("tiny", 0, 3), strict=True):
            self.assertEqual({p: tasks[0] for p, tasks in actual.items()}, expected)

    def test_common_initial_order_and_exchange_cap(self):
        row = self.ledger["least"][0]
        row["rounds"] = "2"
        with self.assertRaisesRegex(ValueError, "first shared order"):
            self.replay(2)
        row["rounds"] = "1"
        # The previous cache has 64 items, and one swap can displace at most 15.
        second = self.ledger["least"][1]
        altered = 49 if int(second["reuse"]) != 49 else 50
        second.update(reuse="48", reference="80", paid="208")
        with self.assertRaisesRegex(ValueError, "exchange cache bound"):
            self.replay(2)
        second.update(reuse=str(altered), reference=str(128 - altered), paid=str(256 - altered))
        self.replay(2)
        with self.assertRaisesRegex(ValueError, "fresh reuse"):
            self.replay(2, exact=True)

    def test_full_archive_and_primary_comparison(self):
        bills = self.replay(3, exact=True)
        self.assertEqual(bills, self.replay(3))
        details, report = common.summarize([("tiny", "mix", "1B", 4, bills)], check.POLICIES)
        panel = [("tiny", "mix", "1B", self.steps, self.hits, {})]
        with TemporaryDirectory() as folder, patch.object(v, "panels", return_value=panel):
            root = Path(folder)
            control, out = root / "decisions", root / "least"
            control.mkdir()
            out.mkdir()
            save(control / "offers.csv.gz", self.rows(3, common.CONTROLS))
            save(control / "paths.csv", [bills[0], bills[-1]])
            save(out / "offers.csv.gz", self.rows(3))
            save(out / "paths.csv", bills)
            save(out / "runs.csv", details)
            (out / "summary.json").write_text(json.dumps(report), encoding="utf8")
            recorded, primary = check.verify(root, exact=True)
            self.assertEqual(recorded, report)
            self.assertEqual(primary["mean"], 1 - bills[2]["paid"] / bills[1]["paid"])
            details[1]["paid"] += 1
            save(out / "runs.csv", details)
            with self.assertRaisesRegex(ValueError, "runs.csv"):
                check.verify(root)


if __name__ == "__main__":
    unittest.main()
