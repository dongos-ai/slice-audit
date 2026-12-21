"""Rebuild the five-bit exhibit without using the measured model panel."""

import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import least_view as view
import verify_decisions as independent


class Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = view.witness()
        cls.first = np.random.default_rng([327, 0]).permutation(2048).tolist()
        cls.before = bytes([1]) * 2048
        cls.after = bytes(int(not 192 <= i < 254) for i in range(2048))

    def vote(self, order):
        trace = independent.evidence(self.before, self.after, 0, order)
        decision, _, _, _, (depth,) = independent.decide([trace], 80)
        return decision, depth

    def test_repeating_the_marker_reproduces_the_unsafe_order(self):
        self.assertEqual((self.demo["mark"], self.first[33]), (3, 202))
        self.assertEqual(sum(self.before) - sum(self.after), 62)
        self.assertGreater(62, 3 * 2048 // 100)
        self.assertEqual(self.vote(self.first), ("ship", 256))
        self.assertEqual(self.demo["rows"][3], dict(
            next=3, value=1, hits=256, calls=256, decision="ship", paid=256,
            errors=1, items=[202],
        ))

    def test_every_possible_exchange_and_its_actual_bill(self):
        # Sort slots by new labels and IDs by old labels. Stable sorting
        # preserves private ranks independently of the viewer's cursors.
        labels = [i // 64 for i in self.first]
        counts = [labels[:256].count(j) for j in range(32)]
        self.assertEqual(self.demo["counts"], counts)
        self.assertEqual(counts.index(min(counts)), 3)
        private = sorted(self.first, key=lambda q: q // 64)
        cache = set(self.first[:256])
        for new, row in zip(range(32), self.demo["rows"], strict=True):
            with self.subTest(next_marker=new):
                swap = {3: new, new: 3}
                slots = sorted(range(2048), key=lambda i: swap.get(labels[i], labels[i]))
                order = [None] * 2048
                for slot, item in zip(slots, private, strict=True):
                    order[slot] = item
                decision, depth = self.vote(order)
                prefix = order[:256]
                items = [q for q in prefix if 192 <= q < 256]
                hits = len(cache.intersection(prefix))
                self.assertEqual(256 - hits, counts[new] - counts[3])
                self.assertEqual(row, dict(
                    next=new, value=counts[new], hits=hits, calls=depth, decision=decision,
                    paid=2 * depth - len(cache.intersection(order[:depth])),
                    errors=sum(q < 254 for q in items), items=items,
                ))


class Repeat(unittest.TestCase):
    def test_four_private_prefixes_and_cumulative_purchases(self):
        paths = view.repeat_paths()
        self.assertEqual(set(paths), {"".join(p) for p in product("ABC", repeat=3)})
        self.assertEqual(paths["BCA"]["prior"], ["ABCB", "BACA", "CABA", "ACBC"])
        self.assertEqual(paths["BCA"]["anchor"], ["ABCB", "BACA", "CBAB", "ABCB"])
        for path, plans in paths.items():
            for method, words in plans.items():
                seen, paid = set(), []
                for i, (mark, word) in enumerate(zip("A" + path, words, strict=True)):
                    self.assertEqual(sorted(word.count(g) for g in "ABC"), [1, 1, 2])
                    self.assertEqual(word.count(mark), 1)
                    if i:
                        j = 0 if method == "anchor" else i - 1
                        old = ("A" + path)[j]
                        expected = [mark if g == old else old if g == mark else g for g in words[j]]
                        self.assertEqual(list(word), expected)
                    seen.update(g + str(word[:k + 1].count(g)) for k, g in enumerate(word))
                    paid.append(len(seen))
                if method == "anchor":
                    self.assertEqual(paid[-1], 4 + int("B" in path))
                if path == "BCA":
                    self.assertEqual(paid, [4, 5, 5, 5 if method == "anchor" else 6])

    def test_horizon_rounds_total_costs_and_checks_the_two_prefix_bound(self):
        # Of 15 possible four-item subsets, three have counts (2,2,0)
        # up to permutation. The other twelve have counts (2,1,1).
        # Only the latter can buy both low groups' second items. Exactly
        # one of 27 continuations does so by the fourth prefix.
        with patch.multiple(view, GROUPS=3, WIDTH=2, DEPTH=4):
            rows = view.horizon(4 - Fraction(8, 15))
            with self.assertRaisesRegex(ValueError, "two-prefix"):
                view.horizon(4)
        self.assertEqual([r["prefixes"] for r in rows], [1, 2, 3, 4, 8, 16, 32, 64, 128, None])
        for row, value in zip(rows[:3], [4, 4 + 8/15, 4.8], strict=True):
            self.assertEqual(row["anchor"], f"{value:.9f}")
            self.assertEqual(row["prior"], row["anchor"])
        self.assertEqual(rows[3]["anchor"], f"{4 + 128/135:.9f}")
        self.assertEqual(rows[3]["prior"], f"{4 + 132/135:.9f}")
        self.assertEqual(rows[-1], dict(prefixes=None, anchor="5.200000000", prior="6.000000000"))

    def test_navigation_and_existing_false_pass_control_are_distinct(self):
        text = Path(view.__file__).with_suffix(".html").read_text(encoding="utf8")
        self.assertEqual(text.count("__DATA__"), 1)
        self.assertIn('href="#repeat"', text)
        self.assertIn('<section id="repeat"', text)
        for name in ("repeat", "repeatMarker", "mark2", "mark3", "mark4", "resetPath", "horizon"):
            self.assertEqual(text.count(f'id="{name}"'), 1)


def sample():
    # 9 small and 9 large runs. Exchange loses 12.5% against full words on
    # the former and saves 30% on the latter. Pooling would change the result.
    amounts = dict(fresh=(2000, 10000), words=(1600, 9000), least=(1800, 6300), shared=(1500, 8100))
    runs, paths = [], []
    for i in range(18):
        run = f"toy-{i:02d}"
        side = int(i >= 9)
        offers = 28 if i < 14 else 27
        fresh = 32 * 20 * amounts["fresh"][side]
        for policy, scales in amounts.items():
            paid = 20 * scales[side]
            runs.append(dict(
                run=run, mixture="mix", size="test", policy=policy,
                paid=32 * paid, fresh=fresh, saving=1 - 32 * paid / fresh,
            ))
            for rep in range(32):
                miss = int(policy == "least" and i == rep == 0)
                paths.append(dict(
                    run=run, rep=rep, policy=policy, offers=offers, census=13598 * (offers+1),
                    paid=paid, reuse=100, false_clear=miss, false_block=0,
                    other_reference=0, final=98 if miss else 99, oracle_final=99,
                ))
    metrics = {}
    for policy in amounts:
        local = [r for r in runs if r["policy"] == policy]
        savings = [r["saving"] for r in local]
        # The independent stdlib generator checks the page's NumPy bootstrap.
        est = independent.effects([("mix", "test", x) for x in savings])
        errors = int(policy == "least")
        metrics[policy] = dict(
            paths=576, paid=sum(r["paid"] for r in local), reuse=57600,
            false_clear=errors, false_block=0, other_reference=0, any_error=errors,
            wrong_final=errors, wins=sum(x > 0 for x in savings),
            min=min(savings), max=max(savings), mean=est["mean"], lo=est["lo"], hi=est["hi"],
        )
    return runs, paths, dict(runs=18, checkpoints=518, offers=500, policies=metrics)


class Pricing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs, cls.paths, cls.report = sample()

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.save("runs", self.runs)
        self.save("paths", self.paths)
        self.summary = self.root / "summary.json"
        self.summary.write_text(json.dumps(self.report), encoding="utf8")

    def save(self, name, rows):
        with (self.root / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_control_ratios_and_paired_saving(self):
        bills, pair = view.costs(self.root)
        self.assertEqual([r["id"] for r in bills], ["fresh", "words", "least", "shared"])
        self.assertEqual([r["errors"] for r in bills], [0, 0, 1, 0])
        self.assertAlmostEqual(bills[2]["mean"], 0.235)
        self.assertAlmostEqual(pair["mean"], 0.0875)
        self.assertEqual(pair["wins"], 9)
        expected = independent.effects([("mix", "test", x) for x in [-0.125] * 9 + [0.3] * 9])
        for key in ("lo", "hi"):
            self.assertAlmostEqual(pair[key], expected[key])

    def test_missing_duplicate_and_out_of_order_inputs(self):
        for name, data in (("runs", self.runs), ("paths", self.paths)):
            for rows in (data[1:], [data[0], *data[:-1]]):
                self.save(name, rows)
                with self.subTest(table=name, length=len(rows)), self.assertRaises(ValueError):
                    view.costs(self.root)
            self.save(name, data)
        swapped = self.runs.copy()
        swapped[2], swapped[6] = swapped[6], swapped[2]
        self.save("runs", swapped)
        with self.assertRaisesRegex(ValueError, "order"):
            view.costs(self.root)

    def test_mutated_prices_controls_and_path_counts(self):
        for change in (dict(fresh=0), dict(saving=0.5), dict(paid=-1), dict(mixture="other")):
            self.save("runs", [self.runs[0] | change, *self.runs[1:]])
            with self.subTest(change=change), self.assertRaises(ValueError):
                view.costs(self.root)
        self.save("runs", self.runs)
        for change in (dict(paid=0), dict(paid=9999), dict(false_block=-1), dict(rep=32)):
            self.save("paths", [self.paths[0] | change, *self.paths[1:]])
            with self.subTest(change=change), self.assertRaises(ValueError):
                view.costs(self.root)

    def test_wrong_statistics_and_canceling_direction_errors(self):
        for mutation in (
            dict(mean=0.5), dict(lo=-0.5), dict(hi=0.8), dict(wins=0), dict(paid=0),
            dict(false_clear=0, false_block=1), dict(false_clear=True), dict(wrong_final=0),
        ):
            report = json.loads(json.dumps(self.report))
            report["policies"]["least"].update(mutation)
            self.summary.write_text(json.dumps(report), encoding="utf8")
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                view.costs(self.root)
        raw = json.dumps(self.report).replace('"runs": 18', '"runs": 999, "runs": 18')
        self.summary.write_text(raw, encoding="utf8")
        with self.assertRaisesRegex(ValueError, "repeated report field"):
            view.costs(self.root)


if __name__ == "__main__":
    unittest.main()
