"""Independent whole-table completion search and tiny wire-format round trip."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from itertools import accumulate, pairwise
import json
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import order_study as study
import verify_order as v
import verify_peaks as p


SIZES = (1, 3)
ROWS = [b"\1\0\1\1", b"\1\0\0\1"]
NAME = "tiny-750M-2"
STEPS = (10, 20)


def brute(sizes, rows, order):
    """Every bit mask, every completion, no per-task decomposition or DP."""
    width = sum(sizes)
    length = width * len(rows)
    actual = sum(b << i for i, b in enumerate(b"".join(rows)))
    masks = [(1 << n) - 1 for n in sizes]
    offsets = list(accumulate(sizes, initial=0))[:-1]

    def history(table):
        path, accepted = [], []
        for i in range(len(rows)):
            scores = [
                ((table >> (i * width + offset)) & mask).bit_count()
                for mask, offset in zip(masks, offsets, strict=True)
            ]
            first = next(
                (
                    t for t in order
                    if any(100 * (a[t] - scores[t]) > 3 * sizes[t] for a in accepted)
                ),
                None,
            )
            if first is None:
                accepted.append(scores)
            if i:
                path.append(first)
        return [x is None for x in path], path

    gold = history(actual)
    different = [[], []]
    for other in range(1 << length):
        for j, values in enumerate(history(other)):
            if values != gold[j]:
                different[j].append(actual ^ other)

    # A chosen set forces a history iff it intersects the difference set
    # of every table changing that history. Test this on the entire suite.
    best = [length] * 4
    for chosen in range(1 << length):
        paid = chosen.bit_count()
        if all(chosen & diff for diff in different[0]):
            best[0] = min(best[0], paid)
        if not all(chosen & diff for diff in different[1]):
            continue
        best[1] = min(best[1], paid)
        cells = [
            ((chosen >> (i * width + off)) & mask, mask)
            for i in range(len(rows))
            for mask, off in zip(masks, offsets, strict=True)
        ]
        # A prefix mask has only trailing ones. Every task here is shorter
        # than 64, so a paid batch must cover the complete cell.
        if all((bits & (bits + 1)) == 0 for bits, _ in cells):
            best[2] = min(best[2], paid)
        if all(bits in (0, full) for bits, full in cells):
            best[3] = min(best[3], paid)
    return best


def _write(path, payload):
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))


def _archive(folder):
    """Write the five primitive NPY members read by the normal input loader."""
    folder.mkdir()
    (folder / "tiny.csv").write_text(
        "mixture,size,seed,steps,first,last,items,identity,file\n"
        f"tiny,750M,2,2,10,20,4,demo,{NAME}.npz\n",
        encoding="utf8",
    )
    arrays = {
        "sizes": ("<i4", (2,), pack("<2i", *SIZES)),
        "steps": ("<i4", (2,), pack("<2i", *STEPS)),
        "identity": ("<U4", (), "demo".encode("utf-32-le")),
        "tasks": ("<U1", (2,), "xy".encode("utf-32-le")),
        "hits": ("|b1", (2, 4), b"".join(ROWS)),
    }
    with ZipFile(folder / (NAME + ".npz"), "w") as archive:
        for key, (dtype, shape, data) in arrays.items():
            spec = dict(descr=dtype, shape=shape, fortran_order=False)
            header = repr(spec).encode("ascii").ljust(117) + b"\n"
            prefix = b"\x93NUMPY\x01\0" + pack("<H", len(header)) + header
            archive.writestr(key + ".npy", prefix + data)


@contextmanager
def fixture():
    """Replace the suite and schedule, retaining both archive readers and all checks."""
    order, mixes = (0, 1), ("tiny",)
    panels = {"development": ("decision_inputs", mixes), "additional": ("peak_inputs", mixes)}
    configs = {"main": (order, 64), "reverse": (order[::-1], 64), "single": (order, 1)}
    receipt = dict(
        accepted=[0], paid=4, positive=[[0, 2], [0, 0]], negative=[[0, 0], [0, 2]], proof=[4]
    )
    audits = {
        key: {method: p.replay(SIZES, ROWS, method, tasks, batch) for method in p.POLICIES}
        for key, (tasks, batch) in configs.items()
    }
    prior = dict(run=NAME, steps=STEPS, receipt=receipt, local=[0], audits=audits)
    with (
        TemporaryDirectory() as temp,
        patch.multiple(
            p.v, MIXTURES=mixes, TASKS=("x", "y"), SIZES=SIZES, OFFSETS=(0, 1, 4),
            LIMIT=(1, 1), N=4, SUITE="demo", SCHEDULE={("750M", 2): (2, 10, 20)},
        ),
        patch.multiple(p, SIZES=SIZES, CONFIGS=configs),
        patch.multiple(study, SIZES=SIZES, NEW_MIXES=mixes, ORDER=order),
        patch.object(v, "PANELS", panels),
    ):
        root = Path(temp)
        for panel, (folder, _) in panels.items():
            _archive(root / folder)
            dest = root / "peaks" / panel
            dest.mkdir(parents=True)
            _write(dest / (NAME + ".json.gz"), prior)
        with redirect_stdout(StringIO()):
            study.build(root, root / "order")
        yield root


class OrderProof(unittest.TestCase):
    def test_rounding_one_optimal_pair_can_overpay_for_batches(self):
        # All initial answers hit and all challenger answers miss. A fail
        # needs 104 bits between them, split any feasible way.
        rows = [bytes([1]) * 100, bytes(100)]
        events = ["initial", "fail"]
        proof = json.loads(json.dumps(study.task(rows, events)))
        self.assertEqual(v.check_task(rows, events, proof), (104, 104, 128))
        self.assertEqual(proof["batches"], [64, 64])
        proof["single"] = [100, 4]
        self.assertEqual(v.check_task(rows, events, proof), (104, 104, 128))
        proof["batches"] = [100, 64]
        with self.assertRaisesRegex(ValueError, "164, backward optimum 128"):
            v.check_task(rows, events, proof)

    def test_whole_suite_witnesses_against_every_completion(self):
        for sizes, rows in (
            (SIZES, ROWS),
            # A blocked model's high score cannot raise an accepted peak.
            ((1, 2), [b"\0\1\0", b"\1\0\0", b"\0\1\1"]),
            # A promotion followed by two failing tasks in the same offer.
            ((1, 2), [b"\1\0\1", b"\1\1\1", b"\0\1\0"]),
        ):
            spans = list(pairwise(accumulate(sizes, initial=0)))
            counts = [[r.count(1, a, b) for a, b in spans] for r in rows]
            with patch.multiple(study, SIZES=sizes, ORDER=(0, 1)), patch.object(p, "SIZES", sizes):
                # Round-trip tuples to the actual wire representation.
                proof = json.loads(json.dumps(study.trajectory(list(range(len(rows))), rows)))
                for variant, order in (("main", (0, 1)), ("reverse", (1, 0))):
                    events = v.classify(counts, order)
                    self.assertEqual(study.disclosure(counts, sizes, order), events)
                    bills = [
                        v.check_task([r[a:b] for r in rows], events[j], proof[variant][j])
                        for j, (a, b) in enumerate(spans)
                    ]
                    expected = brute(sizes, rows, order)
                    self.assertEqual(list(map(sum, zip(*bills, strict=True))), expected[1:])

    def test_every_step_can_cost_one_more_and_reverse_can_remove_the_gap(self):
        with fixture() as root:
            output = StringIO()
            args = [
                "verify_order.py", str(root), "--witness", str(root / "order"), "--exact", "--json"
            ]
            with patch.object(sys, "argv", args), redirect_stdout(output):
                v.main()
            results = json.loads(output.getvalue())
            self.assertEqual(results, v.verify(root))
            for panel in ("development", "additional"):
                result = results[panel]
                for variant, order in (("main", (0, 1)), ("reverse", (1, 0))):
                    bill = result[variant]["pooled"]
                    self.assertEqual(
                        [bill[key] for key in v.FIELDS[:-1]], brute(SIZES, ROWS, order)
                    )
                self.assertEqual(
                    result["main"]["pooled"],
                    dict(verdicts=4, first=5, order=6, batches=7, lazy=8, single_lazy=7),
                )
                self.assertEqual(result["main"]["pooled_fraction"], 1 / 8)
                self.assertEqual(
                    result["reverse"]["pooled"],
                    dict(verdicts=4, first=4, order=5, batches=6, lazy=6),
                )
                self.assertEqual(result["reverse"]["largest_gap"], 0)

    def test_reject_wrong_infeasible_and_feasible_but_nonminimal_receipts(self):
        with fixture() as root:
            path = root / "order/development.json.gz"
            good = p.read(path)
            for variant, task, key, value, reason in (
                ("main", 0, "single", [0, 0], "unproved pass"),
                ("main", 1, "single", [2, 2], "unproved block"),
                ("main", 1, "batches", [3, 2], "partial nonfinal batch"),
                ("main", 1, "bits", [[True, 0], [0, 2]], "answer counts"),
                ("main", 1, "bits", [[3, 0], [0, 2]], "unavailable bits"),
                ("main", 0, "single", [False, 1], "invalid purchase depth"),
                # Same task and labels as main. A changed witness must
                # still be checked even if the optimum was already cached.
                ("reverse", 1, "single", [3, 3], "backward optimum"),
                ("reverse", 0, "bits", [[1, 0], [0, 0]], "backward optimum"),
            ):
                altered = deepcopy(good)
                altered[NAME][variant][task][key] = value
                _write(path, altered)
                with self.subTest(variant=variant, key=key, value=value):
                    with self.assertRaisesRegex(ValueError, reason):
                        v.verify(root)
            # Same packet as main but the obligation changed from clear to skip.
            altered = deepcopy(good)
            altered[NAME]["reverse"][0] = good[NAME]["main"][0]
            _write(path, altered)
            with self.assertRaisesRegex(ValueError, "backward optimum"):
                v.verify(root)

    def test_bind_runs_steps_and_original_online_traces(self):
        with fixture() as root:
            path = root / "order/additional.json.gz"
            good = p.read(path)
            for obj, reason in (
                ({}, "missing proof"),
                ({**good, "extra": good[NAME]}, "unexpected run"),
                ({NAME: {**good[NAME], "steps": [20, 10]}}, "steps"),
            ):
                _write(path, obj)
                with self.assertRaisesRegex(ValueError, reason):
                    v.verify(root)
            path.write_bytes(gzip.compress(b'{"run":1,"run":2}'))
            with self.assertRaisesRegex(ValueError, "repeated report field"):
                v.verify(root)
            _write(path, good)
            old = root / "peaks/additional" / (NAME + ".json.gz")
            record = p.read(old)
            record["audits"]["reverse"]["lazy"][0]["switches"] = 0
            _write(old, record)
            with self.assertRaisesRegex(ValueError, "different online replay"):
                v.verify(root, exact=True)


if __name__ == "__main__":
    unittest.main()
