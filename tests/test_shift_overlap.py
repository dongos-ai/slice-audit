"""All overlap checks use disposable archives of constructed 0/1 vectors."""

from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import shift_overlap as audit
import verify_decisions
from verify_trajectories import N, SUITE, TASKS


def npy(dtype, shape, raw):
    header = repr(dict(descr=dtype, fortran_order=False, shape=shape)).encode("ascii")
    header += b" " * (-(11 + len(header)) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw


def strings(values, shape):
    width = max(map(len, values))
    raw = "".join(value.ljust(width, "\0") for value in values).encode("utf-32-le")
    return npy(f"<U{width}", shape, raw)


def integers(values):
    return npy("<i4", (len(values),), struct.pack(f"<{len(values)}i", *values))


class CheckOverlap(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "old"
        self.folder.mkdir()
        a, b, c, d, e = (b"\1" * k + bytes(N - k) for k in range(5))
        digest = sha256(d).hexdigest()
        schedule = {("1B", 2): (3, 10, 29), ("1B", 4): (1, 10, 10), ("750M", 2): (2, 10, 20)}
        for edit in (
            patch.multiple(
                audit,
                DOCS=self.root,
                FOLDERS={"peaks": "old"},
                SINGLETON=("m-x", "1B", 4, 10),
                SINGLETON_SHA=digest,
            ),
            patch.object(verify_decisions, "SCHEDULE", schedule),
        ):
            edit.start()
            self.addCleanup(edit.stop)
        (self.root / "peaks.json").write_text('{"traces/m-x.tar.gz":{}}', encoding="utf8")
        (self.folder / "ineligible.csv").write_text(
            f"mixture,size,seed,step,items,suite,hits_sha256\nm-x,1B,4,10,{N},{SUITE},{digest}\n",
            encoding="utf8",
        )
        (self.folder / "m-x.csv").write_text(
            "mixture,size,seed,steps,first,last,items,identity,file\n"
            f"m-x,1B,2,3,10,29,{N},{SUITE},m-x-1B-2.npz\n"
            f"m-x,750M,2,2,10,20,{N},{SUITE},m-x-750M-2.npz\n",
            encoding="utf8",
        )
        self.archive("1B", [10, 20, 29], [a, a, b])
        self.archive("750M", [10, 20], [b, c])
        members = {"1B/2": [0, 10, 20, 29], "750M/2": [10, 20], "1B/4": [10]}
        self.plan = dict(suite=SUITE, members={"m-x": members})
        self.runs = []
        for seed, rows in enumerate(([a, a, b], [a, a, b], [c, b], [d, e]), 1):
            steps = list(range(seed, seed + len(rows)))
            members[f"4M/{seed}"] = [0, *steps]
            self.runs.append((f"m-x-4M-{seed}", "m-x", "4M", steps, rows, None))

    def archive(self, size, schedule, values, **changes):
        entries = dict(
            identity=strings([SUITE], ()),
            tasks=strings(TASKS, (len(TASKS),)),
            sizes=integers(list(TASKS.values())),
            steps=integers(schedule),
            hits=npy("|b1", (len(schedule), N), b"".join(values)),
        )
        with ZipFile(self.folder / f"m-x-{size}-2.npz", "w") as archive:
            for name, data in (entries | changes).items():
                archive.writestr(name + ".npy", data)

    def check(self):
        return audit.collisions(self.root, self.runs, self.plan)

    def test_multiplicities_order_and_hash_only_vector(self):
        result = self.check()
        self.assertEqual((result["new_runs"], result["old_runs"]), (4, 2))
        self.assertEqual((result["new_checkpoints"], result["old_checkpoints"]), (10, 6))
        self.assertEqual(result["old_hash_only_ids"], ["m-x-1B-4@10"])
        within, cross = result["within_new"], result["new_to_old"]
        fields = ("matched_keys", "matched_new", "duplicate_entries", "pairs")
        self.assertEqual([within[k] for k in fields], [2, 7, 5, 9])
        self.assertEqual([cross[k] for k in fields], [4, 9, 9, 16])
        self.assertEqual(cross["matched_old"], 6)
        self.assertEqual(len(within["examples"]), 5)
        self.assertEqual(len(cross["examples"]), 5)
        histories = result["trajectories"]
        self.assertEqual(histories["within_new"]["pairs"], 1)
        self.assertEqual(histories["new_to_old"]["pairs"], 2)
        self.assertEqual(histories["new_to_old"]["matched_old"], 1)
        self.assertEqual(histories["new_to_old"]["examples"][0], ["m-x-4M-1", "m-x-1B-2"])
        self.runs.reverse()
        self.assertEqual(json.loads(json.dumps(result)), self.check())

    def test_invalid_ids_and_vectors(self):
        first, *others = self.runs
        for rows in (
            others,
            [*others, first, first],
            [(first[0], "elsewhere", *first[2:]), *others],
            [(*first[:3], [True, 2, 3], *first[4:]), *others],
            [(*first[:3], [0, 1, 2], *first[4:]), *others],
            [(*first[:4], [bytes(N)] * 2, None), *others],
            [(*first[:4], [b"\2" * N] * 3, None), *others],
        ):
            with self.assertRaises(ValueError):
                audit.collisions(self.root, rows, self.plan)

    def test_old_headers_inventory_and_interior_steps(self):
        for changes in (
            dict(extra=b""),
            dict(identity=strings(["x" * 64], ())),
            dict(tasks=strings(list(reversed(TASKS)), (len(TASKS),))),
            dict(sizes=integers(list(reversed(TASKS.values())))),
            dict(steps=integers([10, 21, 29])),
            dict(hits=npy("|b1", (3, N), b"\2" * (3 * N))),
            dict(hits=npy("|b1", (N, 3), bytes(3 * N))),
        ):
            self.archive("1B", [10, 20, 29], [bytes(N)] * 3, **changes)
            with self.subTest(field=list(changes)), self.assertRaises(ValueError):
                self.check()

    def test_singleton_and_undeclared_prior_archives(self):
        extra = self.folder / "unknown.npz"
        extra.touch()
        with self.assertRaises(ValueError):
            self.check()
        extra.unlink()
        csv = self.folder / "ineligible.csv"
        csv.write_text(csv.read_text().replace(audit.SINGLETON_SHA, "a" * 64), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "singleton identity"):
            self.check()

    def test_ledger_cannot_drop_or_relabel_ids(self):
        self.plan["members"]["m-x"]["1B/4"] = [20]
        with self.assertRaises(ValueError):
            self.check()
        self.plan["members"]["m-x"]["1B/4"] = [10]
        self.plan["members"]["m-x"]["4M/1"] = [0, 1, 1, 2, 3]
        with self.assertRaises(ValueError):
            self.check()
