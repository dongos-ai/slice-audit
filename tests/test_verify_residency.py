"""Exercise the residency verifier with explicit caches and a hand-priced run."""

from contextlib import contextmanager
from copy import deepcopy
import gzip
from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_residency as v


def explicit_lru(visits, slots):
    resident = []
    misses = 0
    for model in visits:
        if model in resident:
            resident.remove(model)
        else:
            misses += 1
            if len(resident) == slots:
                resident.pop(0)
        resident.append(model)
    return misses


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(data).encode("ascii"), mtime=0))


@contextmanager
def example():
    # The first offer ships. Lazy pays 64 on A, 64 on B and 64 on A.
    # On the second offer it buys 64 misses on C and 64 more hits on B
    # to prove failure. Record fully resolves A and B at the first offer.
    hits = [b"\1" * 64 + bytes(65), b"\1" * 129, bytes(129)]
    steps = [10, 20, 30]
    run = ("tiny", "mix", "1B", steps, hits, {})
    lazy = [
        dict(decision="ship", failed_task=None, paid=192, switches=2, depths=[[128], [64]]),
        dict(decision="block", failed_task=0, paid=128, switches=2, depths=[[128], [128], [64]]),
    ]
    record = [
        dict(decision="ship", failed_task=None, paid=258, switches=1, depths=[[129], [129]]),
        dict(decision="block", failed_task=0, paid=64, switches=1, depths=[[129], [129], [64]]),
    ]
    receipts = dict(
        lazy=dict(visits=[0, 1, 0, 2, 1], lru=[5, 4, 3], opt=[5, 3, 3]),
        record=dict(visits=[0, 1, 2], lru=[3, 3, 3], opt=[3, 3, 3]),
    )
    panels = {"development": ("inputs", ("mix",))}
    packet = {"development": {"tiny": receipts}}
    with (
        TemporaryDirectory() as folder,
        patch.object(v, "PANELS", panels),
        patch.multiple(v.p, SIZES=(129,), ORDER=(0,)),
        patch.object(v.p, "panel_runs", return_value=[run]),
    ):
        root = Path(folder)
        for name, source, rows in (("lazy", "peaks", lazy), ("record", "record", record)):
            saved = dict(run="tiny", steps=steps, audits={"main": {name: rows}})
            save(root / source / "development" / "tiny.json.gz", saved)
        save(root / "record" / "residency.json.gz", packet)
        yield root, packet


class ResidencyAudit(unittest.TestCase):
    def test_distinct_intervening_models_match_explicit_lru(self):
        for visits in product(range(3), repeat=7):
            if any(a == b for a, b in zip(visits, visits[1:])):
                continue
            expected = [explicit_lru(visits, k) for k in range(1, 6)]
            self.assertEqual(v.lru(visits, 5), expected, visits)

    def test_identical_switches_can_hide_different_loads(self):
        # Three models, five switches, six visits, two very different orders.
        cycle = dict(visits=[0, 1, 2, 0, 1, 2], lru=[6, 6, 3], opt=[6, 4, 3])
        local = dict(visits=[0, 1, 0, 1, 2, 1], lru=[6, 3, 3], opt=[6, 3, 3])
        for data in (cycle, local):
            info = v.verify_trace(data, data["visits"], 3)
            self.assertEqual((info["models"], info["switches"]), (3, 5))
        with self.assertRaises(ValueError):
            v.verify_trace(local, cycle["visits"], 3)

    def test_hand_priced_policy_trace_ties_and_impossibility(self):
        with example() as (root, _):
            result = v.verify(root)["development"]
        self.assertEqual((result["record"], result["lazy"], result["first_loads"]), (322, 320, 3))
        self.assertEqual((result["answers"], result["switches"], result["tie"]), (2, 2, "1"))
        self.assertEqual(result["extra"], dict(lru=[2, 1, 0], opt=[2, 0, 0]))
        lazy = result["runs"][0]["lazy"]
        self.assertEqual((lazy["warm"], lazy["lru_warm"]), (2, 3))
        for policy, slots in (("opt", 2), ("lru", 3)):
            grid = {
                (row["switch"], row["load"]): (row["slots"], row["ties"])
                for row in result["frontier"][policy]
            }
            self.assertEqual(len(grid), 12)
            self.assertEqual(grid[0, 1], (2, [1]))
            self.assertEqual(grid[0, 10], (slots, []))
            self.assertEqual(grid[1, 100], (None, list(range(slots, 4))))
            self.assertEqual(grid[2, 1], (None, []))

    @unittest.skipUnless(find_spec("numpy"), "the scoring interface uses NumPy")
    def test_study_collects_the_same_visits_and_policy_charges(self):
        from scripts import resident_study as study

        with example() as (root, packet), patch.object(study, "PANELS", v.PANELS):
            self.assertEqual(study.collect(root), packet)
        for visits in ([0, 0], [True], [-1]):
            with self.assertRaises(ValueError):
                study.loads(visits, 1, foresight=False)
        for k, future in ((0, False), (True, True), (2, 1)):
            with self.assertRaises(ValueError):
                study.loads([0, 1], k, foresight=future)

    def test_reject_permuted_ids_load_drift_and_priceable_substitutes(self):
        with example() as (root, packet):
            path = root / "altered.json.gz"
            for field, value in (
                # A global relabeling preserves every cost and every switch.
                ("visits", [1, 0, 1, 2, 0]),
                ("visits", [False, 1, 0, 2, 1]),
                ("opt", [5, 4, 3]),
                ("opt", [5, 3]),
                ("lru", [5, 3, 3]),
                ("lru", [5, 4.0, 3]),
                ("extra", []),
            ):
                bad = deepcopy(packet)
                bad["development"]["tiny"]["lazy"][field] = value
                save(path, bad)
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    v.verify(root, packet=path)

    def test_reject_missing_workload_method_and_duplicate_keys(self):
        with example() as (root, packet):
            path = root / "altered.json.gz"
            for bad in ({}, {"development": {}}, {"development": {"tiny": {}}}):
                save(path, bad)
                with self.assertRaises(ValueError):
                    v.verify(root, packet=path)
            raw = json.dumps(packet).replace('"lazy":', '"lazy": {}, "lazy":', 1)
            path.write_bytes(gzip.compress(raw.encode("ascii")))
            with self.assertRaisesRegex(ValueError, "repeated"):
                v.verify(root, packet=path)

    def test_reject_reference_drift_even_with_unchanged_total(self):
        with example() as (root, _):
            path = root / "peaks" / "development" / "tiny.json.gz"
            saved = v.p.read(path)
            rows = saved["audits"]["main"]["lazy"]
            rows[0]["paid"] += 1
            rows[1]["paid"] -= 1
            save(path, saved)
            with self.assertRaisesRegex(ValueError, "reference offer drift"):
                v.verify(root)
