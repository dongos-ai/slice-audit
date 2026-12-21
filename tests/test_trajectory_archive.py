"""Check the full input panel and the held-out boundary without trial replay."""

import io
from pathlib import Path
import shlex
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import verify_trajectories as v


RESULTS = v.ROOT / "results"
SOURCE = RESULTS / "checkpoints"
HELD = ("dclm-baseline", "dolma1.7", "fineweb-edu")
ALL = ("c4", *HELD)
RUNS = ("1B-2", "1B-4", "1B-5", "750M-2", "750M-14", "750M-15")


def names(mixes):
    return [f"{mix}-{run}" for mix in mixes for run in RUNS]


class TrajectoryArchive(unittest.TestCase):
    def test_both_replay_modes_declare_the_full_input_panel(self):
        # Read only the source-selection clauses. No shell, downloads or reduction.
        lines = (v.ROOT / "trajectories.sh").read_text(encoding="utf8").splitlines()
        commands = [
            shlex.split(line.partition(";")[0], comments=True)
            for line in lines
            if line.strip().startswith(("python scripts/datadecide.py ", "for mix in "))
        ]
        reduced = [c[4:] for c in commands if c[:2] == ["python", "scripts/datadecide.py"]]
        copied = [c[3:] for c in commands if c[:3] == ["for", "mix", "in"]]
        self.assertEqual(reduced, [list(ALL)])
        self.assertEqual(copied, [list(ALL)])

    def test_actual_archive_validates_24_but_yields_only_18(self):
        checked = {}
        panel = v.panel

        def counted(path, *args, **kwargs):
            steps, matrix = panel(path, *args, **kwargs)
            self.assertNotIn(path.stem, checked)
            self.assertEqual(len(matrix), len(steps))
            checked[path.stem] = len(steps)
            return steps, matrix

        with patch.object(v, "panel", counted):
            rows = [(name, len(steps)) for name, (steps, _) in v.populations(SOURCE)]
        self.assertEqual(set(checked), set(names(ALL)))
        self.assertEqual(sum(checked.values()), 724)
        self.assertEqual([name for name, _ in rows], names(HELD))
        self.assertEqual(sum(count for _, count in rows), 543)
        ledgers = {p.name for p in (RESULTS / "trajectory").glob("*.csv.gz")}
        self.assertEqual(ledgers, {name + ".csv.gz" for name in names(HELD)})

    def test_missing_development_missing_held_out_and_extra_arrays(self):
        files = set(SOURCE.glob("*.npz"))
        for altered in (
            files - {SOURCE / "c4-1B-2.npz"},
            files - {SOURCE / "dolma1.7-750M-14.npz"},
            files | {SOURCE / "unknown-1B-2.npz"},
        ):
            with patch.object(Path, "glob", return_value=altered):
                with self.assertRaisesRegex(ValueError, "checkpoint panel"):
                    list(v.populations(SOURCE))

    def test_c4_manifest_cannot_point_into_held_out_files(self):
        manifest = SOURCE / "c4.csv"
        bad = manifest.read_text(encoding="ascii").replace("c4-1B-2.npz", "dolma1.7-1B-2.npz")
        original = Path.open

        def opened(path, *args, **kwargs):
            return io.StringIO(bad) if path == manifest else original(path, *args, **kwargs)

        with patch.object(Path, "open", opened), self.assertRaises(ValueError):
            list(v.populations(SOURCE))

    def test_bad_correctness_bits_in_either_partition_are_fatal(self):
        original = ZipFile.read

        def damaged(archive, member, *args, **kwargs):
            data = original(archive, member, *args, **kwargs)
            key = getattr(member, "filename", member)
            if Path(archive.filename).name == target and key == "hits.npy":
                return data[:-1] + b"\x02"
            return data

        for target in ("c4-1B-2.npz", "dclm-baseline-1B-2.npz"):
            with self.subTest(file=target), patch.object(ZipFile, "read", damaged):
                with self.assertRaisesRegex(ValueError, "correctness bits"):
                    list(v.populations(SOURCE))

    def test_flipping_a_boolean_in_development_still_breaks_identity(self):
        read = ZipFile.read

        def changed(archive, member, *args, **kwargs):
            data = read(archive, member, *args, **kwargs)
            key = getattr(member, "filename", member)
            if Path(archive.filename).name == "c4-1B-2.npz" and key == "hits.npy":
                return data[:-1] + bytes([1 - data[-1]])
            return data

        with patch.object(ZipFile, "read", changed), self.assertRaisesRegex(ValueError,"digest"):
            next(v.populations(SOURCE))

    def test_a_c4_trial_ledger_cannot_replace_or_join_the_held_out_panel(self):
        folder = RESULTS / "trajectory"
        ledgers = set(folder.glob("*.csv.gz"))
        extra = folder / "c4-1B-2.csv.gz"
        for discarded in (set(), {folder / "fineweb-edu-1B-2.csv.gz"}):
            with patch.object(Path, "glob", return_value=(ledgers - discarded) | {extra}):
                with patch.object(v, "replay", self.fail):
                    with self.assertRaisesRegex(ValueError, "held-out ledgers"):
                        v.verify(RESULTS)
