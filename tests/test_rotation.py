"""Synthetic cold ARC rotations, with no dependency on measured trials or NumPy."""

import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import verify_arc as arc
import verify_chains


def table(path, records):
    with path.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def archive(path, vectors, comment):
    """Vary the ZIP encoding between attempts without changing the array values."""
    with ZipFile(path, "w") as z:
        z.comment = comment
        for key, values in zip(("step", "width", "ids", "pred"), vectors, strict=True):
            dtype, fmt = ("|u1", "B") if key == "pred" else ("<i4", "i")
            header = repr(dict(descr=dtype, fortran_order=False, shape=(len(values),))).encode()
            header += b" " * (-(11 + len(header)) % 64) + b"\n"
            z.writestr(
                key + ".npy",
                b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
                + struct.pack(f"<{len(values)}{fmt}", *values),
            )
    return sha256(path.read_bytes()).hexdigest()


class FixedWindows(unittest.TestCase):
    def test_no_charge_for_cached_prefetch_and_no_window_after_retirement(self):
        orders = range(700), range(700, 1370)
        first = (*range(512), *range(700, 1212))
        cache = set(first) | {1212, 1369}
        paid = list(arc.windows(10, 20, orders, (128, 640), cache))
        self.assertEqual([key for key, _ in paid], [20] * 8 + [10, 20, 20])
        self.assertEqual(paid[0][1], (*range(64), *range(700, 764)))
        self.assertEqual(paid[2][1], tuple(range(828, 892)))
        # The second task buys through the end, even past its last draw at
        # ID 1339. The first retires before the next 512-question window.
        self.assertEqual(paid[8][1], tuple(range(1213, 1369)))
        self.assertEqual(paid[9][1] + paid[10][1], tuple(range(1212, 1340)))
        cold = list(arc.windows(10, 20, orders, (128, 640), set()))
        self.assertEqual([ids for k, ids in cold if k == 10], [first, tuple(range(1212, 1370))])


class Rotation(unittest.TestCase):
    """Both tasks clear at the census. The longer one needs a second batch."""

    keys = (10, 20, 30)
    sizes = (66, 5)
    truth = "ship ship"

    def setUp(self):
        for change in (
            patch.multiple(arc, SIZES=self.sizes, MODELS=self.keys),
            patch.object(verify_chains, "SIZES", self.sizes),
        ):
            change.start()
            self.addCleanup(change.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.current = Path(tmp.name) / "arc-chain"
        self.earlier = Path(tmp.name) / "arc-attempt"
        for folder in (self.current, self.earlier):
            (folder / "runs").mkdir(parents=True)
        (self.earlier / "win-chain-2-shared.memory.json").write_text("{}", encoding="utf8")
        self.choices = bytes([4] * 71)
        self.panels = {
            k: dict(pred=bytes(i % 2 for i in range(71)), hits=bytes([1] * 71), digest=str(k))
            for k in self.keys
        }
        self.work, timed = [], []
        for r in range(32):
            for j, arm in enumerate(arc.ARMS[r % 3 :] + arc.ARMS[: r % 3]):
                census = arm == "census"
                row = dict(
                    rep=r, policy=arm, questions=213, choices=852,
                    submissions=3 if census else 5, loads=3, reused=0 if census else 71,
                    unused=0, decisions=self.truth, truth=self.truth, false_clear=0, false_block=0,
                )
                self.work.append(row)
                if r < 3:
                    self.trial(self.current, row, j)
                    timed.append(row | dict(
                        elapsed_s=10, model_s=3, peak_bytes=100, host_peak_kib=234,
                        questions_s=21.3, mismatches=0,
                    ))
                if r < 2:
                    self.trial(self.earlier, row, j)
        table(self.current / "work.csv", self.work)
        table(self.current / "timings.csv", timed)
        self.summary = {
            field: {k: dict(median_reduction=0.0, wins=0, total=count) for k in ("fresh", "census")}
            for field, count in (("questions", 32), ("choices", 32), ("elapsed_s", 3))
        }
        (self.current / "summary.json").write_text(json.dumps(self.summary), encoding="utf8")

    def vectors(self, rep, arm):
        if arm == "census":
            return self.keys, [71] * 3, list(range(71)) * 3
        # First buy a complete reference. Each candidate is queried in a
        # 64+5 batch and a final two-item batch. No interior reload is needed.
        ids = []
        for edge in range(2):
            marker = edge if arm == "fresh" else "all"
            a, b = (arc.permutation("pythia-2.8b-arc", rep, g, marker) for g in range(2))
            b = [66 + i for i in b]
            if edge == 0:
                ids.extend(a + b)
            ids.extend(a[:64] + b + a[64:])
        return (10, 20, 20, 30, 30), [71, 69, 2, 69, 2], ids

    def trial(self, folder, row, position, mutation=None):
        rep, arm = row["rep"], row["policy"]
        steps, widths, ids = self.vectors(rep, arm)
        if mutation == "order":
            ids[71], ids[72] = ids[72], ids[71]
        elif mutation == "boundary":
            widths[1:3] = [68, 3]
        pred = [q % 2 for q in ids]
        if mutation == "answer":
            pred[-1] ^= 1
        stem = folder / "runs" / f"{rep}-{arm}"
        digest = archive(stem.with_suffix(".npz"), (steps, widths, ids, pred), folder.name.encode())
        earlier = folder == self.earlier
        elapsed = 20 + position if earlier else 10
        start = datetime(2026, 1, 1 if earlier else 2, tzinfo=timezone.utc)
        start += timedelta(minutes=3 * rep + position)
        meta = {k: v for k, v in row.items() if k not in ("truth", "false_clear", "false_block")}
        meta.update(
            started=start.isoformat(), finished=(start + timedelta(seconds=elapsed)).isoformat(),
            elapsed_s=elapsed, identity=arc.IDENTITY, loaded=[[k, str(k)] for k in self.keys],
            load_s=[1, 1, 1], peak_bytes=100, host_peak_kib=234, transcript_sha256=digest,
            device="test", torch="1", cuda="2", lm_eval="3", transformers="4", numpy="5",
        )
        stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")

    def verify(self, exact=False):
        return arc.chains(
            self.current, self.panels, self.choices, self.truth, attempt=self.earlier, exact=exact
        )

    def test_matching_arrays_despite_different_times_and_zip_bytes(self):
        self.assertEqual(self.verify(), self.summary)
        self.assertEqual(self.verify(exact=True), self.summary)

    def test_no_extra_or_missing_trial(self):
        extra = self.earlier / "runs" / "2-shared.json"
        extra.write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "extra trial"):
            self.verify()
        extra.unlink()
        (self.earlier / "runs" / "1-fresh.npz").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete timing archive"):
            self.verify()

    def test_checked_counts_host_prediction_and_clocks_on_earlier_attempt(self):
        path = self.earlier / "runs" / "0-fresh.json"
        source = json.loads(path.read_text(encoding="utf8"))
        for change, why in (
            (dict(submissions=6), "submissions"), (dict(torch="different"), "environment"),
            (dict(elapsed_s=999), "clocks"), (dict(transcript_sha256="bad"), "changed archive"),
        ):
            path.write_text(json.dumps(source | change), encoding="utf8")
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, why):
                self.verify()
        self.trial(self.earlier, self.work[1], 1, "answer")
        with self.assertRaisesRegex(ValueError, "prediction"):
            self.verify()

    def test_order_and_batch_boundaries_even_when_sets_and_counts_match(self):
        for change in ("order", "boundary"):
            with self.subTest(change=change):
                self.trial(self.current, self.work[1], 1)
                self.trial(self.earlier, self.work[1], 1, change)
                with self.assertRaisesRegex(ValueError, "earlier transcript"):
                    self.verify()
                # Matching damage in both attempts still fails seeded replay.
                self.trial(self.current, self.work[1], 1, change)
                with self.assertRaisesRegex(ValueError, "submission order"):
                    self.verify(exact=True)

    def test_last_untimed_draw_uses_its_actual_schedule(self):
        row = next(r for r in self.work if r["rep"] == 31 and r["policy"] == "fresh")
        for field in ("questions", "choices", "loads", "submissions", "reused", "unused"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                arc.schedule(row | {field: row[field] + 1}, self.panels, self.choices)
        row["loads"] += 1
        table(self.current / "work.csv", self.work)
        self.assertEqual(self.verify(), self.summary)
        with self.assertRaisesRegex(ValueError, "31-fresh seeded schedule differs in loads"):
            self.verify(exact=True)


if __name__ == "__main__":
    unittest.main()
