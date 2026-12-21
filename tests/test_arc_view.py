"""Synthetic timings only. No published run files are created or modified."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from scripts.arc_view import payload, write


POLICIES = ("census", "fresh", "shared")
STEPS = list(range(138000, 144000, 1000))


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def record(folder, row, path):
    """A fixture where a resident checkpoint sometimes serves two submissions."""
    base = folder / "runs" / f"{row['rep']}-{row['policy']}"
    q = row["questions"]
    # Split a model's total across its visits, then split the first batch in two.
    remaining = {k: q // 6 + int(i < q % 6) for i, k in enumerate(STEPS)}
    ids, slots, widths = [], [], []
    for i, k in enumerate(path):
        size = remaining[k] // path[i:].count(k)
        start = remaining[k] - size
        ids.extend(range(start, remaining[k]))
        remaining[k] = start
        if i == 0 and row["policy"] != "census":
            slots.append(k)
            widths.append(1)
            size -= 1
        slots.append(k)
        widths.append(size)
    np.savez_compressed(
        base.with_suffix(".npz"),
        step=np.array(slots, np.int32),
        width=np.array(widths, np.int32),
        ids=np.array(ids, np.int32),
        pred=np.zeros(q, np.uint8),
    )
    meta = {
        k: v
        for k, v in row.items()
        if k not in ("model_s", "questions_s", "mismatches", "truth", "false_clear", "false_block")
    }
    meta.update(
        device="test GPU",
        load_s=[1.5] * len(path),
        loaded=[[k, f"{k:064x}"] for k in path],
        transcript_sha256=sha256(base.with_suffix(".npz").read_bytes()).hexdigest(),
    )
    base.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")


def sample(folder):
    (folder / "runs").mkdir()
    work = []
    live = []
    for rep in range(32):
        for position in range(3):
            arm = POLICIES[(rep + position) % 3]
            census = arm == "census"
            path = STEPS[:2] * {"census": 1, "fresh": 3, "shared": 2}[arm] + STEPS[2:]
            questions = {"census": 21288, "fresh": 14336 + 2 * rep, "shared": 12288 + 2 * rep}[arm]
            wrong = int(rep == 17 and arm == "shared")
            row = dict(
                rep=rep,
                policy=arm,
                questions=questions,
                choices=85128 if census else 4 * questions,
                submissions=len(path) + int(not census),
                loads=len(path),
                reused=0 if census else 2048,
                unused=0 if census else 512,
                decisions="block ship ship ship ship" if wrong else "ship ship ship ship ship",
                truth="ship ship ship ship ship",
                false_clear=0,
                false_block=wrong,
            )
            work.append(row)
            if rep < 3:
                seconds = {
                    "census": [110, 112, 117],
                    "fresh": [120, 150, 80],
                    "shared": [90, 120, 96],
                }[arm][rep]
                timing = dict(
                    row,
                    elapsed_s=seconds,
                    model_s=1.5 * len(path),
                    peak_bytes=4 * 2**30,
                    host_peak_kib=3 * 2**20,
                    questions_s=questions / seconds,
                    mismatches=0,
                )
                live.append(timing)
                record(folder, timing, path)
    save(folder / "work.csv", work)
    save(folder / "timings.csv", live)
    summary = {}
    for key in ("elapsed_s", "questions", "choices"):
        data = live if key == "elapsed_s" else work
        values = {p: [r[key] for r in data if r["policy"] == p] for p in POLICIES}
        summary[key] = {}
        for base in ("fresh", "census"):
            gains = [1 - x / y for x, y in zip(values["shared"], values[base], strict=True)]
            summary[key][base] = dict(
                median_reduction=median(gains), wins=sum(x > 0 for x in gains), total=len(gains)
            )
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf8")
    return work, live


class ArcView(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.arc = self.root / "warm"
        self.chains = self.root / "chain"
        self.arc.mkdir()
        self.chains.mkdir()
        self.work, self.live = sample(self.chains)

    def test_paired_reductions_and_actual_load_boundaries(self):
        d = payload(self.arc, self.chains)
        # Elapsed fractions are +25%, +20% and -20%. The ratio of medians differs.
        self.assertAlmostEqual(d["summary"]["elapsed_s"]["fresh"]["median_reduction"], 0.20)
        self.assertEqual(d["summary"]["elapsed_s"]["fresh"]["wins"], 2)
        self.assertEqual(len(d["work"]), 32)
        self.assertEqual(d["work"][17]["shared"]["false_block"], 1)
        for i, row in enumerate(d["work"]):
            for arm in POLICIES:
                r = row[arm]
                self.assertEqual("elapsed_s" in r, i < 3)
                self.assertEqual("path" in r, i < 3)
                if i < 3:
                    self.assertEqual(sum(a["questions"] for a in r["path"]), r["questions"])
                    self.assertEqual(sum(a["submissions"] for a in r["path"]), r["submissions"])
                    self.assertEqual(r["path"][0]["submissions"], 1 if arm == "census" else 2)
        self.assertFalse(d["warm"])

    def test_offline_html_svg_and_separate_warm_medians(self):
        save(
            self.arc / "timing.csv",
            [
                dict(
                    step=143000,
                    method=m,
                    reps=3,
                    elapsed_s=35.48,
                    questions=3548,
                    choices=14188,
                    rounds=1,
                    questions_s=100,
                    p50_ms=10,
                    p99_ms=11,
                    peak_bytes=4 * 2**30,
                )
                for m in ("census", "uniform", "routed", "fixed")
            ],
        )
        output = self.root / "arc.html"
        write(self.arc, self.chains, output)
        html = output.read_text(encoding="utf8")
        raw = html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[
            0
        ]
        data = json.loads(raw)
        self.assertEqual(data["warm"]["fixed"]["questions_s"], 100)
        self.assertEqual(data, payload(self.arc, self.chains))
        for text in ("__ARC_DATA__", "fetch(", "<script src", "https://"):
            self.assertNotIn(text, html)
        svg = ET.parse(self.chains / "figure.svg")
        text = " ".join(svg.getroot().itertext())
        self.assertIn("20.0% less vs fresh", text)
        self.assertIn("12,288", text)
        self.assertIn("120.0 s", text)

    def test_fail_on_missing_or_inconsistent_measurements(self):
        for change in (
            dict(model_s=10.0),
            dict(questions_s=5),
            dict(mismatches=1),
            dict(questions=11),
            dict(policy="shared"),
            dict(false_clear=2),
        ):
            save(self.chains / "timings.csv", [self.live[0] | change, *self.live[1:]])
            with self.subTest(change=change), self.assertRaises(ValueError):
                payload(self.arc, self.chains)
        save(self.chains / "timings.csv", self.live[:-1])
        with self.assertRaisesRegex(ValueError, "missing measured"):
            payload(self.arc, self.chains)
        save(self.chains / "timings.csv", self.live)
        save(self.chains / "work.csv", self.work[:-1])
        with self.assertRaisesRegex(ValueError, "missing replay"):
            payload(self.arc, self.chains)

    def test_no_relabeling_a_model_or_damaged_transcript(self):
        path = self.chains / "runs" / "0-shared.json"
        metadata = json.loads(path.read_text(encoding="utf8"))
        metadata["loaded"][0][0] = 139000
        path.write_text(json.dumps(metadata), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "model sequence"):
            payload(self.arc, self.chains)
        path.with_suffix(".npz").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "changed transcript"):
            payload(self.arc, self.chains)
