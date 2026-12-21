"""Reconcile small, hand-computed ARC ledgers without a model or network."""

import csv
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import arc_report as report


def source(step):
    """Invent tiny digests, including a duplicate *old* publisher export."""
    export = 100000 if step in (120000, 140000) else step
    return dict(
        revision=f"{step:040x}",
        source_sha256=f"{step + 1:064x}",
        parameters_sha256=f"{step + 2:064x}",
        file_sha256=f"{step + 3:064x}",
        export_sha256=f"{export + 4:064x}",
        export_parameters_sha256=f"{export + 2:064x}",
        different_parameters=int(step != export),
        tensors=388,
        parameters=2_775_208_960,
    )


def panel(candidate=False):
    truth = np.array([0, 0, 1, 1])
    pred = truth.copy()
    if candidate:
        pred[0] = 1
    return dict(
        truth=truth,
        pred=pred,
        choices=np.array([2, 3, 5, 2]),
        risk=np.array([0.0, -0.2, -0.3, -0.1]),
        sizes=np.array([2, 2]),
        groups=np.array(["ARC-Challenge", "ARC-Easy"]),
        identity=np.array("toy"),
    )


def census(step=143000):
    # The per-question trace is 1, 2, 3 and 4 ms. The driver adds another 10 ms.
    return dict(
        step=step,
        split="test",
        n=4,
        questions=4,
        choices=12,
        correct=3 if step == 143000 else 4,
        fingerprint="toy",
        direct_questions=4,
        max_loglikelihood_delta=0.0,
        device="cpu",
        peak_bytes=None,
        census_s=0.02,
        questions_s=200,
        p50_ms=2.5,
        p99_ms=3.97,
    )


def benchmark():
    # A single new error in a two-row group blocks. Every policy exhausts
    # both groups in the first scored round, charging all twelve choices.
    return [
        dict(
            step=143000,
            policy=policy,
            rep=rep,
            seed=seed,
            decision="block",
            truth="block",
            questions=4,
            choices=12,
            rounds=1,
            elapsed_s=0.02 * (rep + 1),
            questions_s=200 / (rep + 1),
            p50_ms=2.5,
            p99_ms=3.97,
            peak_bytes="",
            mismatches=0,
        )
        for policy in ("census", "routed", "uniform", "fixed")
        for rep, seed in enumerate((8100, 8101, 8102))
    ]


class ArcReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ms = np.arange(1.0, 5.0)
        self.lock = self.root / "corrected.json"
        self.sources = {str(step): source(step) for step in report.STEPS}
        self.lock.write_text(json.dumps(self.sources))

        def upstream(step):
            item = source(step)
            binary = {"sha256": item["source_sha256"]}
            export = {"sha256": item["export_sha256"]}
            return {}, "", item["revision"], binary, export

        anchors = patch("scripts.weights.metadata", side_effect=upstream)
        anchors.start()
        self.addCleanup(anchors.stop)
        sizes = patch.multiple(
            report, TEST_IDENTITY="toy", TEST_SIZES=(2, 2), SOURCE_LOCK=self.lock
        )
        sizes.start()
        self.addCleanup(sizes.stop)

    def save(self, step, record):
        answers = self.root / f"step{step}.npz"
        np.savez(answers, **record)
        meta = census(step)
        meta.update(
            correct=int((np.asarray(record["pred"]) == record["truth"]).sum()),
            choices=int(np.sum(record["choices"])),
            source=source(step),
            parameters=2_775_208_960,
            answers_sha256=sha256(answers.read_bytes()).hexdigest(),
        )
        (self.root / f"step{step}.json").write_text(json.dumps(meta))
        return meta

    def test_duplicate_exports_are_allowed_but_repeated_learned_states_are_not(self):
        self.assertEqual(report.corrected_sources(), self.sources)
        self.lock.write_text(json.dumps(dict(list(self.sources.items())[:-1])))
        with self.assertRaisesRegex(ValueError, "eight"):
            report.corrected_sources()
        for key in ("revision", "source_sha256", "file_sha256", "parameters_sha256"):
            changed = source(143000) | {key: source(100000)[key]}
            if key == "parameters_sha256":
                changed["different_parameters"] = 1
            self.lock.write_text(json.dumps(self.sources | {"143000": changed}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "duplicate corrected"):
                report.corrected_sources()
        for change in (
            dict(different_parameters=1),
            dict(different_parameters=389),
            dict(tensors=386),
            dict(parameters=123),
            dict(file_sha256="bad"),
            dict(source_sha256="f" * 64),
            dict(export_sha256="a" * 64),
            dict(export_parameters_sha256="b" * 64),
            dict(different_parameters=False),
        ):
            self.lock.write_text(json.dumps(self.sources | {"100000": source(100000) | change}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.corrected_sources()
        self.lock.write_text('{"100000":{},"100000":{}}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            report.corrected_sources()

    def test_replay_requires_the_corrected_identity_and_the_exact_answer_bytes(self):
        # Metadata checks must run even when the caller omits --timing.
        for step in report.STEPS:
            self.save(step, panel())
        header = self.root / "step100000.json"
        correct = json.loads(header.read_text())
        out = self.root / "report"
        for change in (
            dict(source=None),
            dict(source=source(120000)),
            dict(source=source(100000) | dict(different_parameters=False)),
            dict(parameters=123),
            dict(step=120000),
            dict(split="validation"),
            dict(answers_sha256=None),
            dict(answers_sha256="0" * 64),
        ):
            header.write_text(json.dumps(correct | change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "lock|digest"):
                report.replay(self.root, out)
        header.write_text(json.dumps(correct))
        # A new container with the same semantic arrays still needs a fresh receipt.
        np.savez_compressed(self.root / "step100000.npz", **panel())
        with self.assertRaisesRegex(ValueError, "answer digest"):
            report.replay(self.root, out)
        self.assertFalse(out.exists())

    def test_frozen_suite_and_step_alignment(self):
        self.assertEqual(
            report.STEPS, (100000, 120000, 138000, 139000, 140000, 141000, 142000, 143000)
        )
        for change in (
            dict(sizes=[1, 3]),
            dict(groups=["ARC-Easy", "ARC-Challenge"]),
            dict(identity="another"),
            dict(split="validation"),
            dict(step=120000),
            dict(pred=[-1, 0, 1, 1]),
            dict(pred=[2, 0, 1, 1]),
            dict(pred=[0.5, 0, 1, 1]),
            dict(truth=[0, 0, 1, 2]),
            dict(choices=[1, 3, 5, 2]),
            dict(risk=[0.0, 0.0, 0.0, np.nan]),
            dict(risk=[0.0, 0.0, 0.0, 0.1]),
            dict(risk=[0.0]),
        ):
            with self.subTest(change=change):
                self.save(100000, panel() | change)
                with self.assertRaises(ValueError):
                    report.panel(self.root, 100000)
        for step in report.STEPS:
            self.save(step, panel())
        self.assertEqual(len(report.panels(self.root)), 8)
        for change in (dict(truth=[0, 1, 1, 1]), dict(choices=[2, 5, 3, 2])):
            self.save(100000, panel() | change)
            with self.assertRaisesRegex(ValueError, "disagree"):
                report.panels(self.root)

    def test_census_rechecks_raw_latency_and_metadata(self):
        report.check_census(143000, panel(True), census(), self.ms)
        for k, v in dict(
            step=142000,
            split="validation",
            n=3,
            questions=5,
            choices=13,
            correct=4,
            fingerprint="other",
            direct_questions=0,
            max_loglikelihood_delta=np.nan,
            p50_ms=0.1,
            p99_ms=3.96,
            questions_s=100,
            census_s=-2,
        ).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                report.check_census(143000, panel(True), census() | {k: v}, self.ms)
        for ms in (self.ms[:-1], [1, 2, 3, 5], [0, 2, 3, 4], [np.inf, 2, 3, 4]):
            with self.subTest(ms=ms), self.assertRaises(ValueError):
                report.check_census(143000, panel(True), census(), np.asarray(ms, dtype=float))
        # Throughput still agrees, but the four disjoint intervals no longer fit.
        with self.assertRaisesRegex(ValueError, "trace"):
            report.check_census(
                143000, panel(True), census() | dict(census_s=0.008, questions_s=500), self.ms
            )

    def test_replay_separates_a_recovery_from_a_lost_answer(self):
        # The final update repairs item 0 and loses item 1 in the same task.
        # All accuracies are flat, yet retention fails on that task.
        for step in report.STEPS:
            record = panel(True)
            if step == 143000:
                record["pred"][:2] = [0, 1]
            self.save(step, record)
        out = self.root / "report"
        with redirect_stdout(StringIO()):
            report.replay(self.root, out)
        summary = json.loads((out / "summary.json").read_text())
        for period, edges in (("all", 7), ("late", 5)):
            net, retention = summary[period + "_net"], summary[period + "_retention"]
            self.assertEqual((net["candidates"], retention["candidates"]), (edges, edges))
            self.assertEqual((net["blocked"], retention["blocked"]), (0, 1))
            self.assertEqual((net["fixed"]["questions"], net["fixed"]["choices"]), (4, 12))
            self.assertEqual(
                (retention["fixed"]["questions"], retention["fixed"]["choices"]), (3, 10)
            )
        with (out / "comparisons.csv").open(newline="") as f:
            comparisons = list(csv.DictReader(f))
        self.assertEqual(len(comparisons), 14)
        last = comparisons[-2]
        self.assertEqual(
            [last[k] for k in ("lost", "recovered", "net", "retention")],
            ["1", "1", "ship", "block"],
        )
        with (out / "trials.csv").open(newline="") as f:
            trials = list(csv.DictReader(f))
        self.assertEqual(len(trials), 7 * (5 + 4) * 32)
        self.assertTrue(all(r["truth"] == r["decision"] for r in trials))

    def test_benchmark_rejects_unpaired_or_inconsistent_rows(self):
        rows = benchmark()

        def check(candidate, cpu=True):
            report.check_benchmark(143000, candidate, panel(), panel(True), cpu)

        check(rows[::-1])
        check([r | dict(peak_bytes="1024") for r in rows], cpu=False)
        with self.assertRaisesRegex(ValueError, "GPU"):
            check(rows, cpu=False)
        with self.assertRaisesRegex(ValueError, "latency"):
            # A median of 12 ms across four calls requires at least 24 ms.
            check([rows[0] | dict(p50_ms=12, p99_ms=15), *rows[1:]])
        for broken in (rows[3:], rows[1:], rows + rows[:1], [rows[1], *rows[1:]]):
            with self.assertRaisesRegex(ValueError, "paired"):
                check(broken)
        for k, v in dict(
            policy="ranked",
            step=100000,
            rep=3,
            seed=8101,
            mismatches=1,
            truth="ship",
            decision="ship",
            rounds=2,
            choices=11,
            questions=3,
            elapsed_s="nan",
            questions_s=20,
            p50_ms=4,
            p99_ms="inf",
            peak_bytes=100,
        ).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                check([*rows[:3], rows[3] | {k: v}, *rows[4:]])

    def test_required_final_step_and_optional_retiming(self):
        out = self.root / "report"
        for step in report.STEPS:
            self.save(step, panel(step == 143000))
            np.savez(self.root / f"latency-{step}.npz", ms=self.ms)
        report.timing(self.root, out)
        with (out / "census.csv").open(newline="") as f:
            for line in csv.DictReader(f):
                self.assertEqual(json.loads(line["source"]), self.sources[line["step"]])
        self.assertFalse((out / "timing.csv").exists())
        with self.assertRaisesRegex(ValueError, "143000"):
            report.timing(self.root, out, require_bench=True)
        report.table(self.root / "bench-143000.csv", benchmark())
        report.timing(self.root, out, require_bench=True)
        with (out / "timing.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["method"] for r in rows], ["census", "fixed", "routed", "uniform"])
        for r in rows:
            self.assertEqual((r["reps"], r["peak_bytes"], r["elapsed_s"]), ("3", "", "0.04"))
        (self.root / "bench-100000.csv").touch()
        with self.assertRaisesRegex(ValueError, "predecessor"):
            report.timing(self.root, out, require_bench=True)
