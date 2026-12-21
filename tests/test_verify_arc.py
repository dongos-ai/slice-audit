"""Offline integrity checks on a warm census and miniature cold transcripts."""

import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import verify_arc as arc
import verify_chains


class Replica(unittest.TestCase):
    def setUp(self):
        self.original = arc.ROOT / "results" / "arc"
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repeat = Path(tmp.name)
        for name in ("step143000.json", "step143000.npz", "latency-143000.npz"):
            (self.repeat / name).write_bytes((arc.ROOT / "results" / "replica" / name).read_bytes())

    def test_repeat_requires_matching_inputs_answers_and_environment(self):
        arc.replica(self.original, self.repeat)
        log = self.repeat / "step143000.json"
        meta = arc.read(log)
        for field, value in (
            ("step", 142000), ("device", "other GPU"), ("direct_questions", 11),
            ("fingerprint", "0" * 64), ("answers_sha256", "0" * 64), ("correct", 1783),
            ("max_loglikelihood_delta", 0.2), ("initialization_s", -1), ("questions_s", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                log.write_text(json.dumps(meta | {field: value}), encoding="utf8")
                arc.replica(self.original, self.repeat)
        log.write_text(json.dumps(meta), encoding="utf8")
        answers = self.repeat / "step143000.npz"
        # ZIP readers can ignore trailing bytes. The claim covers the entire file.
        answers.write_bytes(answers.read_bytes() + b"extra")
        with self.assertRaisesRegex(ValueError, "replica answer bytes"):
            arc.replica(self.original, self.repeat)

    def test_repeat_requires_its_own_consistent_latency_trace(self):
        log = "step143000.json"
        latency = "latency-143000.npz"
        (self.repeat / latency).write_bytes((self.original / latency).read_bytes())
        with self.assertRaisesRegex(ValueError, "census latency"):
            arc.replica(self.original, self.repeat)
        # A wholesale copy satisfies every within-run timing check in isolation.
        (self.repeat / log).write_bytes((self.original / log).read_bytes())
        with self.assertRaisesRegex(ValueError, "reused the original"):
            arc.replica(self.original, self.repeat)


class Warm(unittest.TestCase):
    def test_last_census_and_twelve_warm_measurements(self):
        folder = arc.ROOT / "results" / "arc"
        with patch.object(arc, "STEPS", (142000, 143000)), patch.object(arc, "check_table") as table:
            panels, choices = arc.census(folder)
        self.assertEqual(sum(panels[143000]["hits"]), 1784)
        self.assertEqual(table.call_args.args[1][0]["choices"], 14188)
        rows = arc.warm(folder, choices, "ship", panels=panels)
        self.assertEqual({r["method"]: r["questions"] for r in rows}, {
            "census": 3548, "uniform": 1920, "fixed": 1792, "routed": 832,
        })
        original = arc.rows(folder / "bench-143000.csv")
        for field in ("questions_s", "choices", "seed", "p99_ms"):
            bad = [original[0] | {field: "0"}, *original[1:]]
            with self.subTest(field=field), patch.object(arc, "rows", return_value=bad):
                with self.assertRaises(ValueError):
                    arc.warm(folder, choices, "ship", panels=panels)

    def test_warm_verdict_and_plausible_charge_mutations(self):
        folder = arc.ROOT / "results" / "arc"
        with patch.object(arc, "STEPS", (142000, 143000)), patch.object(arc, "check_table"):
            panels, choices = arc.census(folder)
        original = arc.rows(folder / "bench-143000.csv")
        for method, change in (
            ("fixed", {"decision": "block"}),
            ("uniform", {"decision": "block"}),
            ("routed", {"decision": "block"}),
            ("fixed", {"choices": "4607"}),  # Feasible for 1,152 IDs, wrong for this draw.
            ("uniform", {"rounds": "20"}),
        ):
            bad = [
                row | change if row["policy"] == method and row["rep"] == "0" else row
                for row in original
            ]
            with self.subTest(method=method, change=change), patch.object(arc, "rows", return_value=bad):
                with self.assertRaisesRegex(ValueError, "warm seeded replay"):
                    arc.warm(folder, choices, "ship", panels=panels)

    def test_two_gates_on_the_same_predictions(self):
        before = bytes([1] * 10 + [0] * 10 + [1])
        after = bytes([1] * 9 + [0] * 9 + [1, 1, 1])
        panels = {140000: {"hits": before}, 141000: {"hits": after}}
        with patch.object(arc, "SIZES", (20, 1)):
            task, _ = arc.comparisons(panels)
        self.assertEqual((task["lost"], task["recovered"]), (1, 2))
        self.assertEqual((task["net"], task["retention"]), ("ship", "block"))


def trace(keys, *, duplicate=False, wrong=False):
    """Write four tiny primitive NPY vectors without dependency on NumPy."""
    data = BytesIO()
    ids = list(range(6)) * len(keys)
    pred = [0] * len(ids)
    if duplicate:
        ids[0] = ids[1]
    if wrong:
        pred[-1] = 1
    with ZipFile(data, "w") as archive:
        for name, values in dict(step=keys, width=[6]*len(keys), ids=ids, pred=pred).items():
            desc, fmt = ("|u1", "B") if name == "pred" else ("<i4", "i")
            header = repr(dict(descr=desc, fortran_order=False, shape=(len(values),))).encode()
            header += b" " * (-(11 + len(header)) % 64) + b"\n"
            archive.writestr(
                name + ".npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
                + struct.pack(f"<{len(values)}{fmt}", *values),
            )
    return data.getvalue()


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ScoredReference(unittest.TestCase):
    def test_rebuild_all_trial_summaries_and_reject_mutations(self):
        folder = arc.ROOT / "results" / "arc"
        panels, choices = arc.census(folder)
        report = arc.scored_trials(folder, panels, choices)
        self.assertEqual(report["all_retention"]["blocked"], 4)
        self.assertEqual(report["late_retention"]["blocked"], 2)
        self.assertEqual(report["late_net"]["routed"]["questions"], 955.03125)
        original = arc.rows(folder / "trials.csv")
        self.assertEqual(len(original), 2016)
        for mutation in (
            original[1:],
            [original[1], original[0], *original[2:]],
            [*original, original[0]],
            [original[0] | {"truth": "block"}, *original[1:]],
            [original[0] | {"choice_calls": "6"}, *original[1:]],
            [original[0] | {"decision": "block", "reason": "count"}, *original[1:]],
        ):
            with patch.object(arc, "rows", return_value=mutation):
                with self.assertRaises(ValueError):
                    arc.scored_trials(folder, panels, choices)
        report["late_net"]["routed"]["false_blocks"] += 1
        with patch.object(arc, "read", return_value=report):
            with self.assertRaisesRegex(ValueError, "false_blocks"):
                arc.scored_trials(folder, panels, choices)

    def test_exact_draws_on_opposite_retention_truths(self):
        folder = arc.ROOT / "results" / "arc"
        panels, choices = arc.census(folder)
        selected = {12310003, 12310004, 14633003}
        observed = set()
        for r in arc.rows(folder / "trials.csv"):
            seed = int(r["seed"])
            if seed not in selected:
                continue
            result = arc.draw(
                arc.SIZES, panels[int(r["reference"])], panels[int(r["candidate"])],
                choices, r["rule"], r["policy"], seed,
            )
            observed.add((r["rule"], r["policy"], seed))
            with self.subTest(rule=r["rule"], policy=r["policy"], seed=seed):
                self.assertEqual({k: str(x) for k, x in result.items()}, {k: r[k] for k in result})
        self.assertEqual(len(observed), 27)

    def test_focused_extension_bills_both_pilots_and_one_tail(self):
        sizes = (200, 200)
        old = dict(hits=bytes([1]) * 400, risk=[0.0] * 400)
        # Stable ties put four losses in the pilot. Seven more in the next
        # 72 questions prove a block on the first task.
        bad = {*range(4), *range(128, 135)}
        new = dict(hits=bytes(q not in bad for q in range(400)))
        bill = arc.draw(sizes, old, new, [4] * 400, "retention", "focused", 1)
        self.assertEqual(
            bill, dict(decision="block", reason="count", questions=328, choice_calls=1312, rounds=2)
        )

    def test_exact_rejects_consistently_repriced_short_run(self):
        # Both tasks clear by census in the first round for all nine arms.
        panels = {k: dict(hits=bytes([1]) * 4, risk=[0.] * 4) for k in (138000, 139000)}
        ledger = [
            dict(
                reference=138000, candidate=139000, late=1, rule=rule, policy=method,
                seed=190003 + 139000 * 101 + rep, truth="ship", decision="ship",
                reason="all_clear", questions=4, choice_calls=16, rounds=1, eligible=4,
            )
            for rule, methods in arc.POLICIES.items() for method in methods for rep in range(32)
        ]
        with TemporaryDirectory() as tmp, patch.object(arc, "SIZES", (2, 2)):
            folder = Path(tmp)
            choices = bytes([4] * 4)

            def save():
                table(folder / "trials.csv", ledger)
                summary = json.dumps(arc.trial_summary(ledger))
                (folder / "summary.json").write_text(summary, encoding="utf8")

            save()
            arc.scored_trials(folder, panels, choices, exact=True)
            ledger[0].update(questions=3, choice_calls=12)
            save()
            arc.scored_trials(folder, panels, choices)
            with self.assertRaisesRegex(ValueError, "questions"):
                arc.scored_trials(folder, panels, choices, exact=True)


class Cold(unittest.TestCase):
    def setUp(self):
        self.keys = (138000, 139000, 140000)
        self.choices = bytes([4] * 6)
        self.panels = {k: dict(pred=bytes(6), hits=bytes([1])*6, digest=str(k)) for k in self.keys}
        for fixture in (
            patch.multiple(arc, SIZES=(3, 3), MODELS=self.keys),
            patch.object(verify_chains, "SIZES", (3, 3)),
        ):
            fixture.start()
            self.addCleanup(fixture.stop)
        self.stats = dict(
            rep=0, policy="fresh", questions=18, choices=72, submissions=3, loads=3,
            reused=6, unused=0, truth="ship ship", decisions="ship ship",
            false_clear=0, false_block=0,
        )

    def test_prediction_and_request_mutations(self):
        for mutation in (dict(duplicate=True), dict(wrong=True)):
            with ZipFile(BytesIO(trace(self.keys, **mutation))) as z, self.assertRaises(ValueError):
                arc.transcript(z, self.stats, self.panels, self.choices)
        with ZipFile(BytesIO(trace(self.keys))) as z, self.assertRaisesRegex(ValueError, "charges"):
            arc.transcript(z, self.stats | {"reused": 0}, self.panels, self.choices)

    def test_windows_charge_prefetch_once(self):
        sizes = (576, 128)
        panels = {k: {"hits": bytes([1])*sum(sizes)} for k in self.keys}
        with patch.object(arc, "SIZES", sizes), patch.object(verify_chains, "SIZES", sizes):
            bought, reused, unused, votes = arc.purchases(panels, 0, "shared", "ship ship")
        self.assertEqual(votes, "ship ship")
        self.assertGreater(unused, 0)
        self.assertEqual(reused, len(bought[self.keys[-1]]))
        self.assertEqual(sum(map(len, bought.values())), 3 * reused + unused)

    def test_three_rotations_and_paired_not_pooled_median(self):
        work, timed = [], []
        times = {"census": (20, 20, 20), "fresh": (10, 8, 20), "shared": (9, 10, 12)}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "runs"
            folder.mkdir()
            for rep in range(32):
                for policy in arc.ARMS[rep%3:] + arc.ARMS[:rep%3]:
                    row = self.stats | dict(rep=rep, policy=policy, reused=0 if policy=="census" else 6)
                    work.append(row)
                    if rep >= 3:
                        continue
                    name = folder / f"{rep}-{policy}"
                    raw = trace(self.keys)
                    name.with_suffix(".npz").write_bytes(raw)
                    elapsed = times[policy][rep]
                    start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=len(timed))
                    meta = row | dict(
                        started=start.isoformat(), finished=(start+timedelta(seconds=elapsed)).isoformat(),
                        identity=arc.IDENTITY, loaded=[[k,str(k)] for k in self.keys], load_s=[1,1,1],
                        elapsed_s=elapsed, peak_bytes=123, host_peak_kib=456,
                        transcript_sha256=sha256(raw).hexdigest(), device="test", torch="1",
                        cuda="2", lm_eval="3", transformers="4", numpy="5",
                    )
                    name.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
                    timed.append(row | dict(
                        elapsed_s=elapsed, model_s=3, peak_bytes=123, host_peak_kib=456,
                        questions_s=18/elapsed, mismatches=0,
                    ))
            table(root / "work.csv", work)
            table(root / "timings.csv", timed)
            flat = {k: dict(median_reduction=0., wins=0, total=32) for k in ("fresh", "census")}
            summary = dict(questions=flat, choices=flat, elapsed_s=dict(
                fresh=dict(median_reduction=0.1, wins=2, total=3),
                census=dict(median_reduction=0.5, wins=3, total=3),
            ))
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            report = arc.chains(root, self.panels, self.choices, "ship ship")
            self.assertAlmostEqual(report["elapsed_s"]["fresh"]["median_reduction"], 0.1)

            # A copy of the primary rotation has perfect transcript agreement,
            # independent clock consistency and the wrong cross-series chronology.
            attempt = root / "attempt"
            earlier = attempt / "runs"
            earlier.mkdir(parents=True)
            for path in folder.iterdir():
                if path.name.startswith(("0-", "1-")):
                    (earlier / path.name).write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "restart"):
                arc.chains(root, self.panels, self.choices, "ship ship", attempt=attempt)
            for path in earlier.glob("*.json"):
                record = json.loads(path.read_text(encoding="utf8"))
                for field in ("started", "finished"):
                    instant = datetime.fromisoformat(record[field]) - timedelta(days=1)
                    record[field] = instant.isoformat()
                path.write_text(json.dumps(record), encoding="utf8")
            self.assertEqual(
                arc.chains(root, self.panels, self.choices, "ship ship", attempt=attempt), report
            )

            meta["loaded"][0][1] = "wrong"
            name.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "model loads"):
                arc.chains(root, self.panels, self.choices, "ship ship")
            table(root / "work.csv", [work[1], work[0], *work[2:]])
            with self.assertRaisesRegex(ValueError, "rotation"):
                arc.chains(root, self.panels, self.choices, "ship ship")


if __name__ == "__main__":
    unittest.main()
