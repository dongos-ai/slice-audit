"""Tiny synthetic ARC screens. No downloaded inputs, GPU or NumPy required."""

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_arc as arc
import verify_scale as check
from scripts import scale_view


class Answers(unittest.TestCase):
    def test_normalized_first_tie_and_direct_agreement(self):
        choices = bytes([2] * 12)
        data = dict(
            lengths=[[4, 2]] * 12,
            likelihoods=[[-2.0, -1.0]] * 12,
            predictions=[0] * 12,
            direct=[{"id": i, "values": [-2.0, -1.0]} for i in range(12)],
        )
        self.assertEqual(check.predictions(data, choices), [0] * 12)
        for values in ([-2.01, -1.0], [-1.94, -1.0], [float("nan"), -1.0]):
            data["direct"][7]["values"] = values
            with self.assertRaises(ValueError):
                check.predictions(data, choices)
        data["direct"][7] = {"id": 8, "values": [-2.0, -1.0]}
        with self.assertRaisesRegex(ValueError, "direct question"):
            check.predictions(data, choices)
        data["predictions"][0] = False
        with self.assertRaisesRegex(ValueError, "normalized answer"):
            check.predictions(data, choices)

    def test_inclusive_local_boundaries_and_fallback(self):
        reference = bytes([1]) * 3548
        candidate = bytearray(reference)
        candidate[:35] = bytes(35)
        candidate[1172:1243] = bytes(71)
        at = check.score(reference, candidate)
        self.assertEqual((at["decision"], at["slack"]), ("ship", (0, 0)))
        candidate[1243] = 0
        self.assertEqual(check.score(reference, candidate)["decision"], "block")
        self.assertEqual(check.smallest(dict.fromkeys(check.SIZES, "block")), "2.8b")

    def test_selection_can_agree_despite_candidate_errors(self):
        truth = dict.fromkeys(check.SIZES, "ship")
        truth["70m"] = "block"
        rows = {
            (size, rep, "uniform"): dict(decision=vote, questions=128, choices=512)
            for size, vote in truth.items()
            for rep in range(32)
        }
        rows["410m", 0, "uniform"]["decision"] = "block"
        rows["70m", 1, "uniform"]["decision"] = "ship"
        rows["160m", 2, "uniform"]["decision"] = "block"
        stats = check.decisions(rows, truth, "uniform")
        self.assertEqual((stats["false_clear"], stats["false_block"]), (1, 2))
        self.assertEqual(stats["error_screens"], 3)
        self.assertEqual(stats["wrong_reps"], [1, 2])
        self.assertEqual(stats["selected"][:3], ["160m", "70m", "410m"])
        self.assertEqual(stats["draws"][0]["false_block"], ["410m"])
        self.assertEqual(stats["draws"][1]["false_clear"], ["70m"])
        self.assertEqual(stats["draws"][2]["false_block"], ["160m"])
        self.assertEqual(stats["draws"][0]["questions"], 640)
        self.assertEqual(stats["draws"][0]["choices"], 2560)
        self.assertEqual(stats["questions"], 32 * 640)
        self.assertEqual(stats["choices"], 32 * 2560)

    def test_transcript_keeps_the_reference_and_counts_multiple_errors_once(self):
        truth = dict.fromkeys(check.SIZES, "block")
        truth["160m"] = "ship"
        rows = {
            (size, rep, method): dict(decision=vote, questions=128, choices=512)
            for size, vote in truth.items()
            for rep in range(32)
            for method in check.METHODS[1:]
        }
        rows["160m", 0, "routed"]["decision"] = "block"
        rows["70m", 31, "uniform"]["decision"] = "ship"
        rows["160m", 31, "uniform"]["decision"] = "block"
        rows["1.4b", 31, "uniform"].update(questions=256, choices=1024)
        methods = {m: check.decisions(rows, truth, m) for m in check.METHODS[1:]}
        self.assertEqual(methods["routed"]["selected"][0], "2.8b")
        self.assertEqual(methods["uniform"]["error_screens"], 1)
        last = methods["uniform"]["draws"][-1]
        self.assertEqual(last["selected"], "70m")
        self.assertEqual((last["questions"], last["choices"]), (768, 3072))
        self.assertEqual(last["candidates"]["1.4b"], rows["1.4b", 31, "uniform"])
        output = list(check.transcript(dict(methods=methods, smallest="160m")))
        self.assertEqual(len(output), 3 + 2 * 32)
        self.assertEqual(
            output[4].split(), ["0", "routed", "2.8b", "wrong", "640", "2,560", "-", "/", "160m"]
        )
        self.assertEqual(
            output[-2].split(),
            ["31", "uniform", "70m", "wrong", "768", "3,072", "70m", "/", "160m"],
        )
        for bad in (dict(decision="unknown"), dict(questions=True), dict(choices=-2)):
            key = "70m", 0, "uniform"
            with self.assertRaisesRegex(ValueError, "invalid vote or bill"):
                check.decisions(rows | {key: rows[key] | bad}, truth, "uniform")

    def test_paired_clock_totals_before_ratios_and_median(self):
        times = {"small": ([1, 1, 1], [2, 2, 2]), "large": ([9, 1, 3], [6, 4, 0.5])}
        rows = {
            size: {
                (i, m): {"seconds": t}
                for m, values in zip(("u", "r"), pair)
                for i, t in enumerate(values)
            }
            for size, pair in times.items()
        }
        result = check.timing(rows, tuple(times), "r", "u")
        self.assertEqual(result["wins"], 2)
        self.assertAlmostEqual(result["median"], 0.2)
        self.assertEqual(result["savings"][1:], [-2, 0.375])


class Requests(unittest.TestCase):
    def test_permutation_entropy_task_offsets_and_mask_rejection(self):
        with (
            patch.object(arc, "SIZES", (3, 3)),
            patch.object(check, "pcg_words", return_value=iter((3, 1, 0))) as stream,
        ):
            # Discard masked index 3. Swap index 2 with 1 and then 1 with 0.
            self.assertEqual(check.permutation(42, 1), [5, 3, 4])
            stream.assert_called_once_with((1 << 64) + (1 << 32) + 42, 0)

    def test_routing_uses_only_other_task_and_keeps_pilot_prefix(self):
        # Nine flips on task 0 route task 1 to the unsplit order. The other
        # pilot is unchanged, so the next task-0 chunk is one stratum only.
        prior = bytes([1, 0] * 192)
        current = bytearray(prior)
        for i in range(9):
            current[i] ^= 1
        pilot = [*range(64), *range(192, 256)]
        second = [*range(64, 192, 2), *range(256, 320)]
        row = dict(
            seed=1, method="routed", decision="ship", reason="all_clear", batches=[pilot, second]
        )

        def order(seed, g):
            return list(range(g * 192, (g + 1) * 192))

        with patch.object(arc, "SIZES", (192, 192)), patch.object(check, "permutation", order):
            check.sequential(row, prior, current)
            with self.assertRaisesRegex(ValueError, "cell prefix"):
                check.sequential(row | {"method": "uniform"}, prior, current)
            second[0], second[1] = second[1], second[0]
            with self.assertRaisesRegex(ValueError, "cell prefix"):
                check.sequential(row, prior, current)
            pilot.reverse()
            with self.assertRaisesRegex(ValueError, "pilot order"):
                check.sequential(row, prior, current)

    def test_census_requires_exact_order_matching_answers_and_unrepeated_ids(self):
        row = dict(
            method="census",
            decision="ship",
            reason="census",
            questions=3,
            choices=10,
            batches=[[0, 1, 2]],
            predictions=[0, 1, 0],
        )
        args = ([0, 1, 0], [3, 3, 4], None, None, "ship")
        check.trial(row, *args)
        for mutation in (
            dict(batches=[[2, 1, 0]]),
            dict(batches=[[0], [1, 2]]),
            dict(batches=[[0, 1, 1]]),
            dict(batches=[[False, 1, 2]]),
            dict(predictions=[0, 1, 2]),
            dict(choices=11),
            dict(decision="block"),
        ):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check.trial(row | mutation, *args)


def fixture(size, revision):
    """Two 64-item tasks always finish at the pilot in this synthetic panel."""
    d, layers = check.SHAPES[size]
    elements = 2 * d * 50304 + 2 * d
    elements += layers * (4 * d + (d + 1) * (3 * d + d + 4 * d) + (4 * d + 1) * d)
    state = dict(parameters=4 + 12 * layers, elements=elements, sha256=revision[0] * 64)
    pred = [int(size == "70m" and i < 2) for i in range(128)]
    values = [[-3.0, -1.0] if p else [-1.0, -3.0] for p in pred]
    direct = [{"id": i, "values": values[i]} for i in (127 * j // 11 for j in range(12))]
    vote = "block" if size == "70m" else "ship"
    runs, screens = [], []
    for rep in range(32):
        seed = 156000 + 100 * check.SIZES.index(size) + rep
        if rep < 3:
            order = check.permutation(seed, 0) + check.permutation(seed, 1)
            for method in check.METHODS[rep:] + check.METHODS[:rep]:
                census = method == "census"
                ids = list(range(128)) if census else order
                runs.append(
                    dict(
                        rep=rep,
                        method=method,
                        seed=seed,
                        seconds=1.0,
                        peak_bytes=123,
                        peak_kib=45,
                        decision=vote,
                        reason="census" if census else "count" if vote == "block" else "all_clear",
                        questions=128,
                        choices=256,
                        batches=[ids],
                        predictions=[pred[i] for i in ids],
                    )
                )
        for method in ("uniform", "routed"):
            screens.append([size, rep, method, seed, vote, 128, 256, 1])
    doc = dict(
        size=size,
        revision=revision,
        identity=arc.IDENTITY,
        state=state,
        hardware="fixture",
        versions=dict.fromkeys(check.VERSIONS, "test"),
        likelihoods=values,
        predictions=pred,
        lengths=[[1, 1]] * 128,
        direct=direct,
        runs=runs,
    )
    return doc, screens


class ScreenArchive(unittest.TestCase):
    def test_end_to_end_panel_and_tampered_screen(self):
        prior = bytes([1]) * 128
        meta = dict.fromkeys(check.VERSIONS, "test") | dict(device="fixture")
        cal = prior, bytes(128), bytes([2]) * 128, meta
        pins = {s: str(i) * 40 for i, s in enumerate(check.SIZES)}
        with (
            TemporaryDirectory() as tmp,
            patch.object(check, "calibration", return_value=cal),
            patch.object(check, "pins", return_value=pins),
            patch.object(arc, "SIZES", (64, 64)),
        ):
            folder = Path(tmp) / "scale"
            folder.mkdir()
            rows = [check.SCREEN]
            for size, revision in pins.items():
                doc, screen = fixture(size, revision)
                with gzip.open(folder / f"{size}.json.gz", "wt", encoding="utf8") as stream:
                    json.dump(doc, stream)
                rows.extend(screen)

            def save():
                with (folder / "screens.csv").open("w", encoding="utf8", newline="") as f:
                    csv.writer(f).writerows(rows)

            save()
            result = check.verify(tmp)
            self.assertEqual(result["smallest"], "160m")
            self.assertEqual(result["methods"]["routed"]["wrong_reps"], [])
            self.assertEqual(set(result["timing"]), {"all", "ship", "block"})
            page = scale_view.dataset(tmp)
            for method in ("uniform", "routed"):
                self.assertEqual(page["draws"][method], result["methods"][method]["draws"])
                self.assertEqual([d["rep"] for d in page["draws"][method]], list(range(32)))
                self.assertTrue(all(d["selected"] == "160m" for d in page["draws"][method]))
            rows[1][4] = "ship"
            save()
            with self.assertRaisesRegex(ValueError, "timed screen"):
                check.verify(tmp)
            rows[1][4] = "block"
            rows[-1][4] = "block"
            save()
            with self.assertRaisesRegex(ValueError, "full census"):
                check.verify(tmp)
            rows[-1][4] = "ship"
            rows[-1][3] += 1
            save()
            with self.assertRaisesRegex(ValueError, "screen order"):
                check.verify(tmp)

    def test_candidate_geometry_and_trial_order(self):
        with patch.object(arc, "SIZES", (64, 64)):
            data, _ = fixture("70m", "a" * 40)
        self.assertEqual(data["state"]["elements"], 70_426_624)
        meta = data["versions"] | dict(device="fixture")
        data["state"]["elements"] += 1
        with self.assertRaisesRegex(ValueError, "layout"):
            check.identity(data, "70m", data["revision"], meta)
        data["runs"].reverse()
        with self.assertRaisesRegex(ValueError, "trial rotation"):
            check.timed(data, None, None, None, None)


if __name__ == "__main__":
    unittest.main()
