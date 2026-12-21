"""Small synthetic three-choice panels for comparing two SCALE executions."""

from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import scale_compare as compare
import verify_scale as check


def panel(root, device, seconds):
    # Each task exhausts its 64 items at the pilot. The correct choice is 2.
    # Choice 0 wins by length normalization despite a lower raw score than 1.
    scores = [[-1.0, -0.8, -2.0] for _ in range(128)]
    data = dict(
        size="70m", hardware=device, versions=dict.fromkeys(check.VERSIONS, "fixture"),
        identity=check.arc.IDENTITY, revision="f" * 40,
        state=dict(parameters=76, elements=70_426_624, sha256="a" * 64),
        lengths=[[2, 1, 1] for _ in scores], likelihoods=scores, predictions=[0] * 128,
        direct=[dict(id=i, values=scores[i]) for i in (127 * j // 11 for j in range(12))],
        runs=[],
    )
    folder = root / "scale"
    folder.mkdir(parents=True)
    with (folder / "screens.csv").open("w", encoding="ascii", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(check.SCREEN)
        for rep in range(32):
            seed = 156000 + rep
            for method in ("uniform", "routed"):
                rows.writerow(["70m", rep, method, seed, "block", 128, 384, 1])
            if rep >= 3:
                continue
            pilot = check.permutation(seed, 0) + check.permutation(seed, 1)
            for method in check.METHODS[rep:] + check.METHODS[:rep]:
                census = method == "census"
                data["runs"].append(dict(
                    rep=rep, seed=seed, method=method, decision="block",
                    reason="census" if census else "count", questions=128, choices=384,
                    batches=[list(range(128)) if census else pilot], predictions=[0] * 128,
                    seconds=seconds, peak_bytes=seconds * 1024, peak_kib=seconds * 8,
                ))
    return data


def save(root, data):
    with gzip.open(root / "scale" / "70m.json.gz", "wt", encoding="utf8") as f:
        json.dump(data, f)


class CrossRun(unittest.TestCase):
    def test_comparison_accepts_new_clocks_but_detects_another_wrong_answer(self):
        def calibration(folder):
            meta = dict.fromkeys(check.VERSIONS, "fixture") | {"device": folder.parent.name}
            return bytes([1]) * 128, bytes([2]) * 128, bytes([3]) * 128, meta

        ref = {"pred": bytes([2]) * 128}
        with (
            TemporaryDirectory() as tmp,
            patch.object(check, "SIZES", ("70m",)),
            patch.object(check.arc, "SIZES", (64, 64)),
            patch.object(check, "calibration", calibration),
            patch.object(check, "pins", return_value={"70m": "f" * 40}),
            patch.object(compare, "reference", return_value=ref),
        ):
            old, new = Path(tmp) / "first", Path(tmp) / "second"
            save(old, panel(old, "first", 1))
            data = panel(new, "second", 2)
            data["likelihoods"][1][0] = -1.1
            save(new, data)
            compare.compare(old, new)
            with self.assertRaisesRegex(ValueError, "distinct"):
                compare.compare(old, old)
            with patch.object(compare, "reference", side_effect=[ref, {"pred": bytes(128)}]):
                with self.assertRaisesRegex(ValueError, "reference pred"):
                    compare.compare(old, new)

            # The different wrong answer leaves every hit bit, bill and verdict intact.
            changed = deepcopy(data)
            changed["likelihoods"][1][1] = -0.2
            changed["predictions"][1] = 1
            for trial in changed["runs"]:
                trial["predictions"][trial["batches"][0].index(1)] = 1
            save(new, changed)
            with self.assertRaisesRegex(ValueError, "predictions at question 1"):
                compare.compare(old, new)
            changed["predictions"][1] = 0
            save(new, changed)
            with self.assertRaisesRegex(ValueError, "normalized answer at 1"):
                compare.compare(old, new)

    def test_state_input_lengths_and_order_are_exact(self):
        with TemporaryDirectory() as tmp, patch.object(check.arc, "SIZES", (64, 64)):
            old = panel(Path(tmp), "fixture", 1)
        for key, value in (
            ("revision", "e" * 40),
            ("identity", "c" * 64),
            ("state", old["state"] | {"sha256": "b" * 64}),
            ("lengths", [[3, 1, 1]] + old["lengths"][1:]),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare.candidate("70m", old, old | {key: value})
        for batches in ([[1, 0, *range(2, 128)]], [[0], list(range(1, 128))]):
            changed = deepcopy(old)
            changed["runs"][0]["batches"] = batches
            with self.assertRaisesRegex(ValueError, "batches in trial 0"):
                compare.candidate("70m", old, changed)


if __name__ == "__main__":
    unittest.main()
