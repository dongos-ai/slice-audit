"""Exercise the online guardrails without a model, CUDA or network access."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scripts.arc import checked_predictions, verify_sample
from scripts.artifacts import ensure
from src.harness import LiveChoices, Question, check_tokenization


class HarnessTest(unittest.TestCase):
    def setUp(self):
        self.item = Question("A/q", "Question: X\nAnswer:", ("yes", "no"), 0)

    def test_prefix_and_context(self):
        def model(rows):
            def tokenize(texts, **kwargs):
                self.assertEqual(texts[1], texts[0] + " yes")
                self.assertFalse(kwargs["truncation"])
                return {"input_ids": rows}

            return SimpleNamespace(tokenizer=tokenize, max_length=3)

        self.assertEqual(check_tokenization(model([[1], [1, 2], [1, 2, 3]]), [self.item]), 3)
        for rows in ([[1], [1, 2], [2, 2]], [[1], [1], [1, 2]], [[1], [1, 2], [1, 2, 3, 4]]):
            with self.assertRaises(ValueError):
                check_tokenization(model(rows), [self.item])

    def test_likelihood_winner_and_nonfinite(self):
        x = np.array([-2.9, -2.0])
        self.assertLess(verify_sample(0, x, x + 0.001, self.item.choices), 0.002)
        for pred, values in [(1, x), (0, x + 0.15), (0, np.array([np.nan, -2.0])), (0, x[:1])]:
            with self.assertRaises(ArithmeticError):
                verify_sample(pred, x, values, self.item.choices)

    def test_unique_charge(self):
        reader = LiveChoices(None, [self.item] * 3)
        with patch("src.harness.evaluate_question", return_value=(1, -0.12, [-2.0, -1.0])) as fn:
            self.assertEqual(reader([0, 2]).tolist(), [True, True])
            for bad in ([0], [-1], [3]):
                with self.assertRaises(ValueError):
                    reader(bad)
            self.assertEqual((reader.calls, reader.choices, fn.call_count), (2, 4, 2))

    def test_stale_reference_rejected(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            truth = np.array([0, 1])
            choices = np.array([2, 3])
            params = dict(
                truth=truth,
                choices=choices,
                identity="suite",
                groups=["A", "B"],
                sizes=[1, 1],
                pred=[0, 0],
            )
            meta = dict(
                step=1, split="test", n=2, questions=2, choices=5, fingerprint="suite", correct=1
            )

            def put(data, info):
                np.savez(folder / "step1.npz", **data)
                tag = {"revision": "test"}
                locked = folder / "source.json"
                locked.write_text(json.dumps({"1": tag}))
                info = {
                    "source": tag,
                    "answers_sha256": hashlib.sha256(
                        (folder / "step1.npz").read_bytes()
                    ).hexdigest(),
                    **info,
                }
                (folder / "step1.json").write_text(json.dumps(info))
                with patch("scripts.arc.DERIVED", locked), patch("scripts.arc.validate"):
                    return checked_predictions(
                        folder, 1, [1, 1], ["A", "B"], "suite", truth, choices
                    )

            self.assertEqual(put(params, meta).tolist(), [0, 0])
            for key, value in [
                ("truth", [1, 0]),
                ("groups", ["B", "A"]),
                ("identity", "other"),
                ("choices", [3, 2]),
                ("sizes", [2, 0]),
                ("pred", [0, 3]),
                ("pred", [0.0, 0.0]),
                ("pred", [0, -1]),
            ]:
                with self.assertRaises(ValueError):
                    put({**params, key: value}, meta)
            for key, value in [
                ("step", 2),
                ("split", "validation"),
                ("correct", 0),
                ("questions", 1),
                ("source", {"revision": "old"}),
                ("answers_sha256", "0" * 64),
            ]:
                with self.assertRaises(ValueError):
                    put(params, {**meta, key: value})

    def test_download_identity_and_size(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            value = b"six"
            expected = dict(size=len(value), sha256=hashlib.sha256(value).hexdigest())
            with self.assertRaises(FileNotFoundError):
                ensure(folder, "data", expected, True)
            for corrupt in (b"mix", b"x"):
                (folder / "data").write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    ensure(folder, "data", expected, True)
            (folder / "data").write_bytes(value)
            ensure(folder, "data", expected, True)
