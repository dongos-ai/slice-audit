"""Offline safetensors fixtures. No Transformers, PyTorch or accelerator required."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from math import prod
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import scale_weights as scale


class Parameter:
    """Only the read-only interface used to transfer one chunk from the model."""

    is_meta = False
    dtype = "torch.float16"

    def __init__(self, values):
        self.values = values
        self.shape = values.shape

    def is_contiguous(self):
        return True

    def detach(self):
        return self

    def view(self, n):
        return Parameter(self.values.reshape(n))

    def __getitem__(self, section):
        return Parameter(self.values[section])

    def cpu(self):
        if self.values.size > scale.CHUNK:
            raise AssertionError("unbounded transfer")
        return self

    def numpy(self):
        return self.values


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="ascii")


class ScaleWeights(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for key, value in {
            "CHUNK": 3,
            "VOCAB": 5,
            "ARCH": {"70m": (2, 1), "1.4b": (2, 1)},
            "LOCK": self.root / "scale.json",
        }.items():
            p = patch.object(scale, key, value)
            p.start()
            self.addCleanup(p.stop)
        guard = patch("urllib.request.urlopen", side_effect=AssertionError("network"))
        guard.start()
        self.addCleanup(guard.stop)

    def build(self, size="70m", mutate=None):
        self.size = size
        self.path = self.root / "scale" / size
        self.path.mkdir(parents=True, exist_ok=True)
        self.config = dict(
            model_type="gpt_neox",
            architectures=["GPTNeoXForCausalLM"],
            hidden_size=2,
            num_hidden_layers=1,
            intermediate_size=8,
            vocab_size=5,
            tie_word_embeddings=False,
        )
        write_json(self.path / "config.json", self.config)
        for name in scale.COMMON[1:]:
            write_json(self.path / name, {})
        layout = scale._layout(self.path)
        self.assertEqual(len(layout), 16)
        self.assertEqual(layout["gpt_neox.layers.0.attention.query_key_value.weight"], [6, 2])
        self.assertEqual(layout["gpt_neox.layers.0.mlp.dense_4h_to_h.weight"], [2, 8])
        shards = scale.SHARDS if size == "1.4b" else ("model.safetensors",)
        self.params = {}
        self.index = {"weight_map": {}, "metadata": {"total_size": 0}}
        for i, name in enumerate(shards):
            members = {"__metadata__": {"format": "pt"}}
            body = bytearray()
            for key in list(layout)[i :: len(shards)]:
                shape = layout[key]
                values = np.arange(prod(shape), dtype="<f4").reshape(shape) / 7
                values.flat[0] = -0.0
                self.params[key] = Parameter(values.astype("<f2"))
                start = len(body)
                body.extend(values.astype("<f4").tobytes())
                members[key] = dict(dtype="F32", shape=shape, data_offsets=[start, len(body)])
                self.index["weight_map"][key] = name
            if mutate:
                mutate(members, body)
            header = json.dumps(members).encode("ascii")
            header += b" " * (-len(header) % 8)
            (self.path / name).write_bytes(struct.pack("<Q", len(header)) + header + body)
            self.index["metadata"]["total_size"] += len(body)
        if size == "1.4b":
            write_json(self.path / scale.INDEX, self.index)
        self.refresh_lock()
        model = SimpleNamespace(named_parameters=lambda **kwargs: self.params.items())
        self.lm = SimpleNamespace(model=model)

    def refresh_lock(self):
        rev = "a" * 40
        files = {}
        for name in scale._names(self.size):
            raw = (self.path / name).read_bytes()
            files[name] = dict(
                url=f"https://huggingface.co/EleutherAI/pythia-{self.size}/resolve/{rev}/{name}",
                size=len(raw),
                sha256=sha256(raw).hexdigest(),
            )
        self.lock = {self.size: {"revision": rev, "files": files}}
        write_json(scale.LOCK, self.lock)

    def test_one_or_two_shards_same_loaded_digest(self):
        reports = []
        for size in ("70m", "1.4b"):
            self.build(size)
            with redirect_stdout(StringIO()):
                self.assertEqual(scale.fetch_scale(self.root, size), self.path)
            report = scale.attest(self.path, self.lm)
            reports.append(report)
            h = sha256()
            for key, p in sorted(self.params.items()):
                h.update(json.dumps([key, p.shape, "F16"], separators=(",", ":")).encode() + b"\n")
                h.update(p.values.tobytes())
            self.assertEqual(report["sha256"], h.hexdigest())
            self.assertEqual(report["elements"], sum(p.values.size for p in self.params.values()))
            self.assertEqual(report["parameters"], 16)
            json.dumps(report)
        self.assertEqual(*reports)

    def test_reject_manifest_before_fetch(self):
        self.build()
        record = self.lock[self.size]
        meta = record["files"]["model.safetensors"]
        for bad in [
            {"revision": "step143000"},
            {"files": record["files"] | {"../pytorch_model.bin": meta}},
            *[
                {"files": record["files"] | {"model.safetensors": meta | update}}
                for update in (
                    {"url": meta["url"].replace("70m", "1b")},
                    {"url": meta["url"] + "?redirect=1"},
                    {"url": meta["url"].replace("a" * 40, "b" * 40)},
                    {"sha256": "ab"},
                    {"size": True},
                )
            ],
        ]:
            write_json(scale.LOCK, {self.size: record | bad})
            with patch.object(scale.artifacts, "ensure") as ensure:
                with self.assertRaises(ValueError):
                    scale.fetch_scale(self.root, self.size, offline=False)
                ensure.assert_not_called()
        with self.assertRaises(ValueError):
            scale.fetch_scale(self.root, "../70m")

    def test_unexpected_files_custom_code_and_corruption(self):
        self.build()
        for name in ("pytorch_model.bin", "model.py", "extra.safetensors", "config.part"):
            extra = self.path / name
            extra.touch()
            with self.assertRaisesRegex(ValueError, "artifact"):
                scale.fetch_scale(self.root, self.size)
            extra.unlink()
        for change in (
            {"model_type": "bert"},
            {"auto_map": {"AutoModel": "other.Model"}},
            {"tie_word_embeddings": True},
        ):
            write_json(self.path / "config.json", self.config | change)
            with self.assertRaises(ValueError):
                scale.attest(self.path, self.lm)
        write_json(self.path / "config.json", self.config)
        write_json(self.path / "tokenizer_config.json", {"trust_remote_code": True})
        with self.assertRaisesRegex(ValueError, "custom"):
            scale.attest(self.path, self.lm)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "invalid bytes"):
            scale.fetch_scale(self.root, self.size)

    def test_reject_inconsistent_storage_or_map(self):
        key = "gpt_neox.embed_in.weight"
        for mutate in (
            lambda h, b: h[key].update(dtype="F16"),
            lambda h, b: h[key].update(shape=[2, 5]),
            lambda h, b: h[key].update(data_offsets=[1, 41]),
            lambda h, b: h.update({"unexpected": h.pop(key)}),
            lambda h, b: b.pop(),
        ):
            self.build(mutate=mutate)
            with self.assertRaises(ValueError):
                scale.attest(self.path, self.lm)
        self.build("1.4b")
        self.index["weight_map"][key] = scale.SHARDS[1]
        write_json(self.path / scale.INDEX, self.index)
        with self.assertRaisesRegex(ValueError, "shard map"):
            scale.attest(self.path, self.lm)

    def test_signed_zero_late_mismatch_wrong_dtype_and_alias(self):
        self.build()
        key = "embed_out.weight"
        p = self.params[key]
        p.values.flat[0] = 0.0
        with self.assertRaisesRegex(ValueError, "FP16 mismatch"):
            scale.attest(self.path, self.lm)
        p.values.flat[0] = -0.0
        p.values.flat[-1] = 7
        with self.assertRaisesRegex(ValueError, "chunk starting 9"):
            scale.attest(self.path, self.lm)
        p.dtype = "torch.float32"
        with self.assertRaisesRegex(ValueError, "loaded parameter"):
            scale.attest(self.path, self.lm)
        self.params[key] = self.params["gpt_neox.embed_in.weight"]
        with self.assertRaisesRegex(ValueError, "aliases"):
            scale.attest(self.path, self.lm)
        del self.params[key]
        with self.assertRaisesRegex(ValueError, "names"):
            scale.attest(self.path, self.lm)

    def test_nonfinite_source_and_rounding_overflow(self):
        for value in (float("inf"), float("nan"), 70000):
            self.build(mutate=lambda h, b: struct.pack_into("<f", b, 0, value))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                scale.attest(self.path, self.lm)

    def test_cli_default_online_and_offline_subset(self):
        for args, expected, offline in (
            ([], list(scale.ARCH), False),
            (["70m", "--offline"], ["70m"], True),
        ):
            with (
                patch.object(sys, "argv", ["scale_weights.py", str(self.root), *args]),
                patch.object(scale, "fetch_scale") as fetch,
                redirect_stdout(StringIO()),
            ):
                scale.main()
                self.assertEqual([c.args[1] for c in fetch.call_args_list], expected)
                for call in fetch.call_args_list:
                    self.assertEqual(call.kwargs, {"offline": offline})


if __name__ == "__main__":
    unittest.main()
