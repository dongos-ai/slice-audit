"""Check bounded reads everywhere and tiny GPT-NeoX parity in the inference venv."""

from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import scale_loader as loader
from scripts import scale_weights as weights


class PartialReader(BytesIO):
    def readinto(self, view):
        # Short file reads can even end in the middle of an FP32 scalar.
        return super().readinto(view[:3])


class SourceBlocks(unittest.TestCase):
    def test_short_reads_partial_last_block_and_no_read_ahead(self):
        data = bytes(range(28))
        f = PartialReader(b"head" + data + b"tail")
        f.seek(4)
        scratch = bytearray(12)
        parts = []
        for chunk in loader._blocks(f, 7, scratch):
            self.assertIs(chunk.obj, scratch)
            parts.append(bytes(chunk))
        self.assertEqual(parts, [data[:12], data[12:24], data[24:]])
        self.assertEqual(f.read(), b"tail")
        self.assertLessEqual(loader.BLOCK_BYTES, 16 << 20)

    def test_truncation_and_invalid_blocks(self):
        with self.assertRaises(EOFError):
            list(loader._blocks(PartialReader(b"x" * 15), 4, bytearray(8)))
        with patch.object(loader, "BLOCK_BYTES", 8):
            for n in (0, 3, 5, 12):
                with self.assertRaises(ValueError):
                    list(loader._blocks(BytesIO(b"abcd"), 1, bytearray(n)))


@unittest.skipUnless(find_spec("torch"), "requires the optional inference environment")
class TensorCopy(unittest.TestCase):
    def test_cast_and_nonfinite_rejection(self):
        raw = struct.pack("<4f", -0.0, 0.625, -3.5, 1 + 2**-11)
        p = loader._load_parameter(PartialReader(raw), (2, 2), "cpu", bytearray(12))
        self.assertFalse(p.requires_grad)
        self.assertEqual(p.detach().numpy().tobytes(), struct.pack("<4e", -0.0, 0.625, -3.5, 1.0))
        for bad in (float("nan"), float("inf"), 70000.0):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                loader._load_parameter(BytesIO(struct.pack("<f", bad)), (1,), "cpu", bytearray(4))


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "accelerate", "transformers", "safetensors")),
    "requires the optional inference environment",
)
class TinyModel(unittest.TestCase):
    @staticmethod
    def write_export(path, config, state):
        from safetensors.torch import save_file

        path.mkdir()
        (path / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf8")
        for name in weights.COMMON[1:]:
            (path / name).write_text("{}", encoding="ascii")
        files = weights.SHARDS if path.name == "1.4b" else ("model.safetensors",)
        locations = {}
        for i, name in enumerate(files):
            tensors = {key: state[key] for key in sorted(state)[i :: len(files)]}
            save_file(tensors, str(path / name), metadata={"format": "pt"})
            locations.update(dict.fromkeys(tensors, name))
        if len(files) > 1:
            size = sum(t.numel() * t.element_size() for t in state.values())
            index = dict(metadata={"total_size": size}, weight_map=locations)
            (path / weights.INDEX).write_text(json.dumps(index), encoding="utf8")

    def test_streamed_parameters_rotary_buffer_and_logits_match_hf(self):
        import torch
        from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

        cfg = GPTNeoXConfig(
            architectures=["GPTNeoXForCausalLM"],
            hidden_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=128,
            vocab_size=32,
            max_position_embeddings=64,
            rotary_pct=0.25,
            tie_word_embeddings=False,
            use_cache=False,
        )
        with (
            TemporaryDirectory() as tmp,
            torch.random.fork_rng(devices=[]),
            patch.dict(weights.ARCH, {"70m": (32, 1), "1.4b": (32, 1)}),
            patch.object(weights, "VOCAB", 32),
            patch.object(loader, "BLOCK_BYTES", 508),
        ):
            state = GPTNeoXForCausalLM(cfg).float().state_dict()
            state["embed_out.weight"][0, 0] = -0.0
            plain = Path(tmp) / "70m"
            sharded = Path(tmp) / "1.4b"
            for path in (plain, sharded):
                self.write_export(path, cfg, state)
            reference = AutoModelForCausalLM.from_pretrained(
                str(plain),
                trust_remote_code=False,
                local_files_only=True,
                use_safetensors=True,
                device_map={"": "cpu"},
                dtype=torch.float16,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            ).eval()
            expected = weights.attest(plain, SimpleNamespace(model=reference))
            ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
            for path in (plain, sharded):
                with patch("safetensors.safe_open", side_effect=AssertionError("file mapping")):
                    model = loader.load_scale(path, "cpu")
                self.assertFalse(model.training or model.config.use_cache)
                self.assertFalse(any(p.is_meta or p.requires_grad for p in model.parameters()))
                self.assertFalse(any(b.is_meta for b in model.buffers()))
                rotary = model.gpt_neox.rotary_emb
                self.assertIs(rotary.original_inv_freq, rotary.inv_freq)
                self.assertTrue(torch.equal(rotary.inv_freq, reference.gpt_neox.rotary_emb.inv_freq))
                self.assertEqual(weights.attest(path, SimpleNamespace(model=model)), expected)
                with torch.inference_mode():
                    self.assertTrue(torch.equal(model(ids).logits, reference(ids).logits))


if __name__ == "__main__":
    unittest.main()
