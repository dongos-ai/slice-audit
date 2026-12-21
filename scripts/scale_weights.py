"""Fetch the pinned compact Pythia exports and check their loaded FP16 states.

The lock fixes the publisher bytes. Attestation separately checks every learned
value after rounding the stored FP32 numbers to the inference dtype.
"""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import artifacts

LOCK = artifacts.ROOT / "docs" / "scale.json"
ARCH = {
    "70m": (512, 6),
    "160m": (768, 12),
    "410m": (1024, 24),
    "1b": (2048, 16),
    "1.4b": (2048, 24),
}
VOCAB = 50304
COMMON = ("config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json")
INDEX = "model.safetensors.index.json"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
CHUNK = 1 << 20  # FP32 elements


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _json(raw):
    doc = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(doc, dict):
        raise ValueError("expected JSON object")
    return doc


def _names(size):
    if size not in ARCH:
        raise ValueError(f"unknown Pythia size {size!r}")
    return COMMON + ((INDEX, *SHARDS) if size == "1.4b" else ("model.safetensors",))


def _manifest(size):
    names = _names(size)
    entry = _json(LOCK.read_bytes()).get(size)
    if not isinstance(entry, dict) or set(entry) != {"revision", "files"}:
        raise ValueError("invalid release entry")
    rev, files = entry["revision"], entry["files"]
    if not isinstance(rev, str) or not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("expected an immutable revision")
    if not isinstance(files, dict) or set(files) != set(names):
        raise ValueError("unexpected release file list")
    for name in names:
        meta = files[name]
        if (
            not isinstance(meta, dict)
            or set(meta) != {"url", "size", "sha256"}
            or meta["url"] != f"https://huggingface.co/EleutherAI/pythia-{size}/resolve/{rev}/{name}"
            or type(meta["size"]) is not int
            or meta["size"] <= 0
            or not isinstance(meta["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])
        ):
            raise ValueError(f"invalid lock for {size}/{name}")
    return {name: files[name] for name in names}


def _link(path):
    # On Windows also reject junctions, including on Python before is_junction().
    return path.is_symlink() or (
        path.exists()
        and getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _directory(path, *, complete=True, resume=False):
    names = set(_names(path.name))
    if _link(path.parent) or _link(path):
        raise ValueError("linked model directory")
    entries = list(path.iterdir()) if path.exists() else []
    present = {f.name for f in entries}
    allowed = names.copy()
    if resume:
        allowed.update(Path(name).with_suffix(".part").name for name in names - present)
    for f in entries:
        if f.name not in allowed or _link(f) or not f.is_file():
            raise ValueError(f"unexpected local artifact {f.name}")
        if f.suffix == ".part" and f.stat().st_nlink != 1:
            raise ValueError("linked partial download")
    if complete and present != names:
        raise ValueError("incomplete local export")


def _layout(path):
    """Only the untied GPT-NeoX configurations in this five-release lock."""
    cfg = _json((path / "config.json").read_bytes())
    tok = _json((path / "tokenizer_config.json").read_bytes())
    for doc in (cfg, tok):
        if "auto_map" in doc or "custom_pipelines" in doc or doc.get("trust_remote_code"):
            raise ValueError("custom model or tokenizer code")
    h, layers = ARCH[path.name]
    if (
        cfg.get("model_type") != "gpt_neox"
        or cfg.get("architectures") != ["GPTNeoXForCausalLM"]
        or cfg.get("tie_word_embeddings") is not False
        or (cfg.get("hidden_size"), cfg.get("num_hidden_layers")) != (h, layers)
        or cfg.get("intermediate_size") != 4 * h
        or cfg.get("vocab_size") != VOCAB
        or "quantization_config" in cfg
    ):
        raise ValueError("unexpected GPT-NeoX configuration")
    expected = {
        "gpt_neox.embed_in.weight": [VOCAB, h],
        "embed_out.weight": [VOCAB, h],
        "gpt_neox.final_layer_norm.weight": [h],
        "gpt_neox.final_layer_norm.bias": [h],
    }
    for layer in range(layers):
        prefix = f"gpt_neox.layers.{layer}."
        for name, shape in (
            ("input_layernorm", [h]),
            ("post_attention_layernorm", [h]),
            ("attention.query_key_value", [3 * h, h]),
            ("attention.dense", [h, h]),
            ("mlp.dense_h_to_4h", [4 * h, h]),
            ("mlp.dense_4h_to_h", [h, 4 * h]),
        ):
            expected[prefix + name + ".weight"] = shape
            expected[prefix + name + ".bias"] = shape[:1]
    return expected


def _inventory(path):
    """Require an exact, gap-free partition of each file and the actual index map."""
    expected = _layout(path)
    found = {}
    for name in _names(path.name):
        if not name.endswith(".safetensors"):
            continue
        file = path / name
        with file.open("rb") as f:
            head = f.read(8)
            length = int.from_bytes(head, "little")
            if len(head) != 8 or not 2 <= length <= 1_000_000:
                raise ValueError("invalid safetensors header size")
            members = _json(f.read(length))
        members.pop("__metadata__", None)
        if not members:
            raise ValueError("empty shard")
        spans = []
        for key, item in members.items():
            if key in found or key not in expected or not isinstance(item, dict):
                raise ValueError(f"unexpected or duplicate tensor {key}")
            shape, offsets = item.get("shape"), item.get("data_offsets")
            if (
                item.get("dtype") != "F32"
                or shape != expected[key]
                or not all(type(n) is int for n in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(type(n) is int for n in offsets)
                or offsets[1] - offsets[0] != 4 * prod(shape)
            ):
                raise ValueError(f"invalid FP32 layout for {key}")
            spans.append(offsets)
            found[key] = file, 8 + length + offsets[0], shape
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError("gap or overlap in tensor storage")
            cursor = end
        if file.stat().st_size != 8 + length + cursor:
            raise ValueError("wrong safetensors file size")
    if found.keys() != expected.keys():
        raise ValueError("missing learned tensors")
    if path.name == "1.4b":
        index = _json((path / INDEX).read_bytes())
        if index.get("weight_map") != {key: value[0].name for key, value in found.items()}:
            raise ValueError("incorrect shard map")
        metadata = index.get("metadata")
        if (
            not isinstance(metadata, dict)
            or type(metadata.get("total_size")) is not int
            or metadata["total_size"] != 4 * sum(map(prod, expected.values()))
        ):
            raise ValueError("incorrect sharded byte total")
    return found


def fetch_scale(cache, size, offline=True):
    """Verify all lock hashes before handing a local folder to the HF loader."""
    files = _manifest(size)
    path = Path(cache) / "scale" / size
    _directory(path, complete=False, resume=not offline)
    for name, meta in files.items():
        artifacts.ensure(path, name, meta, offline=offline)
    _directory(path)
    _inventory(path)
    return path


def attest(path, lm):
    """Check the loaded HFLM after fetch_scale, without another model-sized copy.

    Digest input per sorted tensor is compact UTF-8 JSON [name,shape,"F16"],
    a newline, then the complete little-endian row-major loaded byte sequence.
    """
    import numpy as np

    if sys.byteorder != "little":
        raise ValueError("expected a little-endian host")
    path = Path(path)
    _directory(path)
    files = _inventory(path)
    parameters = dict(lm.model.named_parameters(remove_duplicate=False))
    if parameters.keys() != files.keys() or len(set(map(id, parameters.values()))) != len(files):
        raise ValueError("loaded parameter names or aliases disagree with the untied export")
    digest = sha256()
    elements = 0
    for name in sorted(files):
        file, offset, shape = files[name]
        p = parameters[name]
        if (
            str(p.dtype) != "torch.float16"
            or p.is_meta
            or list(p.shape) != shape
            or not p.is_contiguous()
        ):
            raise ValueError(f"invalid loaded parameter {name}")
        digest.update(json.dumps([name, shape, "F16"], separators=(",", ":")).encode() + b"\n")
        flat = p.detach().view(-1)
        count = prod(shape)
        elements += count
        with file.open("rb") as src:
            src.seek(offset)
            for start in range(0, count, CHUNK):
                end = min(start + CHUNK, count)
                raw = src.read(4 * (end - start))
                if len(raw) != 4 * (end - start):
                    raise ValueError(f"short read for {name}")
                with np.errstate(over="ignore", invalid="ignore"):
                    expected = np.frombuffer(raw, dtype="<f4").astype("<f2")
                if not np.isfinite(expected).all():
                    raise ValueError(f"nonfinite FP16 conversion in {name}")
                actual = flat[start:end].cpu().numpy().tobytes()
                if actual != expected.tobytes():
                    raise ValueError(f"FP16 mismatch in {name} at chunk starting {start}")
                digest.update(actual)
    return dict(parameters=len(parameters), elements=elements, sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("sizes", nargs="*", help="defaults to all five sizes")
    parser.add_argument("--offline", action="store_true", help="only verify existing files")
    args = parser.parse_args()
    if set(args.sizes) - ARCH.keys():
        parser.error("sizes must be drawn from " + ", ".join(ARCH))
    for size in args.sizes or ARCH:
        print(fetch_scale(args.cache, size, offline=args.offline), flush=True)


if __name__ == "__main__":
    main()
