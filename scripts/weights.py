"""Compare learned states across two publisher formats at immutable revisions.

This tool targets one pinned Pythia release. Use the supplied torch 2.8.0
environment. There is no arbitrary input URL or unrestricted load path.
"""

import argparse
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import re
import shutil
import struct
import sys
from zipfile import ZIP_STORED, ZipFile
from zlib import crc32

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.artifacts import ROOT, STEPS, LOCK, digest, ensure
from src.streaming import table

SOURCE = ROOT / "docs" / "weights.json"
DERIVED = ROOT / "docs" / "corrected.json"
PARAMETERS = 2_775_208_960


def layout():
    """Explicitly require all learned biases and both independent embeddings."""
    layers = {
        "gpt_neox.embed_in.weight": [50304, 2560],
        "embed_out.weight": [50304, 2560],
        "gpt_neox.final_layer_norm.weight": [2560],
        "gpt_neox.final_layer_norm.bias": [2560],
    }
    for i in range(32):
        prefix = f"gpt_neox.layers.{i}."
        for k in ("input_layernorm", "post_attention_layernorm"):
            layers[prefix + k + ".weight"] = [2560]
            layers[prefix + k + ".bias"] = [2560]
        for k, a, b in (
            ("attention.query_key_value", 7680, 2560),
            ("attention.dense", 2560, 2560),
            ("mlp.dense_h_to_4h", 10240, 2560),
            ("mlp.dense_4h_to_h", 2560, 10240),
        ):
            layers[prefix + k + ".weight"] = [a, b]
            layers[prefix + k + ".bias"] = [a]
    if len(layers) != 388 or sum(map(prod, layers.values())) != PARAMETERS:
        raise ArithmeticError("architecture contract")
    return dict(sorted(layers.items()))


LEARNED = layout()


def check(entries):
    """Return the ignored, nonlearned attention buffers for explicit recording."""
    for name, shape in LEARNED.items():
        if (
            name not in entries
            or entries[name]["dtype"] != "F16"
            or entries[name]["shape"] != shape
        ):
            raise ValueError(f"missing or unexpected parameter {name}")
    extras = {}
    for name in sorted(entries.keys() - LEARNED.keys()):
        match = re.fullmatch(
            r"gpt_neox\.layers\.(\d+)\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)", name
        )
        if not match or not 0 <= int(match[1]) < 32:
            raise ValueError(f"unrecognized field {name}")
        v = entries[name]
        expected = {"bias": [1, 1, 2048, 2048], "masked_bias": [], "rotary_emb.inv_freq": [10]}
        if v["shape"] != expected[match[2]]:
            raise ValueError("unexpected buffer shape")
        extras[name] = dict(shape=v["shape"], dtype=v["dtype"])
    return extras


def zip_offsets(path):
    members = {}
    with ZipFile(path) as z, path.open("rb") as f:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("duplicate zip member")
        for x in z.infolist():
            if x.filename.endswith("/byteorder") and z.read(x) != b"little":
                raise ValueError("unexpected endianness")
            if not re.fullmatch(r"[^/]+/data/\d+", x.filename):
                continue
            if x.compress_type != ZIP_STORED or x.file_size != x.compress_size:
                raise ValueError("unrecognized tensor storage")
            f.seek(x.header_offset)
            head = f.read(30)
            if head[:4] != b"PK\x03\x04":
                raise ValueError("bad local header")
            start = f.tell() + sum(struct.unpack("<HH", head[26:]))
            if start in members or start + x.file_size > path.stat().st_size:
                raise ValueError("invalid tensor extent")
            members[start] = (x.file_size, x.CRC)
    if any(a + members[a][0] > b for a, b in zip(sorted(members), sorted(members)[1:])):
        raise ValueError("overlapping tensor storage")
    return members


def torch_table(path):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    if sys.byteorder != "little":
        raise ValueError("little-endian host required")
    # Interpret the metadata only. Cross-check every offset against a stored
    # ZIP member, then read little-endian bytes in small chunks below.
    with FakeTensorMode():
        model = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    members = zip_offsets(path)
    entries = {}
    for name, v in model.items():
        storage = v.untyped_storage()
        offset = storage._checkpoint_offset
        count, checksum = members.pop(offset)
        if (
            not v.is_contiguous()
            or v.storage_offset() != 0
            or count != v.numel() * v.element_size()
        ):
            raise ValueError("ambiguous storage or tensor view")
        dtype = {torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8", torch.bool: "BOOL"}[
            v.dtype
        ]
        entries[name] = dict(
            shape=list(v.shape), dtype=dtype, data_offsets=[offset, offset + count], crc=checksum
        )
    if members:
        raise ValueError("unreferenced storage")
    return 0, entries


def header():
    cursor = 0
    fields = {"__metadata__": {"format": "pt"}}
    for key, shape in LEARNED.items():
        end = cursor + prod(shape) * 2
        fields[key] = dict(dtype="F16", shape=shape, data_offsets=[cursor, end])
        cursor = end
    h = json.dumps(fields, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    return struct.pack("<Q", len(h)) + h


def fingerprint(path, metadata, sink=None):
    offset, entries = metadata
    ignored = check(entries)
    records = {}
    if sink is not None:
        sink.write(header())
    with path.open("rb") as src:
        for k, shape in LEARNED.items():
            start, stop = entries[k]["data_offsets"]
            if stop - start != 2 * prod(shape):
                raise ValueError("wrong length")
            src.seek(offset + start)
            h = sha256()
            checksum = 0
            remaining = stop - start
            while remaining:
                raw = src.read(min(4 << 20, remaining))
                if not raw or len(raw) % 2:
                    raise EOFError("truncated parameter")
                if sink is not None:
                    # Reject NaNs and infinities before writing the corrected checkpoint.
                    if np.any((np.frombuffer(raw, dtype="<u2") & 0x7C00) == 0x7C00):
                        raise ValueError("nonfinite parameter")
                    sink.write(raw)
                    checksum = crc32(raw, checksum)
                h.update(raw)
                remaining -= len(raw)
            if sink is not None and checksum != entries[k]["crc"]:
                raise ValueError(f"ZIP checksum failure {k}")
            records[k] = h.hexdigest()
    rows = [[k, "F16", LEARNED[k], v] for k, v in records.items()]
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(), records, ignored


def metadata(step):
    prefix = f"step{step}/"
    inputs = json.loads(LOCK.read_text())
    key = f"upstream/{prefix}pytorch_model.bin"
    binary = json.loads(SOURCE.read_text())[key]
    export = inputs[prefix + "model.safetensors"]
    rev = export["url"].split("/")[-2]
    root = f"https://huggingface.co/EleutherAI/pythia-2.8b/resolve/{rev}/"
    if (
        not re.fullmatch("[0-9a-f]{40}", rev)
        or binary["url"] != root + "pytorch_model.bin"
        or any(x["url"] != root + Path(k).name for k, x in inputs.items() if k.startswith(prefix))
    ):
        raise ValueError("weights and tokenizer must come from one pinned revision")
    return inputs, key, rev, binary, export


def stage(cache, step, offline):
    inputs, key, rev, binary, export = metadata(step)
    prefix = f"step{step}/"
    ensure(cache, key, binary, offline)
    dest = cache / "verified" / f"step{step}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, record in inputs.items():
        if name.startswith(prefix):
            ensure(cache, name, record, offline)
            if not name.endswith("/model.safetensors"):
                shutil.copyfile(cache / name, dest / Path(name).name)
    original = cache / key
    old = cache / prefix / "model.safetensors"
    temp = dest / "converted.part"
    final = dest / "model.safetensors"
    with temp.open("wb") as sink:
        identity, weights, buffers = fingerprint(original, torch_table(original), sink)
    reloaded, again, extras = fingerprint(temp, table(temp))
    if identity != reloaded or weights != again or extras:
        raise ArithmeticError("serialization changed the learned state")
    before, other, discarded = fingerprint(old, table(old))
    changed = sum(weights[k] != other[k] for k in weights)
    report = dict(
        revision=rev,
        source_sha256=binary["sha256"],
        parameters_sha256=identity,
        file_sha256=digest(temp),
        export_sha256=export["sha256"],
        export_parameters_sha256=before,
        different_parameters=changed,
        tensors=len(weights),
        parameters=PARAMETERS,
    )
    if DERIVED.is_file() and report != json.loads(DERIVED.read_text())[str(step)]:
        raise ArithmeticError("corrected values do not match the published parameter lock")
    temp.replace(final)
    write_json(dest / "identity.json", report)
    write_json(
        dest / "members.json",
        dict(original=weights, export=other, original_buffers=buffers, export_buffers=discarded),
    )
    print("compared", step, changed, identity, flush=True)
    return report


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n")


def validate(panel):
    if set(panel) != {str(step) for step in STEPS}:
        raise ValueError("incomplete set of revisions")
    for field in ("revision", "source_sha256", "file_sha256", "parameters_sha256"):
        if len({x[field] for x in panel.values()}) != len(STEPS):
            raise ValueError(f"duplicate corrected model in {field}")
    for step in STEPS:
        item = panel[str(step)]
        _, _, rev, source, export = metadata(step)
        if (
            item["revision"] != rev
            or item["source_sha256"] != source["sha256"]
            or item["export_sha256"] != export["sha256"]
            or item["parameters"] != PARAMETERS
            or item["tensors"] != len(LEARNED)
            or not 0 <= item["different_parameters"] <= len(LEARNED)
            or (item["parameters_sha256"] == item["export_parameters_sha256"])
            != (item["different_parameters"] == 0)
            or any(
                not re.fullmatch("[0-9a-f]{64}", v) for k, v in item.items() if k.endswith("sha256")
            )
        ):
            raise ValueError("inconsistent identity record")


def prepared(cache, step):
    """Check the file at point of use even if the cache already exists."""
    panel = json.loads(DERIVED.read_text())
    validate(panel)
    identity = panel[str(step)]
    root = cache / "verified"
    folder = root / f"step{step}"
    for name, record in json.loads(LOCK.read_text()).items():
        if name.startswith(f"step{step}/") and not name.endswith("/model.safetensors"):
            ensure(root, name, record, True)
    if digest(folder / "model.safetensors") != identity["file_sha256"]:
        raise ValueError("wrong learned weights at scoring path")
    return folder, identity


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--steps", type=int, nargs="+", choices=STEPS, default=STEPS)
    a = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = {str(step): stage(a.cache, step, a.offline) for step in a.steps}
    if tuple(a.steps) == STEPS:
        validate(result)
        write_json(a.cache / "verified" / "corrected.json", result)
