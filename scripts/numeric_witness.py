"""A numerical separation witness for each original, using 8 × 5120 bytes.

Local mode also verifies the ZIP storage member and its actual data offset.
Online mode refuses whole-file responses and reads the same byte ranges.
"""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import struct
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.signed_zero import LENGTH, FOCUS, ROOT, load, tensor_range

STEPS = (100000, 120000, 138000, 139000, 140000, 141000, 142000, 143000)
WITNESS = ROOT / "results/identity/witness.json"


def read_storage(path, offset):
    with zipfile.ZipFile(path) as z, path.open("rb") as raw:
        for member in z.infolist():
            if member.file_size != LENGTH or member.compress_type != zipfile.ZIP_STORED:
                continue
            raw.seek(member.header_offset)
            head = raw.read(30)
            if head[:4] != b"PK\x03\x04":
                raise ValueError("invalid member header")
            start = member.header_offset + 30 + sum(struct.unpack_from("<HH", head, 26))
            if start == offset:
                return z.read(member)
    raise ValueError("no matching tensor storage")


def run(cache):
    inputs = load(ROOT / "docs/weights.json")
    rows = []
    for step in STEPS:
        name = f"upstream/step{step}/pytorch_model.bin"
        pos = 602716032 if step in (100000, 120000, 140000) else 1516448064
        expected = load(ROOT / f"results/identity/step{step}.json")["original"][FOCUS]
        data = tensor_range(inputs[name], pos) if cache is None else read_storage(cache / name, pos)
        if len(data) != LENGTH or sha256(data).hexdigest() != expected:
            raise ValueError(f"unverified tensor at step {step}")
        value = struct.unpack_from("<e", data)[0]
        word = struct.unpack_from("<H", data)[0]
        if not isfinite(value):
            raise ValueError("non-finite witness")
        rows.append(dict(step=step, offset=pos, bits=f"{word:04x}", value=value, sha256=expected))
    if len({r["value"] for r in rows}) != len(rows):
        raise ValueError("the selected scalar cannot distinguish all eight states")
    return dict(tensor=FOCUS, index=0, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cache", type=Path)
    mode.add_argument("--online", action="store_true")
    args = p.parse_args()
    proof = run(args.cache)
    if proof != load(WITNESS):
        raise ValueError("different numerical witness from archive")
    print(json.dumps(proof, indent=2))
