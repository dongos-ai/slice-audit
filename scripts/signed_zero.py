"""Verify the lone unmatched Pythia tensor with two 5,120-byte range reads.

Default reads a local source cache. --online requests only the indicated
ranges at pinned publisher revisions and refuses a full download.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
FOCUS = "gpt_neox.layers.8.input_layernorm.bias"
# Absolute start bytes, including the 8-byte header size and the UTF-8 header.
# Re-derived from the two original safetensors headers in local mode.
STARTS = {100000: 5288218706, 143000: 5288207088}
LENGTH = 5120


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def tensor_range(x, start):
    endpoint = x["url"]
    if not endpoint.startswith("https://huggingface.co/EleutherAI/pythia-2.8b/resolve/"):
        raise ValueError("unrecognized archive")
    end = start + LENGTH - 1
    request = urllib.request.Request(
        endpoint, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        if (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{x['size']}"
        ):
            raise ValueError("host did not honor required byte range")
        return response.read(LENGTH + 1)


def part(step, cache):
    name = f"step{step}/model.safetensors"
    x = load(ROOT / "docs" / "artifacts.json")[name]
    start = STARTS[step]
    if cache is None:
        payload = tensor_range(x, start)
    else:
        with (cache / name).open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not 0 < n < 1_000_000:
                raise ValueError("bad header")
            field = json.loads(f.read(n))[FOCUS]
            offsets = [n + 8 + i for i in field["data_offsets"]]
            if (
                offsets != [start, start + LENGTH]
                or field["dtype"] != "F16"
                or field["shape"] != [2560]
            ):
                raise ValueError("offset or shape mismatch")
            f.seek(start)
            payload = f.read(LENGTH)
    expected = load(ROOT / "results" / "identity" / f"step{step}.json")["export"][FOCUS]
    if len(payload) != LENGTH or sha256(payload).hexdigest() != expected:
        raise ValueError("tensor differs from recorded digest")
    return payload


def compare(a, b):
    if len(a) != len(b) or len(a) % 2:
        raise ValueError("expected aligned binary16 arrays")
    changes = []
    for i, ((x,), (y,)) in enumerate(
        zip(struct.iter_unpack("<H", a), struct.iter_unpack("<H", b), strict=True)
    ):
        if (x & 0x7C00) == 0x7C00 or (y & 0x7C00) == 0x7C00:
            raise ValueError("non-finite weight")
        if x != y:
            changes.append((i, x, y))
    return changes


def run(cache):
    members = {
        s: load(ROOT / "results" / "identity" / f"step{s}.json")
        for s in (100000, 120000, 140000, 143000)
    }
    left = members[100000]["export"]
    right = members[143000]["export"]
    if (
        len(left) != 388
        or left.keys() != right.keys()
        or right != members[143000]["original"]
        or any(members[s]["export"] != left for s in (120000, 140000))
        or {k for k in left if left[k] != right[k]} != {FOCUS}
    ):
        raise ValueError("the saved learned-state comparison has changed")
    delta = compare(part(100000, cache), part(143000, cache))
    if delta != [(201, 0, 32768)]:
        raise ArithmeticError("unexpected FP16 differences")
    return dict(
        stale_exports=[100000, 120000, 140000],
        comparison=143000,
        identical_tensor_digests=387,
        mismatch=FOCUS,
        index=201,
        old_bits="0000",
        new_bits="8000",
        nonzero_numeric_differences=0,
        payload_bytes=2 * LENGTH,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache", type=Path)
    src.add_argument("--online", action="store_true")
    cfg = p.parse_args()
    print(json.dumps(run(cfg.cache), indent=2))
