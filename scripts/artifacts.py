"""Fetch separately licensed, immutable evaluation inputs. No remote model code."""

import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "docs" / "artifacts.json"
HF = "https://huggingface.co/"
MIXES = ("c4", "dclm-baseline", "dolma1.7", "fineweb-edu")
STEPS = (100000, 120000, 138000, 139000, 140000, 141000, 142000, 143000)


def bytes_for(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def specification():
    out = {}

    def record(repo, rev, folder, allowed, dest):
        api = HF + "api/" + repo
        files = json.loads(bytes_for(f"{api}/tree/{rev}{folder}"))
        selected = set()
        for f in files:
            path = f["path"]
            name = path.split("/")[-1]
            if name not in allowed:
                continue
            selected.add(name)
            url = HF + repo.removeprefix("models/") + "/resolve/" + rev + "/" + path
            sha = f["lfs"]["oid"] if "lfs" in f else hashlib.sha256(bytes_for(url)).hexdigest()
            out[dest + name] = dict(url=url, sha256=sha, size=f["size"])
        if selected != set(allowed):
            raise ValueError(f"missing inputs {set(allowed) - selected}")

    record(
        "datasets/allenai/DataDecide-eval-instances",
        "23f3b2e186ca6c39026e3efa00e4af397680c075",
        "/models",
        [x + ".tar.gz" for x in MIXES],
        "traces/",
    )
    for split in ["ARC-Easy", "ARC-Challenge"]:
        record(
            "datasets/allenai/ai2_arc",
            "210d026faf9955653af8916fad021475a3f00453",
            "/" + split,
            [f"{s}-00000-of-00001.parquet" for s in ("validation", "test")],
            split + "/",
        )
    repo = "models/EleutherAI/pythia-2.8b"
    for step in STEPS:
        rev = json.loads(bytes_for(HF + f"api/{repo}/revision/step{step}"))["sha"]
        record(
            repo,
            rev,
            "",
            [
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
            f"step{step}/",
        )
    return out


def digest(path):
    """Discard completed ranges where supported while hashing multi-GB files.

    The cache hint is optional and scoped to the file we just read. Avoid
    retaining a second copy of checkpoint data throughout GPU inference.
    """
    h = hashlib.sha256()
    cursor = 0
    with path.open("rb", buffering=0) as f:
        hint = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
        buf = bytearray(min(4 << 20, max(1, path.stat().st_size)))
        while size := f.readinto(buf):
            h.update(memoryview(buf)[:size])
            if hint and f.tell() - cursor >= 16 << 20:
                try:
                    os.posix_fadvise(f.fileno(), cursor, f.tell() - cursor, os.POSIX_FADV_DONTNEED)
                    cursor = f.tell()
                except OSError:
                    hint = False
    return h.hexdigest()


def ensure(cache, name, meta, offline=False):
    path = cache / name
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        if tmp.exists() and tmp.stat().st_size > meta["size"]:
            raise ValueError("oversized partial file")
        for attempt in range(6):
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset == meta["size"]:
                break
            try:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                req = urllib.request.Request(meta["url"], headers=headers)
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status == 206:
                        if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("unexpected content range")
                    elif r.status == 200:
                        offset = 0
                    else:
                        raise OSError(f"download error {r.status}")
                    with tmp.open("ab" if offset else "wb") as sink:
                        while chunk := r.read(1 << 20):
                            sink.write(chunk)
                            if sink.tell() > meta["size"]:
                                raise ValueError("oversized download")
                if tmp.stat().st_size == meta["size"]:
                    break
                raise OSError("interrupted download")
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
        data = tmp
    else:
        data = path
    if data.stat().st_size != meta["size"] or digest(data) != meta["sha256"]:
        raise ValueError(f"invalid bytes in {data}")
    if data != path:
        data.replace(path)
    print("verified", name, flush=True)


def fetch(cache, prefixes, offline=False):
    lock = json.loads(LOCK.read_text())
    for prefix in prefixes:
        names = [x for x in lock if x.startswith(prefix)]
        if not names:
            raise ValueError(f"unknown input {prefix}")
        for name in names:
            ensure(cache, name, lock[name], offline)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("prefixes", nargs="*")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--metadata", action="store_true")
    a = p.parse_args()
    if a.metadata:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        LOCK.write_text(json.dumps(specification(), indent=2, sort_keys=True) + "\n")
    fetch(a.cache, a.prefixes, a.offline)
