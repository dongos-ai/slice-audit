"""Reduce DataDecide score archives to aligned correctness matrices without text."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import numpy as np

TASKS = (
    "arc_challenge",
    "arc_easy",
    "boolq",
    "csqa",
    "openbookqa",
    "piqa",
    "socialiqa",
    "winogrande",
)
SIZES = ("750M", "1B")
FILE = re.compile(r"([^/]+)/([^/]+)/seed-(\d+)/step-(\d+)\.tar\.gz")
SCORE = "acc_per_char"


def scored_row(ob):
    """Validate a published choice against the number of alternatives on this row."""
    idx, label, outputs = ob["doc_id"], ob["label"], ob["model_output"]
    mt = ob["metrics"]
    correct, predicted = mt["correct_choice"], mt["predicted_index_per_char"]
    hit = mt[SCORE]
    if (
        type(idx) is not int
        or idx < 0
        or not isinstance(outputs, list)
        or type(correct) is not int
        or not 0 <= correct < len(outputs)
        or type(predicted) is not int
        or not 0 <= predicted < len(outputs)
        or type(label) is not int
        or label != correct
        or hit not in (0, 1)
        or int(predicted == correct) != hit
    ):
        raise ValueError(f"invalid document, choice or score at row {idx!r}")
    # Some tasks, including WinoGrande, supply a null native ID.
    return (idx, ob["native_id"], correct), bool(hit)


def unpack(buf, step):
    found = {}
    with tarfile.open(fileobj=io.BytesIO(buf), mode="r|gz", bufsize=1 << 20) as nested:
        for member in nested:
            task = Path(member.name).name.removesuffix("-predictions.jsonl")
            if task not in TASKS:
                continue
            if (
                member.name != f"step-{step}/{task}-predictions.jsonl"
                or not member.isfile()
                or task in found
            ):
                raise ValueError("misplaced predictions")
            rows = {}
            if member.size > 8 << 20:
                raise ValueError("oversized task")
            for line in nested.extractfile(member).read().splitlines():
                key, hit = scored_row(json.loads(line))
                idx = key[0]
                if idx in rows:
                    raise ValueError("duplicate document")
                rows[idx] = key, hit
            if not rows or max(rows) != len(rows) - 1:
                raise ValueError("missing documents")
            found[task] = [rows[i] for i in range(len(rows))]
    if set(found) != set(TASKS):
        raise ValueError(f"incomplete tasks {set(TASKS) - set(found)}")
    keys = [[key for key, hit in found[t]] for t in TASKS]
    digest = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    return (
        digest,
        [len(x) for x in keys],
        np.array([hit for t in TASKS for _, hit in found[t]], bool),
    )


def archive_root(mixture):
    # The SHA-pinned Falcon transfer file has an uppercase F inside its tar.
    # Require that exact spelling for every member. Keep the public file stem
    # as the dataset identifier in the manifests.
    if mixture == "falcon-with-cc-top-tulu-10p":
        return "Falcon-with-cc-top-tulu-10p"
    return mixture


def reduce_model(path, out, mixture, *, singletons=None, include_sizes=SIZES):
    root = archive_root(mixture)
    runs = {}
    expected = None
    with tarfile.open(path, "r|gz", bufsize=1 << 20) as outer:
        for item in outer:
            if not item.isfile():
                continue
            match = FILE.fullmatch(item.name)
            if not match or match[1] != root:
                raise ValueError(item.name)
            if match[2] not in include_sizes:
                continue
            key = match[2], int(match[3])
            step = int(match[4])
            if step == 0:
                continue
            if step in runs.setdefault(key, {}) or item.size > 64 << 20:
                raise ValueError("duplicate or oversized checkpoint")
            data = outer.extractfile(item).read()
            digest, sizes, hits = unpack(data, step)
            if expected is None:
                expected = digest
            if digest != expected:
                raise ValueError("question alignment changed")
            runs[key][step] = hits
            if len(runs[key]) % 8 == 1:
                print(mixture, key, step, sizes, flush=True)
    rows = []
    for (size, seed), checkpoints in sorted(runs.items()):
        steps = sorted(checkpoints)
        if len(steps) < 2:
            if singletons is None or len(steps) != 1:
                raise ValueError("empty trajectory")
            # Only panels requesting a singleton ledger allow an explicitly audited singleton.
            bits = checkpoints[steps[0]]
            singletons.append((mixture,size,seed,steps[0],len(bits),expected,
                               hashlib.sha256(bits.tobytes()).hexdigest()))
            print("excluded single checkpoint",mixture,size,seed,steps[0],flush=True)
            continue
        hits = np.stack([checkpoints[s] for s in steps])
        name = f"{mixture}-{size}-{seed}.npz"
        np.savez_compressed(
            out / name, steps=steps, hits=hits, sizes=sizes, tasks=TASKS, identity=expected
        )
        rows.append(
            dict(
                mixture=mixture,
                size=size,
                seed=seed,
                steps=len(steps),
                first=steps[0],
                last=steps[-1],
                items=hits.shape[1],
                identity=expected,
                file=name,
            )
        )
    if not rows:
        raise ValueError("empty panel")
    with (out / (mixture + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mixes", nargs="+", choices=("c4", "dclm-baseline", "dolma1.7", "fineweb-edu"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for mix in a.mixes:
        reduce_model(a.cache / "traces" / (mix + ".tar.gz"), a.out, mix)
