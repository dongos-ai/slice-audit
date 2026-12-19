"""Secondary test on published WILD correctness bits. No prompt text, models or APIs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.design import PROBE
from src.evaluate import write_csv
from src.gate import BLOCK, audit, bucketize, full

SOURCE = "https://huggingface.co/datasets/kensho/WILD/resolve/fe90808058cbfe6748ce6d17f1af8e3bc087a681/responses/train.parquet"
SHA = "a05b82039576b994143f4fc2660dd2f2765099e0442315a18a84c3a945cd4aca"
TASKS = (
    "arc_challenge",
    "arc_easy",
    "boolq",
    "commonsense_qa",
    "gsm8k",
    "hellaswag",
    "piqa",
    "winogrande",
)
PAIRS = (
    ("claude-3-haiku", "claude-3.5-haiku"),
    ("claude-3-sonnet", "claude-3.5-sonnet"),
    ("gpt-4o", "gpt-4.1"),
    ("gpt-4o-mini", "gpt-4.1-mini"),
    ("gpt-4.1", "gpt-4.1-mini"),
    ("Qwen/Qwen2-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct"),
    ("Qwen/Qwen2-72B-Instruct", "Qwen/Qwen2.5-72B-Instruct"),
    ("allenai/OLMo-7B-Instruct-hf", "allenai/OLMo-2-1124-7B-Instruct"),
    ("01-ai/Yi-34B-Chat", "01-ai/Yi-1.5-34B-Chat"),
    ("mistralai/Mixtral-8x7B-Instruct-v0.1", "mistralai/Mistral-Small-Instruct-2409"),
)
PRIORS = (
    "llama-3.1-8b",
    "llama-3.1-70b",
    "microsoft/phi-4",
    "nova-lite",
    "nova-pro",
    "CohereForAI/aya-expanse-8b",
)


def extract(cache):
    import pyarrow.parquet as pq

    file = cache / "wild.parquet"
    if not file.exists():
        tmp = file.with_suffix(".part")
        with urllib.request.urlopen(SOURCE, timeout=180) as stream, tmp.open("wb") as f:
            shutil.copyfileobj(stream, f)
        tmp.replace(file)
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("changed WILD input")
    names = sorted(set(sum(PAIRS, ())) | set(PRIORS))
    lookup = {name: {} for name in names}
    all_keys = set()
    duplicates = set()
    missing = 0
    models = pq.ParquetFile(file)
    for batch in models.iter_batches(batch_size=65536, use_threads=False):
        for name, task, subtask, item, score, inp, out in zip(
            *(
                batch.column(c).to_pylist()
                for c in [
                    "model",
                    "task",
                    "subtask",
                    "item_id",
                    "score",
                    "input_tokens",
                    "output_tokens",
                ]
            )
        ):
            if name not in lookup or task not in TASKS:
                continue
            key = task, subtask, item
            all_keys.add(key)
            if key in lookup[name]:
                duplicates.add(key)
            if inp is None or out is None:
                missing += 1
            if score not in (0, 1) or not item or not subtask:
                raise ValueError("missing score or identifier")
            lookup[name][key] = (score, inp, out)
    if not all(lookup.values()):
        raise ValueError([name for name, d in lookup.items() if not d])
    keys = sorted(set.intersection(*(set(d) for d in lookup.values())) - duplicates)
    g = np.array([TASKS.index(k[0]) for k in keys])
    counts = dict(zip(TASKS, np.bincount(g, minlength=len(TASKS)).tolist()))
    if min(counts.values()) < 200:
        raise ValueError(counts)
    # Missing token metadata would need a separate matched-cost analysis.
    if missing:
        raise ValueError(f"Missing token counts in {missing} records")
    values = {
        name: np.asarray([rows[k] for k in keys], dtype=np.int64) for name, rows in lookup.items()
    }
    if any((v[:, 1:] < 0).any() for v in values.values()):
        raise ValueError("negative tokens")
    coverage = dict(
        unique_before=len(all_keys),
        duplicate_keys=len(duplicates),
        missing_tokens=missing,
        discarded_keys=len(all_keys) - len(keys),
        retained=len(keys),
        counts=counts,
    )
    print(coverage, flush=True)
    return g, values, coverage


def run(cache, out):
    out.mkdir(exist_ok=True, parents=True)
    groups, scores, info = extract(cache)
    risk = sum((1 - scores[n][:, 0]) for n in PRIORS)
    prior_cost = sum(int(scores[n][:, 1:].sum()) for n in PRIORS)
    rows = []
    for control in [False, True]:
        for j, (original, new) in enumerate(PAIRS):
            candidate = original if control else new
            old = scores[original][:, 0].astype(bool)
            wrong = scores[candidate][:, 0] == 0
            buckets = bucketize(groups, old)
            tokens = scores[candidate][:, 1:].sum(1)
            expected = full(buckets, wrong)
            rates = np.array([wrong[ids].mean() for ids in buckets])
            entry = dict(
                pair=j,
                control=int(control),
                reference=original,
                candidate=candidate,
                old_accuracy=float(old.mean()),
                new_accuracy=float((~wrong).mean()),
                gate=expected,
                worst_task=TASKS[rates.argmax()],
                max_flip=float(rates.max()),
                eligible=int(old.sum()),
                tokens_eligible=int(tokens[old].sum()),
            )
            for name, policy in (("focused", PROBE), ("uniform_gate", dict(prefix=0, extra=0))):
                calls = cost = mistakes = 0
                for repeat in range(128):

                    def oracle(idx):
                        nonlocal cost
                        cost += int(tokens[idx].sum())
                        return wrong[idx]

                    rec = audit(buckets, risk, oracle, 550_000 + 1000 * j + repeat, **policy)
                    calls += rec.calls
                    mistakes += rec.outcome != expected
                entry.update(
                    {
                        name + "_items": calls / 128,
                        name + "_tokens": cost / 128,
                        name + "_errors": mistakes,
                    }
                )
            rows.append(entry)
            print(
                j,
                candidate,
                expected,
                entry["focused_items"],
                entry["uniform_gate_items"],
                flush=True,
            )
    write_csv(out / "transfer.csv", rows)
    panel = rows[: len(PAIRS)]

    def totals(rows):
        return {
            k: sum(r[k] for r in rows)
            for k in [
                "eligible",
                "tokens_eligible",
                "focused_items",
                "uniform_gate_items",
                "focused_tokens",
                "uniform_gate_tokens",
                "focused_errors",
                "uniform_gate_errors",
            ]
        }

    info.update(
        dict(
            per_ten=totals(panel),
            control_per_ten=totals(rows[len(PAIRS) :]),
            blocked=sum(r["gate"] == BLOCK for r in panel),
            higher_and_blocked=sum(
                r["gate"] == BLOCK and r["new_accuracy"] > r["old_accuracy"] for r in panel
            ),
            upfront_tokens=prior_cost,
        )
    )
    difference = info["per_ten"]["uniform_gate_tokens"] - info["per_ten"]["focused_tokens"]
    info["break_even_migrations"] = prior_cost * len(panel) / difference if difference > 0 else None
    (out / "transfer.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.cache, args.out)
