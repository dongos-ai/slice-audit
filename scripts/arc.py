"""Fixed-batch Pythia × ARC census and uncached on-demand benchmark."""

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.harness import (
    LiveChoices,
    direct,
    evaluate_question,
    local_model,
    suite,
    check_tokenization,
)
from src.releases import target_sets
from scripts.artifacts import STEPS, fetch, digest
from scripts.weights import prepared, DERIVED, validate


def synchronize(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def peak_rss_kib():
    """Peak process resident set. System file cache and GPU memory are separate."""
    if os.name == "nt":
        import psutil

        return psutil.Process().memory_info().peak_wset // 1024
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value // 1024 if sys.platform == "darwin" else value


def verify_sample(pred, values, independent, choices):
    if (
        np.shape(values) != (len(choices),)
        or np.shape(independent) != np.shape(values)
        or not np.isfinite(independent).all()
        or not np.isfinite(values).all()
    ):
        raise ArithmeticError("missing or nonfinite direct scores")
    delta = float(np.abs(values - independent).max())
    if delta > 0.05 or pred != int(np.argmax(independent / np.array(list(map(len, choices))))):
        raise ArithmeticError("harness and direct likelihoods diverge")
    return delta


def checked_predictions(folder, step, sizes, groups, fingerprint, truth, choice_counts):
    """Require the same ordered, fully scored test suite in both snapshots."""
    base = folder / f"step{step}"
    meta = json.loads(base.with_suffix(".json").read_text())
    identities = json.loads(DERIVED.read_text())
    validate(identities)
    if meta.get("source") != identities[str(step)] or meta.get("answers_sha256") != digest(
        base.with_suffix(".npz")
    ):
        raise ValueError("wrong model identity or changed answers")
    required = dict(
        step=step,
        split="test",
        n=len(truth),
        fingerprint=fingerprint,
        questions=len(truth),
        choices=int(choice_counts.sum()),
    )
    if any(meta.get(k) != v for k, v in required.items()):
        raise ValueError("incompatible checkpoint or split")
    with np.load(base.with_suffix(".npz")) as z:
        expected = dict(
            truth=truth, choices=choice_counts, sizes=sizes, groups=groups, identity=fingerprint
        )
        if any(not np.array_equal(z[k], v) for k, v in expected.items()):
            raise ValueError("different ordered question suite")
        prediction = z["pred"]
        if (
            prediction.shape != truth.shape
            or prediction.dtype.kind not in "ui"
            or np.any(prediction < 0)
            or np.any(prediction >= choice_counts)
            or int((prediction == truth).sum()) != meta.get("correct")
        ):
            raise ValueError("invalid stored answer")
        return prediction


def run(cache, out, step, device, split, limit=0, benchmark=False, debug=False, loader="stream"):
    import torch
    import lm_eval
    import transformers

    t = perf_counter()
    items, sizes, groups, fingerprint = suite(cache, split)
    if limit:
        items = items[:limit]
        sizes = [len(items)]
        groups = ["probe"]
    data_s = perf_counter() - t
    if benchmark and (limit or split != "test"):
        raise ValueError("benchmark needs full test suite")
    model_path, source = prepared(cache, step)
    start = perf_counter()
    lm = local_model(model_path, device, loader)
    synchronize(device)
    load_s = perf_counter() - start
    stats = dict(
        step=step,
        source=source,
        split=split,
        n=len(items),
        loader=loader,
        fingerprint=fingerprint,
        initialization_s=load_s,
        input_s=data_s,
        parameters=sum(p.numel() for p in lm.model.parameters()),
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        torch=torch.__version__,
        transformers=transformers.__version__,
        lm_eval=lm_eval.__version__,
        cuda=torch.version.cuda,
        dtype=str(lm.model.dtype),
    )
    print(json.dumps(stats), flush=True)
    if lm.model.training:
        raise RuntimeError("model must be deterministic")
    print("longest tokenized sequence", check_tokenization(lm, items), flush=True)
    # Independent teacher-forcing check. These 12 rows count as verification
    # overhead and are scored again during the actual census.
    errs = []
    for j in np.unique(np.linspace(0, len(items) - 1, 12, dtype=int)):
        record = items[j]
        pred, _, values = evaluate_question(lm, record, j)
        independent = direct(lm, record)
        errs.append(verify_sample(pred, values, independent, record.choices))
        if debug:
            print("check", j, pred, errs[-1], flush=True)
    stats.update(direct_questions=len(errs), max_loglikelihood_delta=max(errs))
    truth = np.array([q.label for q in items], dtype=np.uint8)
    choice_counts = np.array([len(q.choices) for q in items], dtype=np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"step{step}"
    if benchmark:
        i = STEPS.index(step)
        if i == 0:
            raise ValueError("no predecessor")
        ref, prediction = [
            checked_predictions(out, s, sizes, groups, fingerprint, truth, choice_counts)
            for s in (STEPS[i - 1], step)
        ]
        bench(lm, items, sizes, truth, step, out, device, ref == truth, prediction)
    else:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        reader = LiveChoices(lm, items)
        synchronize(device)
        t0 = perf_counter()
        for i in range(0, len(items), 256):
            reader(range(i, min(len(items), i + 256)))
            print("scored", step, reader.calls, round(perf_counter() - t0, 2), flush=True)
        synchronize(device)
        sec = perf_counter() - t0
        if reader.calls != len(items) or reader.choices != int(choice_counts.sum()):
            raise ArithmeticError("incomplete census")
        stats.update(
            questions=reader.calls,
            choices=reader.choices,
            correct=int((truth == reader.pred).sum()),
            census_s=sec,
            questions_s=reader.calls / sec,
            p50_ms=float(np.median(reader.ms)),
            p99_ms=float(np.quantile(reader.ms, 0.99)),
            host_peak_kib=peak_rss_kib(),
            peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        np.savez_compressed(
            base.with_suffix(".npz"),
            pred=reader.pred.astype(np.uint8),
            truth=truth,
            choices=choice_counts,
            risk=reader.risk,
            sizes=sizes,
            groups=groups,
            identity=fingerprint,
        )
        stats["answers_sha256"] = digest(base.with_suffix(".npz"))
        np.savez_compressed(out / f"latency-{step}.npz", ms=reader.ms)
        base.with_suffix(".json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf8", newline="\n"
        )
        print("complete", json.dumps(stats), flush=True)
    del lm
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def bench(lm, items, sizes, truth, step, out, device, ref, prediction):
    """Charge selection, requests, tokenization, choice inference and decision logic."""
    import torch

    rows = []
    policies = ["uniform", "routed", "fixed", "census"]
    for r in range(3):
        for name in np.random.default_rng(8200 + r).permutation(policies):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            synchronize(device)
            t0 = perf_counter()
            reader = LiveChoices(lm, items)
            rule = target_sets(sizes, ref)
            if name == "census":
                wrong = reader(range(len(items)))
                decision = rule.vote(wrong)
                rounds = 1
            else:
                vote = rule.run(name, reader, 8100 + r)
                decision = vote.outcome
                rounds = vote.rounds
                if vote.calls != reader.calls:
                    raise ArithmeticError("incomplete charge")
            synchronize(device)
            elapsed = perf_counter() - t0
            used = reader.pred >= 0
            if not np.array_equal(prediction[used], reader.pred[used]):
                raise ArithmeticError("online and stored predictions differ")
            rows.append(
                dict(
                    step=step,
                    policy=name,
                    rep=r,
                    seed=8100 + r,
                    decision=decision,
                    truth=rule.vote(prediction != truth),
                    questions=reader.calls,
                    choices=reader.choices,
                    rounds=rounds,
                    elapsed_s=elapsed,
                    questions_s=reader.calls / elapsed,
                    p50_ms=float(np.nanmedian(reader.ms)),
                    p99_ms=float(np.nanquantile(reader.ms, 0.99)),
                    peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                    mismatches=0,
                )
            )
            print("bench", rows[-1], flush=True)
            progress = out / f"progress-{step}.tmp"
            with progress.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    progress.replace(out / f"bench-{step}.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("steps", nargs="+", type=int, choices=STEPS)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--loader", choices=("hf", "stream"), default="stream")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if a.limit < 0 or (a.limit and a.split == "test"):
        p.error("probes must use validation")
    fetch(a.cache, ["ARC-Challenge/" + a.split, "ARC-Easy/" + a.split], a.offline)
    for step in a.steps:
        run(a.cache, a.out, step, a.device, a.split, a.limit, a.benchmark, bool(a.limit), a.loader)


if __name__ == "__main__":
    main()
