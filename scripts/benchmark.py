"""Measure real end-to-end audits with full forward passes and cached prefixes."""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load, verify
from src.intent import configure, Encoder, tokenize, sync
from src.design import TIMING_PANEL, PROBE
from src.gate import audit, full, bucketize
from src.evaluate import archive, seed_for, write_csv

METHODS = ("full", "uniform_gate", "focused")


class Service:
    def __init__(self, encoder, test, cache, chunk):
        self.encoder = encoder
        self.test = test
        self.device = encoder.device
        self.cache = cache
        self.chunk = chunk

    @torch.inference_mode()
    def evaluate(self, idx):
        """The service is given only the indices it must score. No response cache."""
        answers = []
        enc = self.encoder
        for start in range(0, len(idx), self.chunk):
            part = idx[start : start + self.chunk]
            if self.cache is None:
                ids, m = tokenize(enc.tokenizer, [self.test.texts[i] for i in part], self.device)
                h = enc.prefix(ids, m)
            else:
                rows = torch.as_tensor(part, dtype=torch.long, device=self.device)
                h = self.cache[0].index_select(0, rows)
                m = self.cache[1].index_select(0, rows)
            answers.append(enc.tail(h, m).argmax(1))
        return torch.cat(answers).cpu().numpy()


def measure(service, h, candidate, method, repeat):
    device = service.device
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter_ns()
    sets = bucketize(h["language"], h["truth"] == h["reference"])
    requests = []

    def query(idx):
        preds = service.evaluate(idx)
        requests.append((idx, preds))
        return preds != h["truth"][idx]

    if method == "full":
        all_ids = np.concatenate(sets)
        errors = np.zeros(len(h["truth"]), bool)
        errors[all_ids] = query(all_ids)
        verdict = full(sets, errors)
    else:
        params = PROBE if method == "focused" else dict(prefix=0, extra=0)
        verdict = audit(sets, h["risk"], query, seed_for(candidate, 0), **params).outcome
    sync(device)
    elapsed = time.perf_counter_ns() - t0
    # Comparison to the archive happens outside timing and is never used to choose a query.
    ids = np.concatenate([idx for idx, _ in requests])
    preds = np.concatenate([p for _, p in requests])
    if len(np.unique(ids)) != len(ids):
        raise ArithmeticError("repeated model request")
    mismatch = int(np.count_nonzero(h["candidates"][candidate, ids] != preds))
    if mismatch:
        raise ValueError(f"invalid timing: {mismatch} changed classes for candidate {candidate}")
    return dict(
        candidate=candidate,
        repeat=repeat,
        scope="prefix_cache" if service.cache is not None else "end_to_end",
        batch=service.chunk,
        method=method,
        items=len(ids),
        requests=len(requests),
        device_batches=sum((len(i) + service.chunk - 1) // service.chunk for i, _ in requests),
        decision=verdict,
        ns=elapsed,
        items_per_s=len(ids) * 1e9 / elapsed,
        class_changes=mismatch,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
        end_rss=psutil.Process().memory_info().rss,
    )


def summarize(rows):
    summary = []
    labels = dict.fromkeys((r["scope"], r["batch"], r["method"]) for r in rows)
    for scope, batch, method in labels:
        subset = [
            r for r in rows if (r["scope"], r["batch"], r["method"]) == (scope, batch, method)
        ]
        ms = np.array([r["ns"] * 1e-6 for r in subset])
        summary.append(
            dict(
                scope=scope,
                batch=batch,
                method=method,
                runs=len(subset),
                p50_ms=float(np.median(ms)),
                p95_ms=float(np.quantile(ms, 0.95)),
                mean_ms=float(ms.mean()),
                throughput=float(sum(r["items"] for r in subset) * 1000 / ms.sum()),
                peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in subset),
            )
        )
    return summary


def bench(cache, out, reps):
    configure()
    verify(cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = Encoder(cache / "model", device)
    data, _ = load(cache, final=True)
    test = data["test"]
    h = archive(out / "panel.npz")
    if not (
        np.array_equal(test.ids, h["uid"])
        and np.array_equal(test.label, h["truth"])
        and np.array_equal(test.language, h["language"])
    ):
        raise ValueError("panel ordering differs from corpus")
    rng = np.random.default_rng(1405)
    raw = []
    cached = None
    for mode in ("end_to_end", "prefix_cache"):
        if mode == "prefix_cache":
            sync(device)
            start = time.perf_counter()
            cached = enc.cache(test)
            sync(device)
            setup = time.perf_counter() - start
            storage = sum(t.numel() * t.element_size() for t in cached)
        for chunk in (128, 32):
            service = Service(enc, test, cached, chunk)
            for column, j in enumerate(TIMING_PANEL):
                weights = torch.load(
                    cache / "weights" / f"{j}.pt", map_location=device, weights_only=True
                )
                enc.tail.load_state_dict(weights)
                enc.tail.eval()
                del weights
                # One warmup for each method and shape at the start of each configuration.
                if column == 0:
                    for method in METHODS:
                        measure(service, h, j, method, -1)
                for rep in range(reps):
                    for method in rng.permutation(METHODS):
                        row = measure(service, h, j, str(method), rep)
                        raw.append(row)
                print(mode, chunk, j, "done", flush=True)
                write_csv(out / "timings.csv", raw)
    report = dict(
        platform=platform.platform(),
        panel=TIMING_PANEL,
        repetitions=reps,
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        initial_prefix_cache_s=setup,
        initial_prefix_cache_bytes=storage,
        methods=summarize(raw),
    )
    (out / "timing_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    bench(args.cache, args.out, args.reps)
