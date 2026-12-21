"""Time one real cold-cache ARC policy and replay all charges without a GPU.

The timed process gets no access to the census until the last decision.
One active model, two incomplete score vectors, no response reuse across runs.
"""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import gc
from hashlib import sha256
from io import StringIO
import json
import logging
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chain import audit_chain, replay_seed
from src.harness import LiveChoices, local_model, suite
from scripts.arc import peak_rss_kib
from scripts.arc_report import TEST_IDENTITY, TEST_SIZES, TEST_GROUPS, panels, read_json, table
from scripts.artifacts import STEPS, fetch
from scripts.weights import prepared
from scripts.check_arc_orders import check_orders

KEYS = tuple(map(str, STEPS[2:]))
ARMS = ("census", "fresh", "shared")
RUN = "pythia-2.8b-arc"
WINDOW = 8


def verdict(sizes, ref, new):
    start = 0
    for n in sizes:
        end = start + n
        if int(ref[start:end].sum()) - int(new[start:end].sum()) > 3 * int(n) // 100:
            return "block"
        start = end
    return "ship"


def execute(arm, rep, sizes, score, window=WINDOW, keys=KEYS):
    """Execute one policy. Only this interface controls which rows get queried."""
    if arm not in ARMS:
        raise ValueError("unknown policy")
    if arm == "census":
        outcomes = []
        prev = None
        for model in keys:
            new = score(model, np.arange(sum(sizes), dtype=np.int64))
            if prev is not None:
                outcomes.append(verdict(sizes, prev, new))
            prev = new
        return outcomes, ()
    shared = arm == "shared"
    markers = (None,) if shared else range(len(keys) - 1)
    seeds = [replay_seed(RUN, rep, k) for k in markers]
    chain = audit_chain(sizes, keys, score, shared=shared, seeds=seeds, lookahead_batches=window)
    return [r.audit.outcome for r in chain], chain


class Recorder:
    """Preserve submitted IDs and returned *choices*, including speculative reads."""

    def __init__(self, predict, labels, widths):
        self.predict = predict
        self.labels = labels
        self.widths = widths
        self.parts = []
        self.loads = 0
        self.choices = 0

    def __call__(self, key, ids):
        pred = self.predict(key, ids)
        if (
            pred.shape != ids.shape
            or pred.dtype.kind not in "ui"
            or np.any(pred < 0)
            or np.any(pred >= self.widths[ids])
        ):
            raise ValueError("unexpected response")
        self.loads += int(not self.parts or self.parts[-1][0] != key)
        self.choices += int(self.widths[ids].sum())
        self.parts.append((key, ids.copy(), pred.copy()))
        return pred == self.labels[ids]

    def export(self):
        return {
            "step": np.array([int(r[0]) for r in self.parts], dtype=np.int32),
            "width": np.array([len(r[1]) for r in self.parts], dtype=np.int32),
            "ids": np.concatenate([r[1] for r in self.parts]).astype(np.int32),
            "pred": np.concatenate([r[2] for r in self.parts]).astype(np.uint8),
        }


def accounting(arm, rep, outcome, rows, recorder):
    n = sum(len(ids) for _, ids, _ in recorder.parts)
    if rows and (
        sum(r.paid for r in rows) != n
        or sum(r.model_loads for r in rows) != recorder.loads
        or sum(r.submissions for r in rows) != len(recorder.parts)
    ):
        raise ArithmeticError("account and actual callback charges differ")
    return dict(
        rep=rep,
        policy=arm,
        questions=n,
        choices=recorder.choices,
        submissions=len(recorder.parts),
        loads=recorder.loads,
        reused=sum(r.reused for r in rows),
        unused=sum(r.unused_reference for r in rows),
        decisions=" ".join(outcome),
    )


def expected(arm, rep, arrays, keys=KEYS):
    """Build an independent transcript from the separately recorded census."""
    first = arrays[int(keys[0])]
    labels = first["truth"]
    sizes = tuple(map(int, first["sizes"]))
    correct = {k: arrays[int(k)]["pred"] == labels for k in keys}
    truth = [verdict(sizes, correct[a], correct[b]) for a, b in zip(keys, keys[1:])]
    recorder = Recorder(lambda k, ids: arrays[int(k)]["pred"][ids], labels, first["choices"])
    outcome, rows = execute(arm, rep, sizes, recorder, keys=keys)
    if rows:
        basic_vote, basic_rows = execute(
            arm, rep, sizes, lambda k, i: correct[k][i], window=1, keys=keys
        )
        if basic_vote != outcome or any(
            a.audit != b.audit or a.paid != b.paid + a.unused_reference or a.reused != b.reused
            for a, b in zip(rows, basic_rows, strict=True)
        ):
            raise ArithmeticError("speculation changed a decision or an item charge")
    for model in keys:
        ids = [i for k, part, _ in recorder.parts if k == model for i in part]
        if len(ids) != len(set(ids)):
            raise ArithmeticError("duplicate model-question payment")
    stats = accounting(arm, rep, outcome, rows, recorder)
    stats.update(
        truth=" ".join(truth),
        false_clear=sum(o == "ship" and t == "block" for o, t in zip(outcome, truth)),
        false_block=sum(o == "block" and t == "ship" for o, t in zip(outcome, truth)),
    )
    trace = recorder.export()
    check_orders(arm, rep, sizes, keys, [x.audit.depths for x in rows], trace)
    return stats, trace


def agree(actual, reference):
    if set(actual) != set(reference) or any(
        actual[k].dtype != v.dtype or not np.array_equal(actual[k], v) for k, v in reference.items()
    ):
        raise ValueError("wrong checkpoint, request, submission boundary or online prediction")


class SingleGPU:
    def __init__(self, cache, items):
        self.cache = cache
        self.items = items
        self.reader = None
        self.key = None
        self.load_s = []
        self.sources = []

    def __call__(self, key, ids):
        import torch

        if self.key != key:
            t = perf_counter()
            if self.reader is not None:
                self.reader = None
                gc.collect()
                torch.cuda.empty_cache()
            path, source = prepared(self.cache, int(key))
            lm = local_model(path, "cuda")
            if lm.model.training:
                raise RuntimeError("unexpected training mode")
            self.reader = LiveChoices(lm, self.items)
            torch.cuda.synchronize()
            self.key = key
            self.load_s.append(perf_counter() - t)
            self.sources.append((int(key), source["file_sha256"]))
        self.reader(ids)
        return self.reader.pred[ids]


def live(cache, data, output, rep, arm):
    import torch
    import transformers
    import lm_eval
    from lm_eval.models.huggingface import HFLM  # noqa: F401

    if rep not in range(3) or arm not in ARMS:
        raise ValueError("invalid timing")
    folder = output / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{rep}-{arm}"
    if dest.with_suffix(".json").exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError("choose an empty destination")
    fetch(cache, ["ARC-Challenge/test", "ARC-Easy/test"], True)
    items, sizes, groups, identity = suite(cache, "test")
    if (tuple(sizes), tuple(groups), identity) != (TEST_SIZES, TEST_GROUPS, TEST_IDENTITY):
        raise ValueError("different ARC test suite")
    scorer = SingleGPU(cache, items)
    history = Recorder(
        scorer, np.array([x.label for x in items]), np.array([len(x.choices) for x in items])
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # Buffer messages about repeated model initialization rather than timing
    # console writes. Never keep a partially completed run as an observation.
    log = StringIO()
    prior_level = logging.root.manager.disable
    try:
        logging.disable(logging.WARNING)
        with redirect_stdout(log), redirect_stderr(log):
            start = datetime.now(timezone.utc).isoformat()
            clock = perf_counter()
            outcome, rows = execute(arm, rep, sizes, history)
            torch.cuda.synchronize()
            elapsed = perf_counter() - clock
            finished = datetime.now(timezone.utc).isoformat()
    finally:
        logging.disable(prior_level)
        print(log.getvalue(), end="", flush=True)
    meta = accounting(arm, rep, outcome, rows, history)
    meta.update(
        started=start,
        finished=finished,
        elapsed_s=elapsed,
        load_s=scorer.load_s,
        peak_bytes=torch.cuda.max_memory_allocated(),
        host_peak_kib=peak_rss_kib(),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        numpy=np.__version__,
        loaded=scorer.sources,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        lm_eval=lm_eval.__version__,
        identity=identity,
    )
    # Only now read any saved prediction. No state or timing is recovered after failure.
    actual = history.export()
    plan, reference = expected(arm, rep, panels(data))
    agree(actual, reference)
    if any(meta[k] != plan[k] for k in plan.keys() & meta.keys()):
        raise ArithmeticError("computed decisions or counts differ from offline replay")
    np.savez_compressed(dest.with_suffix(".npz"), **actual)
    meta["transcript_sha256"] = sha256(dest.with_suffix(".npz").read_bytes()).hexdigest()
    write_json(dest.with_suffix(".json"), meta)
    print("complete", json.dumps(meta), flush=True)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8", newline="\n")


def check_meta(meta, stats, raw):
    if (
        any(
            meta.get(k) != v
            for k, v in stats.items()
            if k not in ("truth", "false_clear", "false_block")
        )
        or sha256(raw).hexdigest() != meta.get("transcript_sha256")
        or meta.get("identity") != TEST_IDENTITY
        or len(meta["load_s"]) != stats["loads"]
        or any(
            type(s) not in (float, int) or not np.isfinite(s) or s <= 0
            for s in [*meta["load_s"], meta["elapsed_s"], meta["host_peak_kib"], meta["peak_bytes"]]
        )
        or sum(meta["load_s"]) >= meta["elapsed_s"]
    ):
        raise ValueError("inconsistent live timing, charge or transcript")
    start, end = (datetime.fromisoformat(meta[k]) for k in ("started", "finished"))
    if (
        start.tzinfo is None
        or end.tzinfo is None
        or abs((end - start).total_seconds() - meta["elapsed_s"]) > 1
    ):
        raise ValueError("clock disagreement")
    return start, end


def report(data, root, out, timed=True):
    from io import BytesIO

    arrays = panels(data)
    samples, observations = [], []
    prior = environment = None
    if timed:
        files = {x.name for x in (root / "runs").iterdir()}
        if files != {f"{r}-{a}.{ext}" for r in range(3) for a in ARMS for ext in ("json", "npz")}:
            raise ValueError("wrong set of timing records")
    for rep in range(32):
        for i in range(3):
            arm = ARMS[(rep + i) % 3]
            stats, answers = expected(arm, rep, arrays)
            samples.append(stats)
            if not timed or rep >= 3:
                continue
            name = root / "runs" / f"{rep}-{arm}"
            meta = read_json(name.with_suffix(".json"))
            raw = name.with_suffix(".npz").read_bytes()
            begin, finish = check_meta(meta, stats, raw)
            current = tuple(
                meta[k] for k in ("device", "torch", "cuda", "lm_eval", "transformers", "numpy")
            )
            switches = []
            for key in map(int, answers["step"]):
                if not switches or switches[-1][0] != key:
                    switches.append([key, arrays[key]["meta"]["source"]["file_sha256"]])
            if meta["loaded"] != switches:
                raise ValueError("model order or file digest mismatch")
            if (prior and begin < prior) or (environment and environment != current):
                raise ValueError("unexpected timing order or machine")
            prior, environment = finish, current
            with np.load(BytesIO(raw), allow_pickle=False) as z:
                if len(z.files) != len(set(z.files)):
                    raise ValueError("duplicate array")
                agree(z, answers)
            observations.append(
                stats
                | {
                    "elapsed_s": meta["elapsed_s"],
                    "model_s": sum(meta["load_s"]),
                    "peak_bytes": meta["peak_bytes"],
                    "host_peak_kib": meta["host_peak_kib"],
                    "questions_s": stats["questions"] / meta["elapsed_s"],
                    "mismatches": 0,
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    table(out / "work.csv", samples)
    if not timed:
        return
    table(out / "timings.csv", observations)
    results = {}
    for key, records in (("elapsed_s", observations), ("questions", samples), ("choices", samples)):
        pairs = {a: np.array([r[key] for r in records if r["policy"] == a]) for a in ARMS}
        results[key] = {}
        for a in ("fresh", "census"):
            reduction = 1 - pairs["shared"] / pairs[a]
            results[key][a] = dict(
                median_reduction=float(np.median(reduction)),
                wins=int((reduction > 0).sum()),
                total=len(reduction),
            )
    write_json(out / "summary.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--rep", type=int, choices=range(3))
    p.add_argument("--runs", type=Path)
    p.add_argument("--project-only", action="store_true")
    a = p.parse_args()
    if a.arm and a.rep is not None and not a.runs and not a.project_only:
        live(a.cache, a.data, a.out, a.rep, a.arm)
    elif not a.arm and a.rep is None and (a.runs or a.project_only):
        report(a.data, a.runs, a.out, not a.project_only)
    else:
        p.error("provide --arm and --rep for live scoring or --runs for replay")
