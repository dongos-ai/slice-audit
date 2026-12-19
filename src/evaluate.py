"""Replay policies on stored model outputs. No model is invoked in this module."""

from __future__ import annotations

import csv
import gzip
import io
import json

import numpy as np

from .design import PANEL, PROBE
from .data import LANGS
from .gate import audit, full, bucketize, BLOCK, SHIP

REPEATS = 128
MAIN = ("focused", "uniform_gate", "random_probe", "screen_only")
FIXED = ("uniform_25", "stratified_25", "margin_25", "dev_disagreement_25")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def apportioned(sets, budget):
    lengths = np.array(list(map(len, sets)))
    ideal = lengths * budget / lengths.sum()
    take = np.floor(ideal).astype(int)
    for i in np.argsort(take - ideal, kind="stable")[: budget - int(take.sum())]:
        take[i] += 1
    if take.sum() != budget or np.any(take <= 0) or np.any(take > lengths):
        raise ValueError("budget cannot cover strata")
    return take


def fixed_decisions(sets, wrong, budget, seed, ranking, dev_ranking):
    """Point decisions at matched budgets. No guarantee of type-I or type-II error."""
    rng = np.random.default_rng([seed, 100])
    used = apportioned(sets, budget)
    ids = np.concatenate(sets)
    selected = rng.choice(ids, budget, replace=False)
    member = np.empty(len(wrong), dtype=int)
    for g, idx in enumerate(sets):
        member[idx] = g
    sizes = np.bincount(member[selected], minlength=len(sets))
    fails = np.bincount(member[selected], weights=wrong[selected], minlength=len(sets))
    # If a locale is absent, the uniform gate cannot clear it. Fail closed.
    out = [BLOCK if np.any(sizes == 0) or np.any(fails * 20 > sizes) else SHIP]
    for order in (sets, ranking, dev_ranking):
        reject = False
        for ids, n in zip(order, used):
            prefix = 0 if order is sets else n // 2
            inspected = ids[:prefix]
            draws = rng.choice(ids[prefix:], n - prefix, replace=False)
            estimate = int(wrong[inspected].sum()) + float(wrong[draws].mean()) * (
                len(ids) - prefix
            )
            if estimate > len(ids) / 20:
                reject = True
        out.append(BLOCK if reject else SHIP)
    return out


def boot(a):
    # Each regime has eight columns. Audit repeats are averaged *before* bootstrapping.
    panel = np.asarray(a).reshape(8, 8)
    choices = np.random.default_rng(817).integers(8, size=(20_000, 8, 8))
    boot_means = panel[np.arange(8)[None, :, None], choices].mean(axis=(1, 2))
    low, high = np.quantile(boot_means, [0.025, 0.975])
    loo = (panel.sum() - panel.sum(1)) / 56
    return dict(
        mean=float(panel.mean()),
        lo=float(low),
        hi=float(high),
        loo_low=float(loo.min()),
        loo_high=float(loo.max()),
        positive=int((panel > 0).sum()),
    )


def archive(panel):
    with np.load(panel, allow_pickle=False) as f:
        h = {k: f[k] for k in f.files}
    n = len(h["truth"])
    if h["candidates"].shape != (64, n) or any(
        a.shape != (n,) for k, a in h.items() if k != "candidates"
    ):
        raise ValueError("wrong panel shape")
    if any(not np.isfinite(a).all() for a in h.values()):
        raise ValueError("nonfinite panel")
    if not np.array_equal(np.unique(h["language"]), np.arange(8)):
        raise ValueError("unexpected languages")
    if any(h[k].min() < 0 or h[k].max() >= 60 for k in ("truth", "reference", "candidates")):
        raise ValueError("invalid classes")
    if len(np.unique(np.stack((h["language"], h["uid"]), 1), axis=0)) != n:
        raise ValueError("duplicate row identity")
    return h


def seed_for(j, r):
    return 900_000 + 1000 * j + r


def run(panel, out, repeats=REPEATS):
    out.mkdir(exist_ok=True, parents=True)
    h = archive(panel)
    correct = h["truth"] == h["reference"]
    risk = h["risk"]
    sets = bucketize(h["language"], correct)

    def rank(r):
        return [s[np.argsort(-r[s], kind="stable")] for s in sets]

    ranking = rank(risk)
    dev_ranking = rank(h["dev_risk"])
    n = int(correct.sum())
    calls = np.zeros((64, len(MAIN) + len(FIXED), repeats), np.int32)
    verdicts = np.zeros_like(calls, dtype=bool)
    checks = []
    rows = []
    traces = {}
    # Deterministic gzip metadata. The records are audit choices, not timed inference.
    with (
        (out / "trials.csv.gz").open("wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as z,
        io.TextIOWrapper(z, newline="", encoding="utf8") as target,
    ):
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(
            ["candidate", "repeat", "method", "calls", "block", "rounds", "reason", "group"]
        )
        for config in PANEL:
            j = config["candidate"]
            wrong = h["truth"] != h["candidates"][j]
            truth = full(sets, wrong)
            counts = [int(wrong[ids].sum()) for ids in sets]
            rates = [c / len(s) for c, s in zip(counts, sets)]
            for g, idx in enumerate(sets):
                member = h["language"] == g
                checks.append(
                    dict(
                        candidate=j,
                        locale=LANGS[g],
                        rows=int(member.sum()),
                        old_correct=len(idx),
                        first_block=len(idx) // 20 + 1,
                        lost=counts[g],
                        flip_rate=rates[g],
                        gained=int((~correct[member] & ~wrong[member]).sum()),
                        new_correct=int((~wrong[member]).sum()),
                    )
                )
            rows.append(
                dict(
                    **config,
                    truth=truth,
                    accuracy=float(1 - wrong.mean()),
                    net_change=float((~wrong).mean() - correct.mean()),
                    max_flip_rate=max(rates),
                    worst_locale=LANGS[int(np.argmax(rates))],
                    negative_flips=sum(counts),
                    positive_flips=int((~correct & ~wrong).sum()),
                )
            )
            for r in range(repeats):
                seed = seed_for(j, r)
                fake_risk = np.random.default_rng([seed, 200]).random(len(correct))
                for col, name in enumerate(MAIN):
                    opts = dict(PROBE)
                    if name == "uniform_gate":
                        opts.update(prefix=0, extra=0)
                    if name == "screen_only":
                        opts.update(extra=0)
                    risk_input = fake_risk if name == "random_probe" else risk
                    rec = audit(
                        sets,
                        risk_input,
                        lambda ids: wrong[ids],
                        seed,
                        **opts,
                        detail=(r == 0 and name == "focused"),
                    )
                    if r == 0 and name == "focused":
                        traces[str(j)] = {
                            "outcome": rec.outcome,
                            "reason": rec.reason,
                            "calls": rec.calls,
                            "rounds": rec.rounds,
                            "checks": rec.checks,
                        }
                    calls[j, col, r] = rec.calls
                    verdicts[j, col, r] = rec.outcome == BLOCK
                    writer.writerow(
                        (
                            j,
                            r,
                            name,
                            rec.calls,
                            int(rec.outcome == BLOCK),
                            rec.rounds,
                            rec.reason,
                            rec.group,
                        )
                    )
                fixed = fixed_decisions(sets, wrong, n // 4, seed, ranking, dev_ranking)
                for col, (name, v) in enumerate(zip(FIXED, fixed), len(MAIN)):
                    calls[j, col, r] = n // 4
                    verdicts[j, col, r] = v == BLOCK
                    writer.writerow((j, r, name, n // 4, int(v == BLOCK), 1, "point", -1))
            for col, name in enumerate(MAIN + FIXED):
                rows[-1][name + "_calls"] = float(calls[j, col].mean())
                rows[-1][name + "_errors"] = int(np.sum(verdicts[j, col] != (truth == BLOCK)))
            print(j, truth, round(max(rates), 3), int(calls[j, 0].mean()), flush=True)
    write_csv(out / "updates.csv", rows)
    write_csv(out / "locales.csv", checks)
    (out / "examples.json").write_text(json.dumps(traces, indent=2) + "\n")
    truth = np.array([r["truth"] == BLOCK for r in rows])
    increase = np.array([r["net_change"] > 0 for r in rows])
    if truth.all() or not truth.any():
        raise ValueError("cannot evaluate class-conditional errors")
    policies = {}
    for i, name in enumerate(MAIN + FIXED):
        missing = int((~verdicts[truth, i]).sum())
        false_alarm = int(verdicts[~truth, i].sum())
        policies[name] = dict(
            mean_calls=float(calls[:, i].mean()),
            fraction=float(calls[:, i].mean() / n),
            calls_ship=float(calls[~truth, i].mean()),
            calls_block=float(calls[truth, i].mean()),
            misses=missing,
            false_blocks=false_alarm,
            miss_rate=missing / (int(truth.sum()) * repeats),
            false_block_rate=false_alarm / (int((~truth).sum()) * repeats),
        )
    methods = {
        name: boot((calls[:, i].mean(1) - calls[:, 0].mean(1)) / n)
        for i, name in enumerate(MAIN)
        if i
    }
    diff = (calls[:, 1].mean(1) - calls[:, 0].mean(1)) / n
    rule = (
        methods["uniform_gate"]["lo"] > 0.05
        and min(truth.sum(), (~truth).sum()) >= 8
        and policies["focused"]["miss_rate"] <= 0.025
        and policies["focused"]["false_block_rate"] <= 0.025
    )
    summary = dict(
        rows=len(correct),
        eligible=n,
        reference_accuracy=float(correct.mean()),
        repeats=repeats,
        updates=len(rows),
        blocked=int(truth.sum()),
        higher_accuracy_but_blocked=int((increase & truth).sum()),
        lower_accuracy_but_clear=int((~increase & ~truth).sum()),
        policies=policies,
        advantages=methods,
        supported=bool(rule),
        best_update=int(diff.argmax()),
        worst_update=int(diff.argmin()),
        best=float(diff.max()),
        worst=float(diff.min()),
        new_regimes_gain=float(diff[48:].mean()),
        development_regimes_gain=float(diff[:48].mean()),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
