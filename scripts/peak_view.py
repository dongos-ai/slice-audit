"""Build the offline high-water mark walkthrough from two exactly verified panels."""

import argparse
from itertools import accumulate, pairwise
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verify_peaks as p
import verify_record
import verify_residency


def require(ok, why):
    if not ok:
        raise ValueError(why)


def trajectory(steps, hits, archive, verified, sizes, order):
    """Recover two histories and the intervals available at each lazy vote.

    Model positions include the initially accepted index zero. For a tied
    task record show the first accepted model attaining that score. Only
    prefixes in the current receipt may enter its visible evidence.
    """
    main = archive["audits"]["main"]
    require(tuple(archive["steps"]) == tuple(steps), "step mismatch")
    require(len(hits) == len(steps) == verified["offers"] + 1, "wrong offer count")
    offsets = tuple(accumulate(sizes, initial=0))
    scores = [[row.count(1, a, b) for a, b in pairwise(offsets)] for row in hits]
    drops = [3 * n // 100 for n in sizes]
    local, accepted = [0], [0]
    leaders = [0] * len(sizes)
    offers = []
    previous = []

    def blocker(i, refs):
        return next((g for g in order if scores[i][g] + drops[g] < scores[refs[g]][g]), None)

    for i, vote in enumerate(main["lazy"], 1):
        current = local[-1]
        latest = blocker(i, [current] * len(sizes))
        peak = blocker(i, leaders)
        require(vote["failed_task"] == peak, "peak blocker mismatch")
        depths = vote["depths"]
        prior = []
        for j in accepted:
            delta = sum(depths[j]) - (sum(previous[j]) if previous else 0)
            if delta:
                prior.append([j, delta])
        require(
            sum(x for _, x in prior) + sum(depths[i]) == vote["paid"],
            "unexplained lazy purchases",
        )
        evidence = []
        for g, n in enumerate(sizes):
            start = offsets[g]
            known = [
                hits[j].count(1, start, start + depths[j][g]) for j in accepted
            ]
            low = max(known) - drops[g]
            high = max(
                x + n - depths[j][g] for x, j in zip(known, accepted, strict=True)
            ) - drops[g]
            depth = depths[i][g]
            yes = hits[i].count(1, start, start + depth)
            # Challenger interval is [yes, yes + n - depth].
            if peak == g:
                require(yes + n - depth < low, "uncertified blocker")
            elif peak is None or order.index(g) < order.index(peak):
                require(yes >= high, "uncertified passing task")
            else:
                require(depth == 0, "challenger scored past first failure")
            evidence.append([depth, yes, low, high])
        offers.append(
            dict(
                current=current,
                leaders=leaders.copy(),
                local=latest,
                peak=peak,
                paid=[main[policy][i - 1]["paid"] for policy in p.POLICIES],
                prior=prior,
                evidence=evidence,
            )
        )
        if latest is None:
            local.append(i)
        if peak is None:
            for g, ref in enumerate(leaders):
                if scores[i][g] > scores[ref][g]:
                    leaders[g] = i
            accepted.append(i)
        previous = depths
    require(local == archive["local"], "local path mismatch")
    require(accepted == archive["receipt"]["accepted"], "peak path mismatch")
    require(verified["minimum"] == archive["receipt"]["paid"], "minimum mismatch")
    totals = verified["methods"]["main"]
    for k, policy in enumerate(p.POLICIES):
        actual = sum(row["paid"][k] for row in offers)
        require(actual == totals[policy]["paid"], "run bill mismatch")
    revisits = [row["prior"] for row in offers[1:] if row["prior"]]
    require(len(revisits) == totals["lazy"]["revisit_offers"], "wrong number of revisits")
    require(
        sum(x for rows in revisits for _, x in rows) == totals["lazy"]["reference_paid"],
        "wrong cost of revisits",
    )
    return dict(
        name=verified["name"],
        steps=steps,
        scores=scores,
        offers=offers,
        minimum=verified["minimum"],
        totals=totals,
        cadence=verified["available"],
    )


def residency(report, runs, prices):
    """Bind each verified request trace to the switch-only exhibit before pooling."""
    first = 0
    for run, bill in zip(runs, report["runs"], strict=True):
        require(run["name"] == bill["run"], "residency run mismatch")
        first += len(run["steps"])
        for method in ("record", "lazy"):
            reference = run["prices"][method]
            require(
                bill[method]["models"] == len(run["steps"])
                and all(bill[method][k] == reference[k] for k in ("paid", "switches")),
                "residency workload mismatch",
            )

    record, lazy = prices["record"], prices["lazy"]
    switches = lazy["switches"] - record["switches"]
    require(
        first == report["first_loads"]
        and report["record"] == record["paid"]
        and report["lazy"] == lazy["paid"]
        and report["switches"] == switches
        and report["answers"] == record["paid"] - lazy["paid"],
        "residency totals mismatch",
    )
    extra = report["extra"]
    for method in ("lru", "opt"):
        values = extra[method]
        traces = (bill["lazy"][method] for bill in report["runs"])
        expected = [sum(loads) - first for loads in zip(*traces, strict=True)]
        require(
            values
            and values == expected
            and values[0] == switches
            and values[-1] == 0
            and all(type(x) is int for x in values)
            and all(a >= b for a, b in pairwise(values)),
            "invalid reload counts",
        )
    require(
        all(x <= y for x, y in zip(extra["opt"], extra["lru"], strict=True)),
        "offline bound exceeds LRU",
    )
    # Only pooled reloads are needed in the page. The verifier retains each run.
    return dict(first=first, lru=extra["lru"], opt=extra["opt"])


def build(root):
    """Verify every panel and sensitivity before extracting the primary traces."""
    reports = p.verify(root, exact=True)
    prices = verify_record.verify(root)
    requests = verify_residency.verify(root)
    panels = {}
    for panel, directory, mixes in (
        ("additional", "peak_inputs", p.NEW_MIXES),
        ("development", "decision_inputs", p.v.MIXTURES),
    ):
        report = reports[panel]
        runs = []
        inputs = p.panel_runs(root / directory, mixes)
        for item, verified in zip(inputs, report["runs"], strict=True):
            name, _, _, steps, hits, info = item
            archive = p.read(root / "peaks" / panel / (name + ".json.gz"))
            require(
                name == verified["name"] == archive["run"] and info == verified["available"],
                "trajectory identity mismatch",
            )
            charges = prices[panel]["runs"][len(runs)]
            require(charges["name"] == name, "switch bill run order")
            row = trajectory(steps, hits, archive, verified, p.SIZES, p.CONFIGS["main"][0])
            row["prices"] = charges["methods"]["main"]
            runs.append(row)
        totals = prices[panel]["methods"]["main"]["totals"]
        panels[panel] = dict(
            runs=runs,
            prices=totals,
            residency=residency(requests[panel], runs, totals),
            counts=report["counts"],
            **report["methods"]["main"],
        )
    return dict(
        tasks=list(p.v.TASKS), sizes=p.SIZES, order=p.CONFIGS["main"][0],
        policies=p.POLICIES, panels=panels,
    )


def render(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    require(template.count("__DATA__") == 1, "missing or duplicated payload")
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    return template.replace("__DATA__", payload.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(build(args.root)), encoding="utf8", newline="\n")
