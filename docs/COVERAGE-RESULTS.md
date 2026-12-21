# What it costs to publish a coverage plan

[Change the report](../coverage.html) · [Local plan](COVERAGE.md) · [Proof](COVERAGE-PROOF.md) · [Tables](../results/coverage/) · [Implementation](../src/coverage.py)

If a reviewer needs to know which groups would appear in each batch, refresh the order of those **labels** between offers. Keep a private random ordering of the items within each group. Across the 18 training runs, a plan with 32 groups per task saved **11.31%** against fresh item orders. That preserves **96.43%** of the mean saving available to a controller seeing only verdicts.

![Group 3 receives more slots after refreshing. The second panel shows how savings vary with the granularity of the planned coverage report.](../results/coverage/figure.svg)

## Exactly what is disclosed

Give local item $i$ the label $\lfloor i\min(g,n)/n\rfloor$ on a task of size $n$. These balanced groups are artificial. They have no demographic or semantic interpretation. Each group keeps a private list of its items in random order. For each offer, shuffle a new string of the group labels with the required counts. Read the next item on the indicated list, starting all lists from the beginning on each offer.

Only after a verdict may the controller see that full string, including the unrealized suffix. **Never truncate at the observed stopping point.** For a task that stopped at 128, a report about the first 256 slots still describes all 256 planned slots. Nothing else about the stopping time, responses or price can cross the boundary. A reviewer who needs those details can use [periodic restarts](RESTART-RESULTS.md).

## Six resolutions on the same questions

The 518 checkpoints form 500 offers in 18 runs of 750M and 1B models. Each policy has 32 draws per run, or 576 paths. A request is one score for one model on one item. Identical model and item pairs already available on that path are free. We continue after a disagreement. Rejections keep the incumbent.

The bill sums over all paths. Saving is computed **within each run** as one minus its paid count divided by the corresponding Fresh count, then averaged equally over runs. The range and win count compare the 18 run totals. The descriptive 95% intervals use the same 10,000 paired whole-run resamples as the [incumbent study](DECISION-RESULTS.md). They measure sensitivity to the mix of these related runs. Repetitions supply no extra training runs.

| Policy | Requests | Reused | Paid | Saving | 95% interval | Run range | Wins | False clears / blocks | Wrong final |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| One label per ID | 213,122,640 | 65,237,372 | 147,885,268 | 0.00% | — | — | 0 | 1 / 0 | 0 |
| 512 groups | 213,658,250 | 75,350,209 | 138,308,041 | 6.28% | 5.34% to 7.11% | 0.49% to 9.14% | 18 | 0 / 0 | 0 |
| 128 groups | 213,648,872 | 80,919,409 | 132,729,463 | 9.98% | 8.80% to 11.06% | 3.48% to 14.30% | 18 | 0 / 0 | 0 |
| 32 groups | 213,406,328 | 82,791,735 | 130,614,593 | 11.31% | 9.85% to 12.59% | 2.73% to 16.16% | 18 | 0 / 0 | 0 |
| 8 groups | 213,529,486 | 83,377,573 | 130,151,913 | 11.59% | 10.04% to 12.96% | 2.55% to 16.54% | 18 | 0 / 0 | 0 |
| One group | 213,479,008 | 83,510,779 | 129,968,229 | 11.73% | 10.24% to 13.06% | 3.19% to 16.74% | 18 | 0 / 0 | 0 |

The 32-group policy requested 283,688 more scores than Fresh and reused 17,554,363 more, reducing the bill by 17,270,675. More detailed reports retained less of the saving in this sweep. This trend is empirical. Adaptive stopping and changed purchase histories can reverse a comparison on a particular path.

One group exposes no information about item order and reproduces Shared. One label per item reproduces Fresh, including [its single false clearance](DECISION-RESULTS.md#an-error-can-disappear-while-its-cost-persists). That path compared one further challenger to a different reference. No final model differed. The other five policies produced no observed disagreement. The 2.5% bound concerns a single run under the [proof assumptions](COVERAGE-PROOF.md). The same archive supplies all six curves. The challengers never exploit the reports in this replay.

## A controller that does use the report

In the [constructed example](STRATA.md), pick the model that fails on 62 items from the least covered group. The [viewer](../coverage.html) fixes the first offer for both policies. Group 3 appears once among 256 planned slots, at draw 34. Reusing the first order incorrectly clears the model. With a fresh label plan, that group appears 12 times. The prefix contains 11 losses. The audit eventually blocks at the census. The first 256 requests share 207 items with the old prefix.

This is one illustrative change of verdict. The expected overlap at two prespecified depths of 256, averaging over all such plans, is **209.303750** items for 32 groups of 64. The same calculation gives 32 with fresh item orders and 256 for a shared order. Selecting a surviving pair by its stopping history can change these means. The [five-bit experiment](LEAST-RESULTS.md) asks how much overlap remains possible if the reviewer only needs one group name.

## Check the computation

~~~sh
python -S scripts/group_overlap.py
python -S verify_coverage.py
python -S verify_coverage.py --exact
~~~

The exact check reconstructs 96,000 decisions from the reduced answer arrays, including orders, cache identities and model changes. The [full replay](../coverage.sh) regenerates the study and viewer.
