# A fresh draw buys a full diagnostic

[Plan](RESTARTS.md) · [Proof](RESTART-PROOF.md) · [Results](../results/restarts/) · [Check](../verify_restarts.py) · [Implementation](../src/incumbent.py)

What should an auditor do if engineers need to see the first comparison in detail? With one independent redraw after the first verdict, the audit saved **11.02%** of the scores paid under an independently randomized order at every offer. It retained **93.96%** of the mean saving available when the controller sees only verdicts. Even paying for permission to send a single eleven-bit diagnostic using the conservative multiplicity correction cost **7.56% more** than fresh orders. These directions held in all 18 training runs.

## What changes at a boundary

Choose group lengths up front. Allow the controller to see completed queries and evidence at each boundary, then use a new private order. Answers from an earlier group remain in the cache. Each comparison has its own evidence calculation and still uses the entire run length for error accounting. The [finite example](RESTART-PROOF.md#a-finite-check-where-disclosure-matters) gives a controller that uses the disclosure. Its exact error probability falls from one to 2/680 when the order is redrawn.

Here the challenger schedule stays fixed. The experiment prices permission to disclose. It cannot tell us whether engineers would use that information well. It also makes no timing claim.

## Bills and mistakes

The 518 checkpoints form 500 offers in 18 runs of 750M and 1B models. Each policy has 32 draws per run, or 576 paths. A request is one score for one model on one item. Identical model and item pairs already available on that path are free. We continue after a disagreement. Rejections keep the incumbent.

The bill sums over all paths. Saving is computed **within each run** as one minus its paid count divided by the corresponding Fresh count, then averaged equally over runs. The range and win count compare the 18 run totals. The descriptive 95% intervals use the same 10,000 paired whole-run resamples as the [incumbent study](DECISION-RESULTS.md). They measure sensitivity to the mix of these related runs. Repetitions supply no extra training runs.

| Policy | Requests | Reused | Paid | Saving | 95% interval | Run range | Wins | False clears / blocks | Wrong final |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| Fresh | 213,122,640 | 65,237,372 | 147,885,268 | 0.00% | — | — | 0 | 1 / 0 | 0 |
| Every two | 212,724,404 | 72,957,747 | 139,766,657 | 5.29% | 4.48% to 6.08% | 1.78% to 8.16% | 18 | 1 / 0 | 0 |
| Every four | 213,303,470 | 78,196,775 | 135,106,695 | 8.35% | 7.10% to 9.51% | 1.96% to 12.75% | 18 | 1 / 0 | 0 |
| Every eight | 213,236,820 | 80,824,771 | 132,412,049 | 10.16% | 8.91% to 11.32% | 3.57% to 14.42% | 18 | 1 / 0 | 0 |
| Once | 213,499,972 | 82,609,066 | 130,890,906 | 11.02% | 9.46% to 12.40% | 2.05% to 15.95% | 18 | 0 / 0 | 0 |
| Shared | 213,479,008 | 83,510,779 | 129,968,229 | 11.73% | 10.24% to 13.06% | 3.19% to 16.74% | 18 | 0 / 0 | 0 |
| Limited | 276,220,348 | 117,427,845 | 158,792,503 | −7.56% | −10.24% to −5.58% | −25.72% to −3.16% | 0 | 0 / 0 | 0 |

Once releases the complete record after the first verdict. Every two, four and eight repeat disclosure at those fixed intervals. Shared releases only verdicts. Limited allows a single message chosen from 2,048 possibilities after the first verdict and tightens every subsequent threshold accordingly. Its bill illustrates the cost of that sufficient correction. It gives no lower bound on what eleven bits must cost.

Once spent 922,677 more than Shared. It requested 20,964 extra scores and lost 901,713 cache hits. Against Fresh it saved 16,994,362 scores in total. Dividing that pooled difference by the pooled fresh bill gives 11.49%. The run-weighted 11.02% answers the prespecified question.

### Four appearances of one false approval

The same Falcon-with-CC 1B seed 5 comparison went wrong on draw 16 at zero-based offer 24. Fresh and all three periodic policies start a group at that offer. The design deliberately pairs their new orders. Each passed step 65,000 against 60,000 despite losing 101 of 3,270 BoolQ items, with 98 allowed. Their caches differed. They paid 6,862, 7,675, 7,448 and 7,788 scores respectively. These are four appearances of a common unlucky sample.

Each of those paths compared one further challenger against a different incumbent than the census, then returned to the census path. The [miss reconstruction](DECISION-RESULTS.md#an-error-can-disappear-while-its-cost-persists) shows the resulting change in charges. No final choice differed. The unconditional guarantee of at most 2.5% applies separately to one run under the proof assumptions. Zero observed errors in other arms cannot establish zero risk.

## Reproduce

~~~sh
python -S verify_restarts.py
python -S verify_restarts.py --exact
~~~

The first command verifies bills, controls, local census truth and summaries. The second regenerates all 112,000 sampled decisions and purchases from the [reduced input](../results/decision_inputs/). The [pipeline](../restarts.sh) runs the original estimators. Related disclosures include the [planned group sequence](COVERAGE-RESULTS.md) and [one least represented group](LEAST-RESULTS.md).
