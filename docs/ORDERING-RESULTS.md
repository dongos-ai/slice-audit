# The fitted order saved 1.42% and missed the transfer target

The fitted order bought fewer answers than large first on **9 of 18 runs** and tied on the other nine. Mean savings were **1.424%** across runs, with a descriptive 95% interval of **0.562% to 2.568%**. The [design](ORDERING.md) required the lower endpoint to exceed 2%. The panel size, coverage and correctness checks passed. The material-gain test failed.

[Reprice an order](../ordering.html) · [Fit from incomplete logs](CENSORED-RESULTS.md) · [Frozen orders](FITTED-ORDER.md) · [How the optimizer works](ORDERING-PROOF.md) · [Independent verifier](../verify_ordering.py)

## Same releases, different bills

[Record](RECORD.md) replayed stored answers for 542 checkpoints on the same 13,598 questions across eight tasks. Each run starts with an accepted model. Each challenger must stay within three percentage points of every task’s best accepted score, rounding the allowed loss down to whole answers. The first failure stops the offer. All four orders gave **351 promotions and 173 rejections**, with identical decisions on all 524 offers and 524 model switches apiece. A switch counts a change of model between successive scorer calls within a run.

One purchase is one answer from one model. Bills include initialization and the work to establish future thresholds after every promotion, including the last. Batches hold up to 64 items. Only rejections can change the bill. Positive savings mean the fitted order costs less. The mean gives each run equal weight. The pooled percentage divides total savings by the comparator’s total bill.

| Order | Training answers | Transfer answers | Saved by fitting | Mean | Pooled | Wins / ties / losses | First failure changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Large first** | 10,360,080 | 5,631,183 | +73,854 | +1.424% | +1.312% | 9 / 9 / 0 | 0 |
| Failure rate per answer | 9,888,562 | 5,574,545 | +17,216 | +0.318% | +0.309% | 6 / 12 / 0 | 0 |
| Small first | 12,647,433 | 7,000,222 | +1,442,893 | +21.547% | +20.612% | 17 / 0 / 1 | 5 |
| Fitted training optimum | 9,882,405 | 5,557,329 | — | — | — | — | — |

Large first was the primary comparator because it had already beaten small first on both earlier panels. The other contrasts are descriptive. Even small first won once, on DCLM 1B seed 4, where fitting cost 985 extra answers (−0.273%).

The fitted, large-first and rate orders all check BoolQ first. A rejection there costs the same for all three. When the same failure occurs later, moving passing tasks behind it can save work without changing the reported blocker. BoolQ explained 160 of the 173 rejections when checked first. All three bills tied on nine runs. Eight of these ties also matched the cheapest order for that run. On Falcon 750M seed 15 a hindsight order could still save 24 answers.

## Which runs carried the result?

DCLM supplied 62,270 of the 73,854 saved answers. Leaving it out reduced the mean to 0.541%. Each omission below retains the other 12 runs and the original fitted order.

| Group | Runs | Rejected / offered | Large first | Fitted | Saved | Mean | Mean if omitted |
|---|---:|---:|---:|---:|---:|---:|---:|
| DCLM · `dclm-baseline-top-fw-10p` | 6 | 34 / 174 | 2,174,002 | 2,111,732 | +62,270 | +3.191% | +0.541% |
| Dolma · `dolma1.7-no-flan` | 6 | 88 / 175 | 1,523,994 | 1,519,834 | +4,160 | +0.510% | +1.881% |
| Falcon · `falcon-with-cc-top-tulu-10p` | 6 | 51 / 175 | 1,933,187 | 1,925,763 | +7,424 | +0.571% | +1.850% |
| 750M | 9 | 124 / 281 | 2,705,433 | 2,647,387 | +58,046 | +2.361% | — |
| 1B | 9 | 49 / 243 | 2,925,750 | 2,909,942 | +15,808 | +0.487% | — |

The run statistic is `1 − fitted / large first`. The worst value was zero, first attained in filename order by Dolma 1B seed 2. DCLM 750M seed 14 had the largest gain.

| Mixture | Size | Seed | Large first | Fitted | Answers saved | Share saved |
|---|---:|---:|---:|---:|---:|---:|
| DCLM | 1B | 2 | 358,530 | 355,266 | +3,264 | +0.910% |
| DCLM | 1B | 4 | 365,748 | 361,396 | +4,352 | +1.190% |
| DCLM | 1B | 5 | 358,668 | 350,476 | +8,192 | +2.284% |
| DCLM | 750M | 14 | 279,501 | 254,439 | +25,062 | +8.967% |
| DCLM | 750M | 15 | 237,809 | 229,425 | +8,384 | +3.526% |
| DCLM | 750M | 2 | 573,746 | 560,730 | +13,016 | +2.269% |
| Dolma | 1B | 2 | 315,331 | 315,331 | 0 | 0% |
| Dolma | 1B | 4 | 208,600 | 208,600 | 0 | 0% |
| Dolma | 1B | 5 | 327,635 | 327,635 | 0 | 0% |
| Dolma | 750M | 14 | 135,974 | 131,814 | +4,160 | +3.059% |
| Dolma | 750M | 15 | 99,662 | 99,662 | 0 | 0% |
| Dolma | 750M | 2 | 436,792 | 436,792 | 0 | 0% |
| Falcon | 1B | 2 | 347,927 | 347,927 | 0 | 0% |
| Falcon | 1B | 4 | 337,592 | 337,592 | 0 | 0% |
| Falcon | 1B | 5 | 305,719 | 305,719 | 0 | 0% |
| Falcon | 750M | 14 | 149,874 | 145,586 | +4,288 | +2.861% |
| Falcon | 750M | 15 | 237,719 | 237,719 | 0 | 0% |
| Falcon | 750M | 2 | 554,356 | 551,220 | +3,136 | +0.566% |

## What hindsight buys

The subset solver fit 35 earlier runs with 998 offers. Independent pricing of all 40,320 orders confirmed two training optima. The locally recorded tie break fixed one before obtaining the [transfer archives](ordering.json). There was no external registration.

On transfer, **534 orders were strictly cheaper** and two matched the fitted bill, including the fitted order itself. The uniform average was 6,328,878 answers rounded to the nearest answer. The most expensive cost 7,132,456. The 24 cheapest each cost 5,537,425, saving a further 19,904. The first in [task-index order](FITTED-ORDER.md) was `2, 4, 7, 0, 1, 3, 5, 6`. Picking a separate winner for every run would cost 5,512,167. Both optimizations used the test responses.

## Can the next checkpoint start from a saved state?

In the [restart replay](../scripts/restart_session.py), serialize the [one-visit session](../src/record_session.py) before the first offer and after every vote. Restore into a new instance, compare exact requests to uninterrupted execution and check each bill against the stored receipt. Run `python -B -m scripts.restart_session results` with NumPy installed.

| Order | Restores | Callback requests | Answers | Largest snapshot, bytes |
|---|---:|---:|---:|---:|
| Small | 542 | 110,517 | 7,000,222 | 821 |
| Large | 542 | 89,110 | 5,631,183 | 821 |
| Failure rate | 542 | 88,225 | 5,574,545 | 822 |
| Trained | 542 | 87,956 | 5,557,329 | 823 |

All four replays recovered the same 524 switches each. These sizes refer to the serialized decision state. They exclude the model weights, callback and input data. The test interrupts at offer boundaries only.

## Evidence and limits

The first reduction stopped on the archive directory `Falcon-with-cc-top-tulu-10p`, capitalized differently from the external name. After a narrow name fix, all three sources were reduced again from the same checked digests. All 18 runs qualified. There were no absent runs or singletons. DCLM 750M seed 2 ends at 62,500 and lacks the nominal 63,589 checkpoint. All 50 observed nonzero checkpoints were kept.

The [interval](../scripts/ordering_report.py) uses 10,000 paired resamples of 18 runs with replacement in filename order, Python `Random(47519).randrange` and linearly interpolated percentiles. Related training and shared questions limit independence. The interval describes sensitivity to the measured runs. These are different mixtures in the same families. The result establishes neither faster inference nor transfer to new tasks, families or adaptive choices that respond to the blocker.

Run `python -B -S verify_ordering.py --json` from the repository root to check the input identities, prefixes, verdicts, switch counts and exhaustive prices. [ordering.sh](../ordering.sh) runs the reproduction workflow.
