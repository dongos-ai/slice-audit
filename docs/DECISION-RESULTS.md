# Keep the incumbent after a rejected update

[Protocol](DECISIONS.md) · [First-error proof](FEEDBACK.md) · [Counterexamples](../feedback.html) · [API](../src/incumbent.py) · [Data](../results/decisions/) · [Independent verifier](../verify_decisions.py)

On **518 checkpoints across 18 additional training runs**, sharing question orders saved **11.73%** of purchased scores relative to fresh orders. Both policies kept every reusable response. Allowing for one extra eleven-bit message under a conservative correction cost **7.56% more** than fresh orders. Both directions held in all 18 runs. This is a simulation of release decisions on AI2’s archived answers. One score is one model answering one item.

![Paid score savings against fresh orders for all 18 runs. The direction changes when the audit protects against an extra message.](../results/decisions/figure.svg)

## What happens after a rejection?

The [fixed-chain study](CHAIN-RESULTS.md) compared A to B, then B to C, regardless of the first decision. Here a blocked B leaves A in place. A surviving model keeps the responses bought so far. The challenger receives no advance screening. Its 13,598 potential responses are charged only as requested. A successful challenger becomes the new reference, with its partial cache. Decisions continue through all remaining offers, including those following an audit error.

The full sweep blocked 168 of 500 challengers across eight tasks. In Falcon-with-CC 750M seed 2, the checkpoint at 30,000 survived 13 consecutive rejections before 46,250 replaced it. Each approval changes the incumbent. A rejection keeps it. No software in this study deploys models.

## What the controller can see

Within each training run, the controller may choose its next pair using only previous ship or block verdicts and outside information, including controller randomness, jointly independent of the order draws. The first wrong verdict must lie on the path a full census would take. This observation gives an **unconditional per-run bound of 2.5% for any disagreement** with the local census under uniform hidden orders. It does not give the error probability conditional on an approval. It also does not bound unseen-task risk, generalization or total decline since the first model.

Every checked answer must be a fixed function of the model and item. The controller must not learn stopping times, queried IDs, which task blocked, cache hits, costs or diagnostics during selection. The Python callback interface does not enforce isolation. Seeding a public replay is appropriate here because the model arrays are already fixed.

[Five bits can break the guarantee](STRATA.md). Given one extra message chosen from up to 2,048 possibilities after the first comparison, a sufficient correction is to multiply subsequent risk denominators by 2,048. This **Limited** variant pays for that information whether it is used or not. No signal was sent and no policy optimized against the sample. This comparison measures the price of this particular correction. The [restart experiment](RESTARTS.md) considers an alternative when reviewers need a full transcript.

## What was actually paid

The 32 repetitions per run give 576 paths per policy. The 2.5% guarantee applies to a single run. It does not cover all 576 paths or policies simultaneously. A path with one wrong local verdict counts as an error path even if a later decision repairs it. In the forced variants the reference follows the complete census path regardless of what the sampled audit reports. Only the choice of reference is forced. Each policy still pays for the responses it needs and gets its own cache.

| Policy | Paid | Reused | False clearances | False blocks | Offers to a different reference | Wrong final model |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 147,885,268 | 65,237,372 | 1 | 0 | 1 | 0 |
| Shared | 129,968,229 | 83,510,779 | 0 | 0 | 0 | 0 |
| Limited | 158,792,503 | 117,427,845 | 0 | 0 | 0 | 0 |
| Forced fresh | 147,887,269 | 65,243,307 | 1 | 0 | 0 | 0 |
| Forced shared | 129,968,229 | 83,510,779 | 0 | 0 | 0 | 0 |
| Full sweep, charged 32 times | 225,400,448 | — | — | — | — | — |

Shared paid for 17,917,039 fewer scores than fresh. It actually requested 356,368 **more** scores before reuse. The extra 18,273,407 cache hits more than covered the difference. A high hit count alone gives the wrong ranking. Limited got the most hits and still paid more than either uncorrected policy.

Pooled savings relative to fresh were 12.12%. The primary result gives each run the same weight. For each, subtract the ratio of shared to fresh mean charges from one, then average the 18 fractions. Across 10,000 whole-run resamples the descriptive 95% interval was **10.24%–13.06%**. The interval describes sensitivity to resampling these 18 related runs. Replays of the same model do not generate independent training runs. The task suites, training sources and seeds can overlap between studies.

| Runs included | Verdict-driven saving | Forced-path saving |
|---|---:|---:|
| All 18 | 11.7281% | 11.7293% |
| DCLM baseline top 10%, six runs | 12.62% | 12.62% |
| Dolma 1.7 without Reddit, six runs | 11.88% | 11.88% |
| Falcon with CC, six runs | 10.68% | 10.69% |
| 1B, nine runs | 13.72% | 13.73% |
| 750M, nine runs | 9.73% | 9.73% |

Individual run means ranged from 3.19% to 16.74%. The forced-path lower endpoint also exceeded 10%. Every mixture favored sharing, the shared policy cost less than a full sweep, and each live policy erred on fewer than 2.5% of paths. The [local materiality checks](DECISIONS.md#error-and-cost-criteria) passed. Observing no shared errors on 576 paths does not establish zero risk. The earlier fixed-chain panel had a [real shared miss](CHAIN-RESULTS.md#one-missed-regression).

## An error can disappear while its cost persists

Run `python -S scripts/decision_miss.py`. In repetition 16 of Falcon-with-CC 1B seed 5, Fresh accepted step 65,000 against 60,000. On the first 512 BoolQ items the challenger improved from **314 to 332** correct. Clearing wealth rose from 756.01 at 448 questions to 2,359.91 at 512, crossing the 1,080 threshold. All tasks eventually cleared. The census fell from **2,082 to 1,981** out of 3,270, a loss of 101 against 98 allowed. This is a real checkpoint contrast and a sampled error in replay.

| Next challenger | Actual fresh comparison | Forced fresh comparison | Paid difference |
|---|---:|---:|---:|
| 67,500 | 6,010 | 8,656 | −2,646 |
| 69,369 | 5,517 | 4,872 | +645 |

Both paths accepted 67,500. They reached that reference with different partial caches, so the final offer still cost different amounts. Both selected 69,369. Fresh bought 2,001 fewer responses on the mistaken path. Forcing both paths to use the census incumbent changes the estimated saving by only 0.0012 percentage points.

## What if the benchmark itself moves?

A separate [cumulative drift check](../scripts/drift.py) takes all 500 **census** decisions as given. Of 332 accepted challengers, 13 fell more than three points below their run’s first model on at least one task. Those cases occurred in three runs. Against each task’s previous best accepted score, 44 updates crossed that limit in 14 runs. Each accepted model counts at most once per comparison rule.

Falcon-with-CC 750M seed 2 answered 2,033 of 3,270 BoolQ items correctly at step 12,500. By step 58,750 it answered 1,849 correctly. Step 60,000 answered 1,782. The local loss of 67 is only 2.05 percentage points, yet the drop from the earlier high is **7.68 points**. Even perfect audits admit this update because each local comparison has its own reference. Enforcing an anchor throughout training would create a different release path.

## What entered the panel

The [three input archives](decisions.json) come from the same pinned [AI2 DataDecide release](https://huggingface.co/datasets/allenai/DataDecide-eval-instances/tree/23f3b2e186ca6c39026e3efa00e4af397680c075/models). Archive sizes total 14,429,397,902 bytes. Include every eligible nonzero checkpoint, without interpolating steps. The [schedule ledger](../results/decisions/schedule.json) records the irregular runs. DCLM top 10% 750M seeds 14 and 15 lack steps 1,250 through 16,250 on the 1,250-step grid. Dolma without Reddit 1B seed 4 lacks 60,000. Extra DCLM steps are 58,852 for 1B seed 5 and 63,599 for 750M seed 2. These differences can affect the workloads. The 18 paths are not equally spaced in training time. See [data provenance](TRAJECTORIES.md#data-and-model-provenance).

## Reproduce this panel

~~~sh
python -S verify_decisions.py
python -S scripts/decision_miss.py
python -S scripts/drift.py
python -S verify_decisions.py --exact
~~~

The quick check recovers votes from full answers, verifies bounds on the charges and reconciles the published totals and bootstrap. The exact option independently reconstructs sampled orders, stopping evidence and actual cached identities for all **80,000** recorded comparisons. Both begin with the reduced correctness matrices. [Source replay](VERIFICATION-V2.md) checks the three upstream archives and reconstructs the matrices first.
