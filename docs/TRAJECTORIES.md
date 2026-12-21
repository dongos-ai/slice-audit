# How much does an audit save when the reference also costs money?

**Recommended reading order** · [Interactive results](../trajectory.html) · [Frozen design](CHECKPOINTS.md) · [Proof](PROFILE.md) · [Every comparison](../results/trajectory/edges.csv) · [Replay the errors](../results/trajectory/misses.json)

## A different question from the first experiment

The original multilingual study blocked an update if it broke more than 5% of a language's *previously correct* answers. The release rule here permits a **net accuracy drop of three percentage points** on each task. This distinction has a large effect on the measured mix of updates. On 525 adjacent model checkpoints the original retention rule would block 500. The net rule blocks 106. A team responsible for preserving specific behaviors could reasonably prefer the stricter requirement. A weak gate does not become a good one because the audit gets cheaper.

The observed mix below comes from actual pretraining checkpoints. The models were trained and originally evaluated by AI2. These are **counterfactual evaluation costs**. The comparisons are not records of a production release queue. Reusing someone else's recorded predictions does not save the resources already spent obtaining them.

## Results

Each of the 18 training trajectories counts equally in the relative effects. First average costs across 32 randomized audits of every candidate within a run. Then take the percentage change relative to the comparator in that run, and finally average those percentages. The table of question counts instead weights individual comparisons equally. The two summaries have different denominators.

| Reference arrangement | Candidates | Saving vs anytime uniform | Saving vs six fixed looks | Saving vs full evaluation |
|---|---:|---:|---:|---:|
| Baseline already scored, adjacent pairs | 525 | **6.33%** | 21.03% | 59.56% |
| Buy a full reference separately for every pair | 525 | 1.95% | 7.11% | 29.78% |
| A continuous chain, last checkpoint can stop early | 525 | 0.61% | 0.88% | 2.49% |
| Require full scores on every checkpoint | 525 | 0% | 0% | 0% |
| Buy one reference for up to four challengers | 426 | **3.06%** | 13.07% | 49.78% |

The primary 95% interval for 6.33% is **3.59% to 8.92%** under 10,000 whole-trajectory resamples. The decision rule frozen locally before scoring the held-out trajectories was met. The one-reference-to-four scenario gives **1.58% to 4.58%**. The candidates in that scenario can be more distant from the reference, so it changes both amortization and the prediction problem. The chain calculation completes all missing evaluations of each model used as the next reference. It assumes saved scores remain reusable. When running a fixed suite already produces detailed score reports required by the next team, the defensible incremental saving can be zero.

![Costs under different ways of acquiring the reference](../results/trajectory/figure.svg)

| Method | All questions per audit | Passing updates | Failing updates | Mean submissions | False clear | False block |
|---|---:|---:|---:|---:|---:|---:|
| Six looks | 6,989 | 7,202 | 6,148 | 5.5 | 5 | 8 |
| Anytime uniform | 5,899 | 6,480 | 3,601 | 26.7 | 3 | 0 |
| Always split by prior correctness | 6,222 | 6,710 | 4,293 | 31.3 | 0 | 0 |
| Split and use other-task priors | 5,758 | 6,148 | 4,215 | 29.2 | 0 | 0 |
| **Route using other tasks** | **5,481** | **5,955** | 3,604 | 26.7 | 3 | 0 |

Each method faced 3,392 audits of failing updates and 13,408 of passing updates. Errors are counts. These replications reuse the same models and items. Two of the always-split variants observed no errors on this table. That is not an assurance of zero risk. At the anchored cadence routing had six false clearances and one false block. More submissions can erase the compute advantage on high-latency services.

**The useful difference is on passing candidates.** Uniform and routing took essentially the same work to block a failing update. Most of the measured savings came from clearing passing updates more cheaply. Splitting unconditionally was *more expensive* than anytime uniform. This makes the pilot decision worth testing. The strongest point of comparison is the second line, which already benefits from anytime inference.

### Where the average hides the answer

All nine 1B trajectories improved. Their average relative saving was 10.98% with a descriptive interval of 9.45% to 12.64%. Only four of nine 750M trajectories improved. Their mean was 1.67% with an interval of −1.03% to 4.69%. Training schedules and seeds differ, so this comparison cannot isolate the causal effect of parameter count. Leaving out one data mixture at a time gave 5.84% to 6.96%. Three mixtures do not establish transport to other model families.

The largest mean penalty came on Dolma 1.7, 750M, seed 2, step 42,500 to 43,750. The model gained 636 correct answers overall and passed. Routing took 7,626 questions against 5,552 for uniform. A single candidate cost **2,074 more questions**. [Sorted costs](../results/trajectory/counterexamples.csv) retain improvements and penalties. The routed and pooled policies differ in how they sample the pilot, which tasks they split and what the scheduler sees. This comparison measures the combined effect. It cannot isolate the contribution of the 12% cutoff or establish how well one task predicts another.

### The one-answer boundary case

DCLM baseline, 750M, seed 14 improved from 7,534 to 7,643 correct at step 27,500. OpenBookQA lost 38 previously correct answers and recovered 22. The full gate permits a drop of 15 out of 500. This loss of **16** crosses the threshold by one. Two of the 32 adjacent audits cleared the update. The same pair is also an anchor comparison. The same replay seeds for that pair do not constitute a second independent failure.

Use [the miss reconstruction](../scripts/missed.py) to follow all erroneous routed decisions, including the cost, actual counts, pilot branch, maximizing null, and likelihood evidence for each queried batch. Replaying requires the original candidate's full correctness bits, which are never exposed to the online sampler. Increasing the risk denominator or verifying borderline decisions by census has a real cost. Selecting a different random seed after inspecting an error invalidates the original experiment.

## Data and model provenance

[AI2 DataDecide](https://arxiv.org/abs/2504.11393) records evaluations of models pre-trained on different corpora. The [instance archive](https://huggingface.co/datasets/allenai/DataDecide-eval-instances) provides judgments for [OLMES](https://arxiv.org/abs/2406.08446) tasks. We retained eight tasks with 13,598 questions and selected the published per-character normalized metric before evaluating the held-out mixtures. HellaSwag and the MMLU subtasks are excluded. The [reader](../scripts/datadecide.py) checks class choices and labels, orders question IDs, verifies alignment, drops step zero and retains only Boolean correctness, size, task names and step metadata. All available nonzero checkpoints for 750M and 1B are included. C4 is development only. The 543 test checkpoints are from DCLM baseline, Dolma 1.7 and FineWeb-Edu. Tests can share examples, infrastructure and data histories.

Where a source row has no native identifier, including on WinoGrande, alignment relies on document position and the correct choice. The archive checks cannot detect every possible text substitution or reordering that preserves those fields.

Contains information from Allen Institute for AI's DataDecide evaluation instances, made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Derived arrays and tables are identified here as transformations. No raw question text or weights are in the distribution. The separate ARC inference study uses different prompts, models and inference code. Its ARC questions may overlap with these. No evidence of independent human review, deployment or external adoption is claimed.

## What to rerun

With NumPy 2.2.6 and Python 3.12, run `bash trajectories.sh`. This reconstructs both cadences, recomputes intervals, checks small cases exactly and regenerates the explorer. The 525 adjacent and 426 anchor comparisons overlap on 114 pairs. The same pair uses the same 32 draws for each of five policies in either cadence. The 152,160 rows therefore cover **837 distinct pairs** and 133,920 unique combinations of pair, draw and policy. Summaries treat each cadence separately.

Set `REDUCE=1` for retrieval and reduction of four pinned archives. Use `SLICE_CACHE` for downloads, `SLICE_OUT` for reruns and `WORKERS` for CPU parallelism. Archive-level matching is in [the integrity checks](TRAJECTORY-CHECKS.md). For a local inference service see [the bounded interface](INTEGRATE.md).
