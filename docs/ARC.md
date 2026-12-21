# What does a saved evaluation cost on one GPU?

[Checkpoint design](CHECKPOINTS.md) · [Identity amendment](WEIGHTS.md) · [Inspect the weights](../identity.html) · [Fixed-chain timing plan](ARC-CHAIN.md) · [Scorer](../src/harness.py)

This study scores the actual Pythia-2.8B model at eight frozen training steps. One experiment starts with a scored baseline. A second starts with no computed answers and allows only one active model. Both query uncached model predictions and check those predictions against an independently recorded census. The larger [DataDecide study](CHAIN-RESULTS.md) replays archived responses. The two studies share some ARC questions and use different prompts, model families and checkpoints.

## What the corrected runs show

The [eight censuses](../results/arc/census.csv) cover 28,384 question evaluations and 113,504 answer choices. Each census took 83.94–91.79 s on a shared RTX 5070 Ti after initialization. Direct teacher forcing checked 12 questions per model. All 96 question-level predictions agreed with the harness. The largest absolute difference in choice log likelihood was 0.000003815.

A separate process [repeated step 143k](../results/replica/step143000.json). The [repeated answer file](../results/replica/step143000.npz) matches the [original](../results/arc/step143000.npz) byte for byte, including predictions, labels, choice counts, margins and suite identity. The repeated census took 86.14 s and the [original](../results/arc/step143000.json) took 91.79 s. The repeat and its [latency trace](../results/replica/latency-143000.npz) serve only as a reproducibility check. All counts and estimates above and below exclude that repeat.

All seven updates passed the net-accuracy rule. Four failed retention, including two of the five late updates. The same response can be a win under one rule and a failure under the other. On ARC Challenge from 120k to 138k, 42 answers became correct and 24 became wrong. That is a net gain of 18, but losing 24 of 364 previously correct items exceeds the allowed 18. See [both tasks and every transition](../results/arc/comparisons.csv).

| Steps in thousands | Challenge correct | Easy correct | Total correct | Net verdict vs previous | Retention verdict |
|---:|---:|---:|---:|---|---|
| 100 | 384 | 1,390 | 1,774 | Initial | Initial |
| 120 | 364 | 1,389 | 1,753 | Pass | Block |
| 138 | 382 | 1,376 | 1,758 | Pass | Block |
| 139 | 383 | 1,389 | 1,772 | Pass | Pass |
| 140 | 373 | 1,381 | 1,754 | Pass | Block |
| 141 | 382 | 1,392 | 1,774 | Pass | Pass |
| 142 | 371 | 1,397 | 1,768 | Pass | Block |
| 143 | 387 | 1,397 | 1,784 | Pass | Pass |

At a scored reference, the routed net audit asked for 1,085 candidate answers on average over all seven updates and 955 over the five late updates. Anytime uniform asked for 1,783 and 1,717. On the full panel the pooled split used still fewer than routing, 1,031. These averages are [replays](../results/arc/summary.json). Since the panel contains no true net regressions it cannot establish empirical sensitivity for that test.

## Live timing with an already scored reference

Compare step 143,000 to the complete baseline at 142,000. Load the candidate once. After separate input and teacher-forcing checks, run the four policies in a different seeded order within each repetition. Discard response caches between policies. The distribution calculations can reuse cached profiles in this experiment. The [smaller candidate screen](SCALE.md) clears the profile caches before each timed trial. Count selection, tokenization, choice scoring, stopping and GPU synchronization. Exclude initial model loading and post-timing agreement checks. [The twelve rows](../results/arc/bench-143000.csv) report each draw and [the summary](../results/arc/timing.csv) takes medians column by column.

| Rule | Rep 0, s | Rep 1, s | Rep 2, s | Median, s | Median questions | Median choices |
|---|---:|---:|---:|---:|---:|---:|
| Full census | 107.86 | 110.84 | 118.67 | 110.84 | 3,548 | 14,188 |
| Fixed six looks | 37.87 | 81.01 | 55.64 | 55.64 | 1,792 | 7,168 |
| Anytime uniform | 61.43 | 52.99 | 62.41 | 61.43 | 1,920 | 7,676 |
| Routed | **23.07** | **25.71** | **37.40** | **25.71** | **832** | **3,330** |

All twelve decisions matched the census. The online checker compared **24,660** submitted question results (98,616 choices) against the stored predictions with zero differences. The warm log retains per-trial totals and mismatch counts. The next study also retains every requested item. All rows passed the accuracy rule. That makes this a timing example, with no estimate of how often a failing model would slip through.

The median of paired fractional time savings for routing was **51.47% against anytime uniform** and **76.80% against census**. Each fraction uses the same repetition on both sides before taking the median. Dividing the two separate median seconds gives a different statistic. The median throughputs were 32.52 questions/s for routing and 32.01 for census. The gain mainly came from evaluating fewer questions. The input family, the specific late update, serialized questions and one shared desktop limit transfer.

## Live timing with one model resident at a time

**With reloads charged, sharing was slower than fresh orders in two of three paired trials. Both early-stopping methods beat a full sweep in all three.** The [design](ARC-CHAIN.md) requires all three paired trials to be faster, with every prediction matching the census, before calling the improvement consistent. The [viewer](../arc.html) lets you inspect each trial and its unused purchases.

Load six successive Pythia-2.8B checkpoints from 138k to 143k. Start each trial with no paid answers and allow one resident model. The [timer](../scripts/arc_chain.py) starts after process startup, initial library imports, question parsing and GPU setup. It includes model loads, repeated file checks, every submitted question and final GPU synchronization. Modules imported on first use inside the [model loader](../src/harness.py) can contribute to the first load. Validation against the census follows the stop time. The operating system can retain file pages.

Both early-stopping methods can buy missing reference answers ahead of time in windows of up to 512 per active task. The challenger still advances 64 questions at a time. A full sweep scores each model once. The five net comparisons passed under the census and in each timed run.

| Draw | Order | Questions | Choices | Reused | Unused | Loads | Load s | Other s | Total s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | census | 21,288 | 85,128 | 0 | 0 | 6 | 27.92 | 678.76 | 706.68 |
| 0 | fresh | 9,161 | 36,639 | 986 | 1,187 | 10 | 48.01 | 292.30 | 340.31 |
| 0 | shared | 9,216 | 36,836 | 3,008 | 1,984 | 16 | 77.27 | 293.13 | 370.40 |
| 1 | fresh | 10,748 | 42,972 | 1,325 | 1,193 | 14 | 67.14 | 340.54 | 407.68 |
| 1 | shared | 10,368 | 41,454 | 3,200 | 1,920 | 18 | 86.80 | 328.42 | 415.23 |
| 1 | census | 21,288 | 85,128 | 0 | 0 | 6 | 28.14 | 678.11 | 706.24 |
| 2 | shared | 9,536 | 38,127 | 3,072 | 1,600 | 14 | 67.59 | 301.16 | 368.75 |
| 2 | census | 21,288 | 85,128 | 0 | 0 | 6 | 28.27 | 673.83 | 702.11 |
| 2 | fresh | 12,355 | 49,407 | 1,663 | 1,730 | 16 | 77.20 | 390.30 | 467.50 |

Rows follow the measured order. Reused counts are served from the cache. Unused answers come from advance purchases never used by the decisions. They count toward both timing and cost. Other time includes decision logic, tokenization, scoring, cache operations and synchronization. Compare the paired difference in seconds. Positive means sharing saved time or questions.

| Draw | Questions saved vs fresh | Loading s saved | Other s saved | Total s saved | Relative saving |
|---:|---:|---:|---:|---:|---:|
| 0 | -55 | -29.25 | -0.83 | -30.09 | -8.84% |
| 1 | 380 | -19.66 | 12.12 | -7.54 | -1.85% |
| 2 | 2,819 | 9.61 | 89.13 | 98.75 | +21.12% |

The median paired reduction for shared vs fresh was **−1.85%** (1/3 faster). Relative to a full sweep, sharing saved **47.48%** (3/3 faster) and fresh orders saved **42.27%** (3/3 faster). On draw 1 sharing saved 380 questions. Loading four additional times cost an extra 19.66 seconds, overwhelming the 12.12 seconds saved outside loading. The measured net change was 7.54 seconds slower.

**Even the sign depends on the comparison.** The separate median durations are 370.40 seconds for sharing and 407.68 for fresh orders. Dividing these medians gives a 9.15% saving. Those medians came from different draws. In the predeclared comparison each fraction uses both orders on the *same* draw, then takes the median of the three fractions. That gives a 1.85% slowdown. Draw 2 alone saved 98.75 seconds, more than the losses on the other two combined. A user paying for the sum of these three runs and one asking about the middle paired change are asking different questions.

The independent replay checked 125,248 actual predictions, 500,819 answer choices and 106 loads against the census arrays and model digests. Peak live tensor allocation was 5.41 GiB. [Measured timings](../results/arc-chain/timings.csv) cover draws 0–2 only. The [32-draw workload replay](../results/arc-chain/work.csv) includes those three draws. In that replay sharing saved a median 14.18% of purchases and 14.16% of choices relative to fresh orders. It used fewer questions on 25 of 32 draws. No replayed verdict differed from census.

The largest reported lifetime peak working set was 3.65 GiB. A separate [monitoring thread](../results/arc-chain/host-memory.csv) in each process sampled Windows memory counters roughly every half second from setup through post-trial validation. It stopped before interpreter exit. The smallest observed available physical memory was 12.84 GiB. The smallest observed commit headroom reported to the calling process was 2.34 GiB. Other programs affect both readings and short dips can be missed.

### What if one model load is expensive?

This additional calculation uses the same 512-question window and all 32 recorded schedules. Charge one unit per submitted question and a hypothetical λ units per model load. No times are fitted. Fresh paid for 353,115 questions and shared for 311,424. Each incurred exactly 452 loads. The pooled difference therefore stays **41,691** at every common price. The relative saving shrinks as loads become more expensive.

The pairing tells a different story. On draw 1, subtracting the shared bill from the fresh bill gives **380 − 4λ**, a tie at 95. On draw 0 it gives **−55 − 6λ** and on draw 2 it gives **2,819 + 2λ**. As λ rises from 0 to 256 to 1,024, sharing wins on 25, 23 and 17 draws respectively. This arithmetic assumes constant unit costs across questions and model changes. It does not recover actual latency.

An earlier attempt ended after six timed runs and one aborted load. The [restart record](ARC-RESTART.md) explains the header reader change. All nine primary measurements come from one new rotation. The six earlier timings are excluded. A separate check reconstructs those earlier requests and compares the overlapping outputs. These are descriptive timings on one shared desktop. No timing or sensitivity claim carries over to other hardware, free-form generation or failing models.

## Task and scoring

Use [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) Challenge and Easy, 1,172 and 2,376 test questions. One census calls for 14,188 choice likelihoods. Prompt with the word Question, the question text and a new line ending in Answer and its colon. Each continuation starts with a space. Score the total answer log likelihood divided by the length of the **original choice text** in characters. Take the first maximum. Choices for one question form one batch, with no cross-question logit reuse. This is a local zero-shot workload using the [LM Evaluation Harness likelihood interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/model.py). An official leaderboard submission would require its exact task configuration and evaluation environment.

The [adapter](../src/harness.py) validates token boundaries and context lengths on every question, prevents duplicate requests in one reader and rejects nonfinite scores. At each step a separate teacher-forcing path gathers continuation token log probabilities on 12 evenly spaced questions. These checks run before a census. The harness then scores all 3,548 questions, including those 12. Each answer archive carries an ordered-suite fingerprint, predictions, labels, choice counts and the negative normalized top-two margin. The metadata links the archive to the learned-state and file digests. No question text, model weights or raw logits are shipped.

The primary net gate tolerates a three-point accuracy decline within each task. The separate retention gate tolerates losing 5% of previously correct answers in each task. For every eligible transition, repeat each method 32 times with seed 190003 + 101 × candidate step + repetition. Count requested questions and the actual choices attached to those questions. A case with no true regressions supplies no sensitivity evidence.

## Reproduction

For an independent offline check, run `python -S verify_arc.py --exact` from the repository root with Python 3.10 or later. This [standard-library verifier](../verify_arc.py) checks the eight primary censuses and the 143k repeat separately. It [reconstructs](../scripts/arc_replay.py) all **2,016 scored-reference trials** from seven updates, five net and four retention policies, and 32 draws per policy. It compares votes, stopping reasons, rounds, question and choice charges against [the ledger](../results/arc/trials.csv) and recomputes the overall and late summaries.

The same command reconstructs the twelve warm bills and all 32 cold rotations. It checks submitted IDs and predictions for the nine measured cold trials and six earlier transcripts. The warm logs contain aggregates only. File comparisons and clock checks cannot independently establish process isolation or authenticate elapsed time.

To reproduce the tables using the original NumPy implementation, use Python 3.12 and NumPy 2.2.6. Run both commands in Bash from this repository.

~~~bash
bash arc.sh
bash arc_chain.sh
~~~

For full inference use separate cache and output directories, a supported NVIDIA installation and a compatible Python 3.12 environment. The Linux dependency lock is [requirements-harness.txt](../requirements-harness.txt). For the measured native Windows software stack use the [PowerShell driver and guide](WINDOWS.md) with [requirements-harness-win.txt](../requirements-harness-win.txt). Install the CUDA wheel separately before resolving the rest. Keep the environment isolated.

~~~powershell
uv venv --python 3.12 .harness
$python = ".harness\Scripts\python.exe"
uv pip install --python $python --no-deps --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
uv pip install --python $python -r requirements-harness-win.txt
~~~

The full input audit downloads both publisher formats for eight revisions and materializes a third, checked copy of the learned tensors. Allow at least 140 GB for model data alone. A [small, optional identity check](IDENTITY.md) reads just 50 KiB of tensor payload. The two discarded runs are excluded. Specify a fresh output directory for timings. The [Bash driver](../arc.sh) can stage weights, score and time the comparison. The [second driver](../arc_chain.sh) checks all sampled outputs after stopping. They never install packages or publish results.

~~~bash
export SLICE_CACHE=/path/to/cache SLICE_OUT=/path/to/new-output
INFER=1 RETIME=1 bash arc.sh
INFER=1 bash arc_chain.sh
~~~

Set OFFLINE=1 to require local input files. The second driver always uses verified local weights. The first driver accepts STAGED=1 only when the verified files are present. Full regeneration checks the archived numerical arrays. Changing GPU, precision, software or batching can change floating-point results. If a check fails, investigate the exact rows and record a separate study. Do not silently accept a changed answer or replace measured timings with projections.

## Sources and rights

[EleutherAI Pythia](https://arxiv.org/abs/2304.01373) and its [model card](https://huggingface.co/EleutherAI/pythia-2.8b) describe the checkpoint family. Source locks preserve exact commits. The original model is available under Apache 2.0. [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) is credited to the Allen Institute for AI. ARC-derived labels, choice metadata and ordered score records in this study, including the diagnostic copies, are distributed with the local transformations under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This attribution describes the data and does not grant rights in third-party model files. No endorsement is implied.
