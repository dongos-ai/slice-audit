# Can one of five smaller models replace the reference?

[Explore each comparison](../scale.html) · [Local protocol](SCALE.md) · [Run ledger](../results/scale/screens.csv) · [Earlier measurements](ARC.md)

The census kept **2.8B**. Every smaller candidate fell below the allowed floor on at least one task. The median paired change was **13.92% less time** with routing than uniform sampling. Routing took less total time in all three draws. Of 15 timed pairs, 12 needed exactly the same ordered batches. Across all pairs, routing avoided 923 questions and added 131.

## Distance to the cutoff

The Pythia 2.8B reference got 387 of 1,172 Challenge and 1,397 of 2,376 Easy questions right. The smaller model may lose at most 35 and 71 correct answers respectively. Change is the candidate count minus the reference count. Slack adds the permitted loss. Zero slack passes. The size order is fixed in advance. Even after a pass the study pays to examine all five candidates.

| Size | Challenge | Change | Slack | Easy | Change | Slack | Vote |
|---|---:|---:|---:|---:|---:|---:|---:|
| 70M | 258 | -129 | -94 | 829 | -568 | -497 | Block |
| 160M | 281 | -106 | -71 | 939 | -458 | -387 | Block |
| 410M | 289 | -98 | -63 | 1086 | -311 | -240 | Block |
| 1B | 316 | -71 | -36 | 1166 | -231 | -160 | Block |
| 1.4B | 335 | -52 | -17 | 1282 | -115 | -44 | Block |

There is only one verdict class here. Its rows below duplicate the overall comparison. The missing class has no measurements. Size labels identify these downloaded files. No inference about training history, general capability or the cost of serving each model follows.

## Three real cycles per model

Each measurement starts with a resident model and empty [answer and statistical caches](SCALE-CACHE.md). The three methods rotate through each possible position. Each cell reports synchronized seconds, then questions / answer choices. The census itself runs anew for timing. All 45 verdicts matched the complete screen.

| Size | Draw | Census | Uniform | Routed |
|---|---:|---:|---:|---:|
| 70M | 0 | 35.12 s · 3,548 / 14,188 | 3.02 s · 256 / 1,024 | 2.53 s · 256 / 1,024 |
| 70M | 1 | 34.43 s · 3,548 / 14,188 | 2.10 s · 192 / 769 | 1.75 s · 192 / 769 |
| 70M | 2 | 34.57 s · 3,548 / 14,188 | 1.15 s · 128 / 512 | 1.11 s · 128 / 512 |
| 160M | 0 | 47.84 s · 3,548 / 14,188 | 2.43 s · 192 / 769 | 2.59 s · 192 / 769 |
| 160M | 1 | 48.52 s · 3,548 / 14,188 | 4.97 s · 384 / 1,534 | 5.57 s · 384 / 1,534 |
| 160M | 2 | 49.23 s · 3,548 / 14,188 | 5.10 s · 384 / 1,534 | 5.17 s · 384 / 1,534 |
| 410M | 0 | 75.34 s · 3,548 / 14,188 | 5.05 s · 256 / 1,024 | 4.97 s · 256 / 1,024 |
| 410M | 1 | 71.75 s · 3,548 / 14,188 | 5.66 s · 256 / 1,023 | 5.17 s · 256 / 1,023 |
| 410M | 2 | 71.55 s · 3,548 / 14,188 | 18.50 s · 896 / 3,583 | 18.15 s · 896 / 3,583 |
| 1B | 0 | 61.79 s · 3,548 / 14,188 | 3.11 s · 192 / 767 | 3.42 s · 192 / 767 |
| 1B | 1 | 62.37 s · 3,548 / 14,188 | 15.41 s · 896 / 3,585 | 15.42 s · 896 / 3,585 |
| 1B | 2 | 60.72 s · 3,548 / 14,188 | 8.22 s · 512 / 2,048 | 8.75 s · 512 / 2,048 |
| 1.4B | 0 | 78.00 s · 3,548 / 14,188 | 39.17 s · 1,792 / 7,165 | 31.47 s · 1,428 / 5,710 |
| 1.4B | 1 | 82.45 s · 3,548 / 14,188 | 44.32 s · 1,984 / 7,935 | 34.46 s · 1,556 / 6,223 |
| 1.4B | 2 | 78.25 s · 3,548 / 14,188 | 52.66 s · 2,368 / 9,466 | 52.12 s · 2,368 / 9,466 |

For each draw, sum times over the same models before dividing. The primary comparison is the median of the three values of 1 − routed time / uniform time. A negative value means more time. Candidate runs were timed separately. These sums exclude weight loading, validation and interruptions between runs. They are not continuous measurements of a production job.

| Census verdict | Paired reduction | Draw 0 | Draw 1 | Draw 2 | Median | Faster |
|---|---:|---:|---:|---:|---:|---:|
| All | routed vs uniform | 14.77% | 13.92% | 0.37% | 13.92% | 3/3 |
| All | uniform vs census | 82.29% | 75.81% | 70.91% | 75.81% | 3/3 |
| All | routed vs census | 84.91% | 79.18% | 71.02% | 79.18% | 3/3 |
| Block | routed vs uniform | 14.77% | 13.92% | 0.37% | 13.92% | 3/3 |
| Block | uniform vs census | 82.29% | 75.81% | 70.91% | 75.81% | 3/3 |
| Block | routed vs census | 84.91% | 79.18% | 71.02% | 79.18% | 3/3 |

| Census verdict | Method | Draw 0, s | Draw 1, s | Draw 2, s | Questions | Choices |
|---|---:|---:|---:|---:|---:|---:|
| All | census | 298.10 | 299.52 | 294.32 | 53,220 | 212,820 |
| All | uniform | 52.78 | 72.46 | 85.62 | 10,688 | 42,738 |
| All | routed | 44.98 | 62.37 | 85.30 | 9,896 | 39,571 |
| Block | census | 298.10 | 299.52 | 294.32 | 53,220 | 212,820 |
| Block | uniform | 52.78 | 72.46 | 85.62 | 10,688 | 42,738 |
| Block | routed | 44.98 | 62.37 | 85.30 | 9,896 | 39,571 |

Question and choice totals in this last table span all three timed draws. A method counts as consistently faster under the local rule only if it wins all three pairs with every recorded prediction correct relative to the independent output. Against census, uniform won 3/3 and routed 3/3.

### Did the work change?

4 of 15 timed pairs met the pilot condition for a split. The pilot counts correctness flips against the scored reference. A task can split when the other has at most seven flips among its first 64 questions. Compare actual batches even when a split is available. Summing the two audit methods separately gives 10,688 uniform and 9,896 routed questions. When requests match exactly, the timer still includes policy logic and ordinary run-to-run variation. The [pair report](../scripts/scale_pairing.py) prints ID overlap, divergences and times per draw.

Only two timed pairs reduced question count, both at 1.4B. Draw 0 saved 364 questions at that size and draw 1 saved 428. On draw 2 at 1B, routing changed 27 questions for 27 others. On draw 2 overall the two methods scored exactly the same number of questions and choices. They differed by just 0.37% in time. That small difference determines the third win in the protocol.

## The full 32-draw replay

Draws 0–2 are also the three recorded GPU cycles. The rest replay the same finite answers without running the model again. The totals below include every draw exactly once. All 32 complete screens would require 567,680 candidate questions. A wrong vote need not change the smallest selected candidate.

| Method | Questions | Choices | False pass | False block | Any vote wrong | Selection wrong |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 117,888 | 471,429 | 0 | 0 | 0 / 32 | 0 / 32 |
| Routed | 112,110 | 448,330 | 0 | 0 | 0 / 32 | 0 / 32 |

Error columns below identify the zero-based draw of each decision mistake.

| Size | Uniform questions | Uniform choices | Routed questions | Routed choices | Uniform errors | Routed errors |
|---|---:|---:|---:|---:|---:|---:|
| 70M | 5,632 | 22,520 | 5,632 | 22,520 | None | None |
| 160M | 8,192 | 32,762 | 8,192 | 32,762 | None | None |
| 410M | 13,696 | 54,762 | 14,508 | 58,010 | None | None |
| 1B | 21,696 | 86,769 | 24,062 | 96,233 | None | None |
| 1.4B | 68,672 | 274,616 | 59,716 | 238,805 | None | None |

<details>
<summary>All 32 selected models in order</summary>

| Draw | Uniform selection | Routed selection |
|---|---:|---:|
| 0 | 2.8B | 2.8B |
| 1 | 2.8B | 2.8B |
| 2 | 2.8B | 2.8B |
| 3 | 2.8B | 2.8B |
| 4 | 2.8B | 2.8B |
| 5 | 2.8B | 2.8B |
| 6 | 2.8B | 2.8B |
| 7 | 2.8B | 2.8B |
| 8 | 2.8B | 2.8B |
| 9 | 2.8B | 2.8B |
| 10 | 2.8B | 2.8B |
| 11 | 2.8B | 2.8B |
| 12 | 2.8B | 2.8B |
| 13 | 2.8B | 2.8B |
| 14 | 2.8B | 2.8B |
| 15 | 2.8B | 2.8B |
| 16 | 2.8B | 2.8B |
| 17 | 2.8B | 2.8B |
| 18 | 2.8B | 2.8B |
| 19 | 2.8B | 2.8B |
| 20 | 2.8B | 2.8B |
| 21 | 2.8B | 2.8B |
| 22 | 2.8B | 2.8B |
| 23 | 2.8B | 2.8B |
| 24 | 2.8B | 2.8B |
| 25 | 2.8B | 2.8B |
| 26 | 2.8B | 2.8B |
| 27 | 2.8B | 2.8B |
| 28 | 2.8B | 2.8B |
| 29 | 2.8B | 2.8B |
| 30 | 2.8B | 2.8B |
| 31 | 2.8B | 2.8B |

</details>

The [risk calculation](SCALE.md) applies to one screen of five fixed candidates with fresh private sampling. Its 2.5% bound covers any vote error within a method on that screen. Neither a pooled bound across repetitions nor a conditional guarantee about the chosen model follows. These 32 draws reuse five files and the same two public test sets.

## What drives the saving?

On the 32 paired replays the total charge fell by 4.90%. **Removing just the 1.4B bill reverses the result.** That candidate saved 8,956 questions, while 410M and 1B together cost 3,178 more. The table is a post hoc sensitivity. It removes one model's recorded work at a time and preserves the original risk budget, stops, file order and seeds. It neither reruns the controller on a shorter list nor estimates new timings.

| Removed | Uniform | Routed | Reduction | Fewer / tied / more questions | Time reduction on timed draws 0, 1 and 2 |
|---|---:|---:|---:|---:|---:|
| None | 117,888 | 112,110 | 4.90% | 16 / 8 / 8 | 14.77%, 13.92%, 0.37% |
| 70M | 112,256 | 106,478 | 5.15% | 16 / 8 / 8 | 14.70%, 13.83%, 0.33% |
| 160M | 109,696 | 103,918 | 5.27% | 16 / 8 / 8 | 15.79%, 15.83%, 0.48% |
| 410M | 104,192 | 97,602 | 6.32% | 15 / 11 / 6 | 16.17%, 14.38%, −0.04% |
| 1B | 96,192 | 88,048 | 8.47% | 17 / 10 / 5 | 16.32%, 17.70%, 1.10% |
| 1.4B | 49,216 | 52,394 | −6.46% | 2 / 19 / 11 | 0.72%, 0.82%, −0.65% |

The 1.4B artifact also came closest to the two pass thresholds. This experiment has one such candidate. It cannot identify distance to the boundary as the cause of the saving. The [checker](../verify_scale.py) prints all rows with `--draws`.

## Audit the measurements

The [verifier](../verify_scale.py) reconstructs the reference, checks normalized scores and choice order, validates timed IDs and checks each prediction against the separately collected census. Across the 45 timed trials it checks 73,804 question predictions and 295,129 choices. An independent teacher-forced check of twelve questions per candidate gave a largest absolute likelihood difference of 0.0000038147. The largest recorded per-trial CUDA allocation peak was 2.86 GiB. The [host log](../results/scale/host-memory.csv) records a separate 0.5-second sample of available physical memory and available process commit during each job. The lowest observed values were 14.52 GiB physical and 6.31 GiB commit. The start threshold for available commit was 12.5 GiB for 70M and 12 GiB for the remaining four. These sampled minima can miss short spikes. Process peak working set covers the process lifetime.

Use the standard library from the project root.

~~~sh
python -S verify_scale.py --exact --draws
python -S scripts/scale_pairing.py
~~~

With the [replay dependencies](VERIFICATION-V2.md), run `bash scale.sh` to reconstruct the decisions and page. For new GPU measurements use the [Windows commands](WINDOWS.md) or the separate live mode. See the [model pins](../scripts/scale_weights.py). This project stores records of predictions and timing. It does not redistribute the weights.
