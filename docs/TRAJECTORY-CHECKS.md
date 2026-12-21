# How to check the checkpoint study

From the repository root, run this command with Python 3.10 or later. It uses the standard library, stays offline and writes no results.

```bash
python -B -S verify_trajectories.py
```

The default input is `results`. For a separate replay, supply the directory containing both `checkpoints/` and `trajectory/`. A mismatch exits with a nonzero status.

## Which files belong in each split?

The [design](CHECKPOINTS.md) reserves C4 for development. Both replay modes require all four mixture manifests and **24 NPZ files** in `checkpoints/`. Only the held-out mixtures contribute trial ledgers and estimates.

| Split | Mixtures | Runs | Checkpoints | Gzip trial ledgers in `trajectory/` |
|---|---|---:|---:|---:|
| Development | `c4` | 6 | 181 | 0 |
| Held out | `dclm-baseline`, `dolma1.7`, `fineweb-edu` | 18 | 543 | 18 |

Before yielding any held-out trajectory, the [verifier](../verify_trajectories.py) checks each manifest row, the model size and seed, all checkpoint steps, task names and sizes, the suite identifier and the Boolean answer encoding. It then checks a combined SHA-256 digest of the filenames, step lists and decompressed correctness bytes in the prescribed order. A single changed C4 answer fails this check even if the replacement is also Boolean. ZIP timestamps and compression settings do not affect the digest.

The [archive tests](../tests/test_trajectory_archive.py) exercise both input lists, missing and extra arrays, altered answers, a manifest crossing the split and unexpected development ledgers. Run them with the [ledger tests](../tests/test_verify_trajectories.py) from the repository root.

~~~sh
python -B -S -m unittest tests.test_trajectory_archive tests.test_verify_trajectories
~~~

## What the verifier rebuilds

1. **Census.** On the 18 held-out trajectories, intersect the reference and candidate bits to count new errors and recoveries. Recompute the net loss and retention decisions separately.
2. **Audit records.** Reconstruct the two checkpoint schedules and expected audit seeds. Stream every row of the 18 gzip ledgers. Check decision labels, blocking reasons, task indices, call and round bounds, the initial pilot charge and agreement where schedules overlap. For the fixed test, a bitset tracks feasible call totals at each look. A count-based block must identify a task that actually fails.
3. **Evidence tables.** Recompute the 32-draw sums, errors and higher 95th percentile for each policy and comparison. Rebuild the early and late halves, truth-conditional rates, worst cases, results by size and mixture, and results after dropping each mixture.
4. **Reference cost.** A cold chain with E comparisons pays for E full checkpoints plus the sampled final candidate. A warm chain subtracts one initial census. Completing the terminal candidate leaves zero savings. A block with only its initial checkpoint incurs no charge.
5. **Intervals.** Generate the same bootstrap index stream in scalar Python using one-word seed expansion, PCG64 and bounded integer draws. Resample whole trajectories 10,000 times with seed 615005. Compare the reconstructed intervals and each prespecified threshold to the summary.

The printed miss gives a run, reference and candidate steps, audit seed, and one failing task. Its net loss is the number of newly wrong answers minus the number fixed. Compare that integer with the allowed loss to see exactly why the full suite blocked the candidate. [Explore the comparisons](../trajectory.html) or inspect [the audit rule](PROFILE.md).

## Recreate the draws independently

~~~sh
python -S verify_trajectories.py --exact
~~~

This option takes considerably longer than the accounting check. It checks all 152,160 records from 951 comparisons, 32 draws and five methods. The two schedules share 114 comparisons with identical models and seeds. The checker regenerates each shared trial once and requires the second record to match. The 837 distinct comparisons still require over a billion shuffle steps.

- **Draws.** Expand each scalar seed with its task number, and the cell number where applicable. Mask and reject out-of-range 32-bit PCG64 draws at each step of a reverse Fisher–Yates permutation. The fixed method uses the task stream. Uniform and the initial routed sample use cell one. Paired and pooled use separate cell streams for reference hits and misses. Comparisons across policies share randomness. In particular, zero padding makes the task stream and cell zero's stream identical for these seeds. Different cell sizes still give different shuffle ranges.
- **Fixed looks.** The [independent tail check](../scripts/fixed_replay.py) counts subsets by descending from the largest feasible number of marked items. Test an excess of reference-relative errors for a block and an excess of correct answers for a pass. Charge every item already requested in the round, even if its first task blocks.
- **Other policies.** The [scheduler](../scripts/trajectory_replay.py) reads each paid pilot answer once, even when a routed pilot crosses both cells. A paired pilot can be shorter than 64 if a task has few reference hits. Only other tasks inform a given task's prior and the routed split. The [integer oracle](../scripts/profile_oracle.py) merges likelihood increments to locate the maximizing split under the relevant null. The replay divides out the same factorials from numerator and denominator to keep the arithmetic small.
- **Comparison.** Require the same bill, number of rounds, vote, reason and blocking task. The checker never calls the research library or imports NumPy. [Differential tests](../tests/test_trajectory_replay.py) compare both implementations on streams, constructed panels and an archive example.

### Why rounding matters

The stopping tests use integers. The historical scheduler used binary64 to select the next task and cell. The replay preserves the order of those operations. If the rounded priorities tie, the first eligible task or cell wins.

For a constructed 500-item task, suppose the reference got 193 correct and 307 wrong. After 64 draws in each cell, the candidate has lost 15 answers and recovered five. The exact focus score is $(193·15-307·5)/(68·16)=1.25$. Rounding the two projections separately gives `(193*15/68 - 307*5/68)/16`, one representable step below 1.25. With another task still active at a lower priority, this changes the next batch. The [test](../tests/test_trajectory_replay.py) checks the requested IDs in this constructed case. It makes no claim that the archived panel ever reached this state.

## Rebuild the ledgers

Use the [NumPy replay environment](VERIFICATION-V2.md#install-and-test) and a fresh `SLICE_OUT` outside `results`. Run `bash trajectories.sh` to copy the four stored input panels and regenerate the held-out trials, summaries and exhibit. Set `REDUCE=1` to reduce all four [publisher archives](artifacts.json) instead and compare the new arrays with the deposited ones. Set `OFFLINE=1` to require those sources in the cache. With either input path, `EXACT=1` adds the independent reconstruction of the draws after the NumPy replay.

For example, the following uses the packaged matrices and runs the independent checker on the new ledgers.

~~~sh
SLICE_OUT="$PWD/rerun/checkpoints-exact" EXACT=1 bash trajectories.sh
~~~

## Limits

The packed matrices omit original prompts, answer labels and logits. The post-study digest identifies the archived answers. It cannot authenticate their origin or establish when the design was chosen. Checking source alignment requires [reducing the original archives](VERIFICATION-V2.md#start-from-the-publisher-files).

The trial ledgers record outcomes, costs and stopping reasons. They omit the sequence of questions asked. The quick verifier checks necessary constraints and the reported arithmetic. The exact version computes which questions the prescribed procedures would have asked and reconciles the resulting decisions. No saved record proves that the original process followed the resulting order. The [study implementation](../scripts/checkpoints.py) is a separate reproduction route. The intervals describe this fixed panel and cannot establish risk on future releases.
