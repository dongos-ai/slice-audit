# How much does it cost to prevent a slow decline?

Recorded locally on December 20, 2026. The [incumbent panel](DECISION-RESULTS.md#what-if-the-benchmark-itself-moves) and the 44 cumulative drops in it are known. We have inspected filenames, archive sizes and digests for the three [additional mixtures](peaks.json). No answers from them have been obtained for this project yet. This is a local design record with no external timestamp.

## A different release rule

Start with the first nonzero checkpoint accepted. Visit each subsequent checkpoint in order, including those after a rejection. Require its correct count on **every** task to be at most `floor(3N/100)` below that task's best count among **all earlier accepted** models. Peaks on different tasks can come from different checkpoints. Rejected models never set a high. Report the number of approvals and rejections. Additionally run the original local rule from scratch and tabulate both directions of disagreement. Comparing with an earlier peak after keeping the old path would answer another question.

Require identical verdicts to a complete census under every completion of the unobserved correctness bits. Each model has fixed answers for the duration of the run and a distinct identity. No assumption of independent items, random order, hidden transcripts or partial information about earlier offers. Old logs can be disclosed before selecting a new model. The comparison concerns a single common challenger sequence. A controller that chooses different challengers under two methods can create different bills. The target covers only these tasks and fixed correctness bits. It says nothing about performance on new questions.

## Compare four implementations

Each starts from an empty cache. Charge one for every model and item scored, including the initial model. Visit tasks in increasing order of size with ties by original task position, and items in archived order. Read consecutive batches of up to 64 answers within a task, paying for the whole batch. A task's lower and upper counts are the number of observed hits and the task size minus observed errors.

1. **Complete** scores the entire sequence.
2. **Eager** scores the initial model. It scores each task to completion unless the candidate’s upper count is already too low for the known peak. Then reject immediately and skip later tasks.
3. **Commit** also stops reading a task once the candidate’s lower count suffices. Only after passing all tasks does it buy all outstanding answers for the promoted model to establish the exact peaks. It scores the initial model in full. This is the primary baseline.
4. **Lazy** need not finish a promoted model. Initially nothing is known. On a task let [L,U] be the interval bounded by the largest lower and upper counts among accepted models. Pass the task if the candidate’s lower count suffices against U. Block the offer if even its upper count fails against L. Otherwise read more of the candidate only when its lower count is insufficient against L **and** its upper count suffices against U. In the remaining cases read another batch from the incomplete accepted model with greatest upper count, ties by earliest appearance. Retain all purchased answers.

Test whether Lazy always buys a subset of the answers purchased by Commit, and Commit a subset of Eager, through every completed offer on the same trajectory. Prove or refute this for arbitrary answers and verify every archived prefix independently. Count early decisions, changed approvals, full and partial score totals. Timing and the cost of switching models are outside this comparison. Report model switches separately. A smaller bill alone need not improve latency.

Also seek the fewest individual bits that can **certify the complete verdict sequence** after seeing all answers. Allow non-prefix queries and partial final batches in this offline calculation. The selected bits must compel every verdict against all changes in all other bits. The identities of the witnesses cannot themselves encode scores. This is a lower bound on exact work, not a live algorithm that knows which answers are correct. Supply actual witnesses and matching lower bounds or report open gaps. The optimization algorithm may be refined on the fixed inputs.

## Evaluation

Use the original eight tasks, choice rule, alignment checks and nonzero 750M and 1B runs of the [incumbent panel](DECISIONS.md) for development. Use the same reduction separately on **DCLM baseline 25% with Dolma 1.7 75%**, **Dolma 1.7 without math or code**, and **Falcon with CC top 20%** at the same pinned DataDecide revision. Keep every eligible run with at least two steps, all available nonzero checkpoints and any irregular steps. Report coverage problems and missing steps. Do not substitute mixtures, change the primary order or select thresholds on the additional panel. These runs share evaluation items, infrastructure and potentially pretraining sources with the earlier studies.

On the **additional panel**, the primary quantity is one minus Lazy's total purchases divided by Commit's over a training run, averaged equally across runs. Give the pooled counts, all per-run results and a descriptive percentile interval from 10,000 paired resamples of entire training runs with replacement (Python random.Random, seed 812903). Call the improvement material on this panel only with exact decisions, no run worse, at least 2% mean savings and a strictly positive lower 2.5th percentile. Retain negative or negligible results. Never pool the development panel with this test.

As sensitivities, reverse task order at the original batch size and change the batch size to one at the original order. Compare the initial policy choices with Complete and the offline certificate and report reference revisits. No accuracy estimate or speed claim. Preserve technical failures, repair execution errors and rerun unchanged comparisons.
