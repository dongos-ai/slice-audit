# Which appearances can change the expected bill?

This post-design diagnostic allows the [paired test](DIFFERENCE.md) to stop at different depths on every task. **On a path with census promotions, only a model’s third and later appearances can contribute expected savings from anchoring.** Individual draws can differ even on the first use.

Run `python -S scripts/anchor_uses.py results`. The [calculator](../scripts/anchor_uses.py) counts a candidate’s comparison as its first use. The initial incumbent also starts on use one. Each later comparison against that incumbent adds one use, even if every requested answer was cached. Count one score per model and question. Positive savings favor the anchor.

## Hold promotions fixed, let the tests stop

Use the private draws, immutable answers, new challenger identities and [feedback rules](ANCHOR-PROOF.md) of the two exchange policies. Start with empty caches. Assume completed scoring and the same controller using only past reports and decisions. Feed it the actual minimum-group reports and the verdicts a census would give. The sampled tests still determine requests. Their votes cannot change the next incumbent on this path. In the recorded panel the challenger sequence is fixed and ignores the reports.

Fix the controller’s independent inputs and the entire sequence of reported marks. This fixes the model identities and use numbers. The two policies have the same distribution of reports. In these particular constructions every mark after the first is drawn independently of the previous private state, so fixing future marks does not bias an earlier plan. This need not hold for arbitrary disclosure schemes.

1. At each comparison, the whole word on a task has the initial word law conditional on that task’s current mark. This follows from the [marked-word invariant](ANCHOR-PROOF.md#why-the-release-test-still-works). Private queues remain independent and uniform. Thus both policies give the same single-comparison distribution of orders, including all tasks jointly. The model answers and stopping rule are fixed. Consequently each use has the same distribution of requested depths, even though those depths depend on the observed answers.
2. A model’s second use immediately follows its first. A promoted challenger supplies the anchor’s new plan. For the original incumbent the first comparison already used its saved plan. In either case both methods exchange the next mark against that model’s first plan, using the same private queues. Hence the **joint law of the first two comparisons** is the same. The second use receives the same expected credit for already scored answers.

Write $Q$ for requested scores before cache credits, $H$ for cache hits and $P=Q-H$ for paid scores. Let $L$ denote successive exchange and $A$ the anchor. First uses have no hits. By linearity,

$$
\mathbb E[P_L-P_A]=\mathbb E[H_A^{(3+)}-H_L^{(3+)}].
$$

No sign is guaranteed. This identity concerns additive expectations under ideal draws. It need not hold on a finite list of seeds or for the study’s mean of ratios. The raw differences, including the first two rows, remain visible.

## Actual decisions can diverge

The script computes the census path from the archived answers and checks each recorded verdict path. If it differs, the script replays that entire policy and draw with census promotions. Rejoining the same incumbent later need not restore the same cache or plan. All draws stay in the comparison. Use `python -S verify_anchor.py results --exact` to verify the original sampled paths.

For $E$ offers with $N$ questions in total across tasks, couple one policy’s live and forced runs with identical private draws. They agree through the first wrong verdict. By the first-error argument, the probability of a previous error at offer $i$ is at most $(i-1)/(40E)$. The absolute difference in that offer’s charge is at most $2N$. Summing bounds the expected absolute difference in the two total bills by $N(E-1)/40$ for that policy. This comparison does not condition on observing a correct run.
