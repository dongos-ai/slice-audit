# A model compatibility audit with counted exceptions

## Question

Suppose an update gets 200 previously incorrect requests right and breaks 150 previously correct requests. Its net accuracy rises. A single group could still lose a substantial fraction of working behavior. Fix a labeled suite, reference classifier and candidate classifier. Restrict each locale g to the N_g requests the reference answered correctly. Define a failure when the update gets one of these requests wrong.

The candidate violates the chosen compatibility criterion if **any** group has at least B_g = floor(N_g / 20) + 1 failures. The rule is strictly greater than 5%. The benchmark is a finite set. Correctness bits are fixed for the proof, and order is the source of randomness. The criterion cannot decide whether 5% is an appropriate tolerance or whether the labels represent future traffic.

## Count before sampling

1. Rank rows in each group by ascending difference between the reference's two largest logits. Score the first 128. A count of B_g certifies a block even if every remaining request is correct.
2. Choose the group with largest observed failures divided by B_g. When the fraction is at least 0.30, evaluate up to four more blocks of 128 in that group, checking for a witness after each block. An adaptive or poorly ranked prefix can cost extra compute. **No rate from it is extrapolated.**
3. Freeze the prefix. If it contained f failures among c inspected rows, the remaining problem has population n = N_g − c and first bad count b = B_g − f. For example, if 75 of 81 required failures have been found, only six more are needed for a block. Draw a new random permutation of the uninspected requests, without replacement. No new targeted selections are allowed in this phase.
4. Evaluate the active locales at fixed cumulative counts 128, 256, 512, 896, 1,280, 1,792 or exhaustion. Retire a group when resolved. Stop the audit on a block, or clear the update only when **every** locale clears. Pay for every row in a submitted batch.

The [implementation](../src/gate.py) uses an `ask(indices)` callback. It receives only error bits for requested indices. Reference outputs and labels are shared inputs. Replays index a stored panel. [The systems test](../scripts/benchmark.py) actually tokenizes and runs the requested examples. It verifies each returned class against the panel only after timing.

## Exact tails

Condition on the entire targeted transcript. The fixed suffix contains F unknown failures. For m random draws, X has the hypergeometric law

    P_F(X = x) = C(m,x) C(n−m,F−x) / C(n,F).

This counts placements of marked positions. The [tail routine](../src/bounds.py) compares integer counts directly to a rational threshold. No floating cutoff is needed.

- Clear the locale if the observed count is so low that P_b(X ≤ x) ≤ 1/(40×6).
- Block if the count is so high that P_(b−1)(X ≥ x) ≤ 1/(40×8×6).
- Also resolve immediately if already at b or even all remaining failures could not reach b. These deterministic cases cannot err.

Adding a marked position can only increase the number seen at any fixed look. The largest false-clear probability for a bad population is at F=b. The largest false-alarm probability for a good population is at F=b−1. The tail inequalities are conservative for discrete distributions. The sum of the six allocated risks covers every possible statistical stopping look. No independence between looks is needed.

### Why one direction divides by eight

If a fixed candidate is bad, choose any one truly bad locale before sampling. Falsely releasing the candidate requires falsely clearing that specific locale, with probability at most 1/40. If a candidate is good, a false block can result from *any* of the eight locales, so allocate 1/(40×8) to each. Averaging the conditional guarantees over the screening transcript preserves them. Correlation between translations does not invalidate this finite-population argument.

This controls each direction at **2.5% per fixed candidate** over fresh randomized suffixes, conditional on a fixed prediction vector. It does not control a sequence of releases, adaptive reuse of disclosed random orders, stochastic labels, or future population risk. The recorded seeds are for replication. In an operational deployment freeze the model before choosing fresh random orders. A candidate deliberately tailored to a known ordering voids the argument. The statistical ceilings do not include bugs, changed tokenization or nondeterministic serving.

## Two independent checks of the reasoning

[Small-population tests](../tests/test_bounds.py) enumerate possible marked positions, then propagate exact rational probabilities through every early stopping path for all 930 combinations of failure count and blocking threshold in a population of size 30. [The full-size checker](../scripts/check_risk.py) instead counts binary strings. At a look, histories with the same hits share all future continuations. A stopped history with x hits after m draws represents C(n−m,F−x) possible suffixes. The stopped counts must sum to exactly C(n,F). [The saved table](../results/risk_checks.csv) covers the unscreened groups and distinct random-phase starting conditions in the archived first-repeat traces. These are locale-level conditional probabilities, not the empirical error frequencies across updates.

## Prior work

- [Positive-Congruent Training](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf) studies negative flips. This project audits a fixed update and uses the reference-correct population as denominator.
- [Waudby-Smith and Ramdas](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html) study time-uniform uncertainty for sampling without replacement. The simpler finite-look spending scheme here is sufficient for this fixed decision.
- [UK AISI's optstop](https://github.com/UKGovernmentBEIS/optstop) uses Bayesian stopping to limit repeated evaluation. See the [paper](https://arxiv.org/abs/2608.14425). Our target is a binary compatibility decision over fixed items. [Apple's sampleplan](https://github.com/apple-aiml-research/ml-sampleplan) implements statistical sampling tools. [Zhang, Dorner and Hardt](https://arxiv.org/abs/2506.07673) motivate comparing subset methods against strong simple alternatives.

The contribution is a reproducible compatibility gate that looks for a concrete failure witness in one likely locale, deducts all targeted hits before statistical inference, and exposes every decision for replay on a real update panel. The component techniques are established. No claim of first publication or superiority on unrelated tasks.
