# What is distinctive about this comparison?

A single question links the [cache experiment](CHAIN-RESULTS.md), the [five-bit counterexample](STRATA.md) and the [coupling proofs](ANCHOR-PROOF.md). **Which information can influence the next model while allowing the evaluator to buy fewer answers?** The ingredients have a considerable history. This note identifies the relevant distinctions. There is no priority claim.

## Reuse is a sample coordination problem

Survey statisticians already coordinate samples to reduce repeated contact costs. One approach is to assign permanent random numbers to units. See the [Statistics Canada discussion of positive coordination](https://www150.statcan.gc.ca/n1/pub/12-001-x/2018002/article/54953/01-eng.htm). Schiopu-Kratina et al. explicitly study [maximal overlap after survey frame updates](https://doi.org/10.1016/j.jspi.2014.02.002), including how to preserve first-order inclusion probabilities.

Here the frame stays fixed. The difficulty is that the next model can depend on something learned about the previous sample. Preserving each item's marginal inclusion probability is insufficient for the sequential test. The **whole order** must have the right conditional law given the permitted reports, on a path of correct decisions. This is why a shared order works for verdicts, a fresh plan of labels works for scheduled coverage, and a two-label exchange works for a single reported minimum. The [fixed-depth price](LEAST-PROOF.md) minimizes additional paid items for that last message. The [multi-offer result](ANCHOR-MENU.md) shows how the cost changes when the minimum itself can change.

## Stopping and selecting models

- Waudby-Smith and Ramdas give [time-uniform inference for finite populations](https://arxiv.org/abs/2006.04347). Spertus, Sridhar and Stark develop [sequential stratified tests](https://arxiv.org/abs/2409.06680). The [paired test](DIFFERENCE.md) here uses bounded signed errors, sampling without replacement and a census fallback. The run must identify a violation on any task or clear all tasks.
- Arviv et al. consider [adaptive test sizes for model evaluation](https://arxiv.org/abs/2607.08522). Gu et al. study [anytime ranking with pairwise preferences](https://proceedings.mlr.press/v306/gu26l.html). Kuang and Xia's [PACE](https://arxiv.org/abs/2611.37108) can query selected models to qualify a target or identify a top set. Our benchmark is a specific release decision against an incumbent that can change after each offer. We charge both models for each new answer and track which model survives a mistaken verdict.
- [tinyBenchmarks](https://arxiv.org/abs/2402.14992) estimates performance on a larger benchmark from a curated subset. The stopping rules here can spend the full budget on one borderline task. A permanently reduced item set would change the scope of the guarantee.

The percentages reported by these studies answer different questions. Our empirical baselines keep the same labels, decisions and costs within each experiment. They do not establish a faster ranking or estimation algorithm than those methods.

## Why a binary answer matters

Nakkiran and Błasiok's [Generic Holdout](https://arxiv.org/abs/1809.05596) illustrates the value of restricting feedback in adaptive data analysis. Here the target is the result on **this finite benchmark**. The hypothetical controller supplied correct census answers follows a single path before any error, once the controller's own randomness is fixed. A report about a sampled subset adds branches even on this perfect path. The [counterexample](STRATA.md) uses that extra choice, and the [repair](LEAST-PROOF.md) preserves the sampling law conditional on prior messages. None of this prevents tuning a model to a public benchmark or establishes generalization to future traffic.

## How much evidence forces the answer?

The [high-water mark comparison](PEAKS.md) has a different target from the statistical audit. Given a known task hurdle, a promotion test is a threshold function of Boolean answers. Gkenosis et al. discuss threshold tests in [stochastic evaluation of symmetric Boolean functions](https://arxiv.org/abs/2111.08793), with known probabilities and costs. Cicalese et al. study [competitive evaluation](https://arxiv.org/abs/1006.4136). These are useful precedents for distinguishing the price of finding an answer from the price of certifying one. Stopping after enough successes or failures is an elementary threshold argument.

Here a sequence of approvals sets the thresholds, sometimes from different models on different tasks. An answer purchased now can rule out many later releases. The [offline certificate](PEAK-PROOF.md) accounts for that shared work by jointly choosing witnesses for the rejections. The [one-visit result](RECORD-PROOF.md) changes the information constraint. It charges fixed prefixes of whole batches, requires the first blocking task and allows the scorer to lose access to earlier models. It measures exactly how much a verifier must learn about each promoted model before it leaves. The minimum does not extend to policies that can reorder items, return to old weights or hide the identity of the blocking task.

## Whose models are these?

The archived comparisons reuse Allen Institute for AI's [DataDecide](https://arxiv.org/abs/2504.11393) item responses. The inference studies load EleutherAI's [Pythia](https://arxiv.org/abs/2304.01373) checkpoints. The work here includes replay, cost accounting, [checkpoint identity checks](IDENTITY.md) and [local ARC inference](ARC.md). A checkpoint in the archive is a trained model observed at a particular step. Counting steps as independent training runs would overstate the evidence.
