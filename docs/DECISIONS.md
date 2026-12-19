# When the previous candidate was rejected, which model is next?

A local follow-up to the [fixed-chain experiment](CHAINS.md), recorded after studying its result. File names, sizes and digests for the three additional mixtures have been inspected. No item scores from those files have been acquired for this project yet. This document has no external timestamp.

## The release workload

Maintain an incumbent and a list of challengers ordered by training step. Start with the first nonzero checkpoint and an empty answer cache. Compare the next challenger to the incumbent. Replace the incumbent on a ship decision. Otherwise retain it, including its partial answer cache. Continue through every challenger even after a wrong decision. Discard the losing model’s cache. Charge each new model answer once, including every submitted item on the final round. The retained model is available for the next comparison with every answer accumulated so far. No speculative reads or other access to the score matrix. One item is one score. This is a simulation of a decision process on archived correctness, with no release action.

Use all nonzero 750M and 1B model steps and seeds with at least two snapshots from **dclm-baseline-top-10p**, **dolma1.7-no-reddit** and **falcon-with-cc** at the [pinned DataDecide revision](decisions.json). Require the same eight tasks, ordered suite, per-character choices and labels as in the earlier study. Exclude no eligible transition. Report missing archive steps. Mixtures, tasks, seeds and source corpora can overlap prior work.

## What a release decision reveals

Require deterministic item scores and a controller whose sole observation of the audit while choosing the next comparison is the previous binary decision. More generally it may condition on all prior decisions. Item IDs, timings, cost, evidence, failing task, stopping depth, cache contents and permutations must all be hidden from that choice. Only the auditor scores questions. Public replay seeds are for reproduction on an immutable, offline model archive.

Use the [paired net-loss test](DIFFERENCE.md) with the same 3-point tolerance, 64-item rounds, exact stakes and block-first tie rule. Let E be the planned number of offers. Compare these policies.

1. **Fresh** draws a new order for each task at each offer. Keep every cache hit. Use risk denominator 40E.
2. **Shared** draws a single order for each task. Keep every cache hit. Use risk denominator 40E. This is the primary method.
3. **Limited disclosure** measures the cost of guarding against one additional 11-bit message after the first comparison. Use the shared order and 40E for the first offer, then 2048 × 40E for all later offers. The controller in this cost diagnostic still follows the same binary acceptance rule. It does not actually read the extra message.
4. **Census** scores every checkpoint once. It follows a deterministic reference path and defines the correct decision for each of its comparisons.

The question is whether the identical-order method still saves scores when the reference may persist across many failed offers. One confound is the reference path itself. If a wrong decision changes future comparisons, the workload changes. In addition to the live controller, repeat the first two methods under a reference forced to follow census decisions and charge the two algorithms independently. The oracle intervention is a diagnostic. Its full decisions are never supplied to a live policy. Compare both actual and oracle-path costs. For every policy, evaluate each actual local decision against a full comparison with the same incumbent, the probability of one or more errors, the chance of ending on the wrong model and the number of offers made to a non-oracle incumbent.

## Error and cost criteria

Until the first wrong decision the controller follows one deterministic path, namely the full-evaluation path. Apply the union bound on that path to get probability at most 1/40 for **any** error. With the additional message, include the at most 2,048 possible oracle continuations in the bound. These are claims about random orders for fixed tasks and deterministic answer functions. A separate 2,048-item construction based on a long unqueried cyclic interval tests the importance of that qualification.

Use 32 repetitions, with the existing [seed function](../src/chain.py) called on the name `release/` followed by the file stem. Use the zero-based repetition and zero-based attempt index for fresh orders. Omit the attempt for both shared policies. Use identical seeds in corresponding forced paths. All runs start with empty caches.

Average the fractional saving in mean paid scores relative to fresh with equal weight for each training run. Use 10,000 whole-run bootstrap draws (NumPy default generator, seed 904103, unstratified, linear 2.5% and 97.5% quantiles). Report each size and mixture, each policy’s pooled paid scores, error counts and the longest streak of census rejections. Call the primary advantage material only if the live lower endpoint exceeds 5%, every mixture has positive mean savings, the forced-path lower endpoint also exceeds 5%, the live primary beats the census, and the observed share of any-error paths for each live policy is below 2.5%. Report failure even if it reverses the earlier conclusion. These are descriptive checks on this panel. No inference about actual release frequency or speed on a GPU.
