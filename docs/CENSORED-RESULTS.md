# Can a release team learn from checks it stopped early?

**Yes. The training log alone guarantees that a different fixed order saves at least 418,021 answers.** The original large-first order cost 10,360,080. We found an order costing at most 9,942,059 on every way to fill in the missing answers. After opening the full archive its actual bill was 9,888,562. Requiring the same first failure on every possible completion still saved 116,462 answers.

[Reprice an order](../ordering.html#logs) · [Proof and small example](CENSORED-PROOF.md) · [Design](CENSORED.md) · [Python API](../src/censored_order.py) · [Check all 40,320 orders](../verify_censored.py)

## The missing data are selected by the rule

If BoolQ fails, a large-first review never finds out how the same candidate would do on ARC Easy. Charging zero to that skipped check makes it look attractive to run first. In these logs the shortcut reversed the order entirely. It predicted 9,596,422 answers, **below the original bill**. The actual cost was 12,647,433, **2,287,353 above** the original. This shortcut did save work starting from the small-first logs.

[Record](RECORD-PROOF.md) protects the highest approved score on each task, allowing a decline of three percentage points. It stops at the first failure. Every history starts from one approved checkpoint. A rejection leaves the thresholds unchanged. A promotion must finish the work needed to establish all future thresholds. Every order charges exactly the same amount on promotions. Each stored observation includes a charge, a vector of prefix lengths, the first failure if any, and the thresholds after this step.

The [full-data study](ORDERING-RESULTS.md) used all correctness bits to fit an order. Here two separate logging simulations each hide all unpurchased bits. The minimax and preservation fits read **only their own training logs**, in separate processes from scoring. They see no counterfactual question outcomes, failure rates from another logger or transfer data. The same historical panels had already been studied. This is a retrospective check of identification and cost.

## What is guaranteed?

For each skipped task with positive threshold, make it pass on its last item. That one completion gives the highest possible bill for **every fixed order at once**. Even a clairvoyant choice of the best fixed order after seeing the missing answers cannot reduce the worst case. A different construction can attain the minimum for a chosen order. The computed intervals describe uncertainty from missing answers. There are no sampling assumptions or confidence levels.

Minimax minimizes this worst bill. Preserve minimizes it subject to keeping the same first reported failure on every completion. The original logger is feasible in both cases. Free pass optimizes an imputed bill with all skipped tasks assumed free. The two full-data controls reuse the original training results. Every order agrees with the census on pass versus block for these fixed model sequences.

## Training on 35 runs

There were 998 offers, 401 rejections and 597 promotions. Changes are actual / maximum possible changes of the first reported failure against the original log. Saved answers and run wins, ties and losses are measured against that same logger on the real archive. All counts include initialization.

| Source log | Candidate | Minimum | Actual | Maximum | Changes | Saved | W/T/L |
|---|---|---:|---:|---:|---:|---:|---:|
| Large first | Original | 10,360,080 | 10,360,080 | 10,360,080 | 0 / 0 | 0 | 0/35/0 |
| Large first | Minimax | 9,841,866 | 9,888,562 | 9,942,059 | 15 / 24 | 471,518 | 18/17/0 |
| Large first | Preserve | 10,243,618 | 10,243,618 | 10,243,618 | 0 / 0 | 116,462 | 18/17/0 |
| Large first | Free pass | 8,727,397 | 12,647,433 | 13,111,296 | 29 / 391 | -2,287,353 | 9/0/26 |
| Large first | Full-data optimum | 9,841,866 | 9,882,405 | 9,960,289 | 15 / 24 | 477,675 | 18/17/0 |
| Large first | Full-data ratio | 9,841,866 | 9,888,562 | 9,942,059 | 15 / 24 | 471,518 | 18/17/0 |
| Small first | Original | 12,647,433 | 12,647,433 | 12,647,433 | 0 / 0 | 0 | 0/35/0 |
| Small first | Minimax | 9,569,379 | 9,884,645 | 9,921,658 | 15 / 97 | 2,762,788 | 33/0/2 |
| Small first | Preserve | 11,534,575 | 11,534,575 | 11,534,575 | 0 / 0 | 1,112,858 | 34/1/0 |
| Small first | Free pass | 9,569,379 | 10,365,456 | 10,590,454 | 29 / 97 | 2,281,977 | 26/0/9 |
| Small first | Full-data optimum | 9,569,379 | 9,882,405 | 9,921,866 | 15 / 97 | 2,765,028 | 32/0/3 |
| Small first | Full-data ratio | 9,569,379 | 9,888,562 | 9,937,491 | 15 / 97 | 2,758,871 | 32/0/3 |

Only **five** of 40,320 orders preserve all large-first explanations for every completion. Twelve do so for small first. One minimax optimum exists for large first and two for small first. Lexicographic order breaks ties using [task indices](FITTED-ORDER.md).

| Logging order | Minimax | Preserve | Free pass |
|---|---|---|---|
| Large first | `2 3 4 1 7 6 0 5` | `2 1 6 7 3 0 4 5` | `4 0 3 7 5 6 1 2` |
| Small first | `2 3 4 7 0 1 5 6` | `4 0 3 7 1 2 5 6` | `2 1 5 6 7 3 0 4` |

## Applying those choices on 18 other runs

The costs below use the same frozen choices on 524 later offers. We also simulated the corresponding logger on those runs to bound what could be established **after** observing incomplete logs there. That information never feeds back into the choices. Preservation on one history alone gives no guarantee on a new one.

| Source log | Candidate | Minimum | Actual | Maximum | Changes | Saved | W/T/L |
|---|---|---:|---:|---:|---:|---:|---:|
| Large first | Original | 5,631,183 | 5,631,183 | 5,631,183 | 0 / 0 | 0 | 0/18/0 |
| Large first | Minimax | 5,534,300 | 5,574,545 | 5,575,399 | 0 / 8 | 56,638 | 9/9/0 |
| Large first | Preserve | 5,608,015 | 5,608,015 | 5,608,015 | 0 / 0 | 23,168 | 9/9/0 |
| Large first | Free pass | 5,072,894 | 7,000,222 | 7,160,486 | 5 / 168 | -1,369,039 | 2/0/16 |
| Large first | Full-data optimum | 5,534,300 | 5,557,329 | 5,558,183 | 0 / 8 | 73,854 | 9/9/0 |
| Large first | Full-data ratio | 5,534,300 | 5,574,545 | 5,575,399 | 0 / 8 | 56,638 | 9/9/0 |
| Small first | Original | 7,000,222 | 7,000,222 | 7,000,222 | 0 / 0 | 0 | 0/18/0 |
| Small first | Minimax | 5,486,610 | 5,552,657 | 5,564,644 | 5 / 18 | 1,447,565 | 17/0/1 |
| Small first | Preserve | 6,441,840 | 6,441,840 | 6,441,840 | 0 / 0 | 558,382 | 17/1/0 |
| Small first | Free pass | 5,486,610 | 5,631,183 | 5,684,259 | 5 / 18 | 1,369,039 | 16/0/2 |
| Small first | Full-data optimum | 5,486,610 | 5,557,329 | 5,569,396 | 5 / 18 | 1,442,893 | 17/0/1 |
| Small first | Full-data ratio | 5,486,610 | 5,574,545 | 5,589,936 | 5 / 18 | 1,425,677 | 17/0/1 |

The large-first minimax order coincides with the full-data ratio control. Its largest possible bill on the later logs is 55,784 below that logger. Only eight first failures could differ. None differed in the actual data. The preservation fit saved 23,168 answers with no possible changes on these logs. The minimax order from the other logger cost 4,672 fewer answers than the full-data training optimum on the later sample. The latter optimizes its own training data.

## Count the data acquisition bill

A full census of the 1,033 training checkpoints has 14,046,734 answers. With an existing large-first log, completing **every** cell would add 3,686,654 answers. The original full-data optimum saved only 17,216 more than the large-log minimax order on the later panel. This compares against buying the full table. The [acquisition experiment](ACQUISITION-RESULTS.md) measures what happens when the team instead buys only the prefixes it needs to identify the cheapest order or all prices. In this experiment the table was already public.

For a real team, item order, batch size, model identity, fixed proposals and unchanged answers matter. A team may respond to a different failure by training a different next model. The fixed-history guarantee cannot follow it onto that new path. No time savings or generalization to new questions follow from these archived prices.

## Reproduce the bounds and their witnesses

Run `python -B -S verify_censored.py` from the repository root. It checks all recorded charges and thresholds against the full arrays, enumerates each order and compares the observed changes and prices to their bounds. `--json` includes per-run differences. The [six small receipts](../results/censored/) contain partial logs and choices. `bash censored.sh` rebuilds them from the original panels, fits from the partial logs and [reruns the actual auditor on constructed completions](../scripts/censored_witness.py). All 16 combinations of logger, panel and log-based rule including the original attained the claimed endpoints and change counts. The synthetic fills keep the original observations intact.
