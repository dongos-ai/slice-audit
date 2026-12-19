# Live comparison of cache policies on one GPU

Local plan recorded before scoring the amended Pythia test panel. This is a systems follow-up to the [cold-cache design](CHAINS.md), motivated by observed costs on DataDecide and earlier engineering probes. The invalidated duplicate censuses and a 32-question validation probe were used for implementation. This document has no public timestamp. Cost projections and the size of the initial window come from the earlier study. Do not use timing to select a more favorable window, seed or subset.

## Setup

Use the final six amended Pythia-2.8B checkpoints (138k through 143k), the same 3,548 ordered ARC test items, fixed within-question batching and per-character score from the [checkpoint design](CHECKPOINTS.md). Use the [amended original weights](WEIGHTS.md) and a single active model. Each weight change releases the old model, checks the incoming file hash and materializes the next model. Repeated reads can benefit from the operating system's file cache. The software cannot require a cold disk or an otherwise idle desktop.

Run one chain per process from an empty response cache. Compare an exhaustive sweep (each model once) against the fresh and shared permutations in [the proof](DIFFERENCE.md). The edge count is five, with two tasks and a 3-point tolerance. One question costs one regardless of its number of choices. Also report the actual choice count. All models, scoring functions and comparisons are fixed. Public seeds are for reproduction only.

Both sequential policies get the same single-model optimization. In each task still active at the start of an eight-round window, buy any missing reference answers in the next 512 positions, clipped at the end. Never peek ahead to a future task retirement or to a candidate response. Candidate questions remain in rounds of 64. Pay for unused prefetch and charge every loading event. All orders and decisions must agree with the unprefetched rule on that draw. Reuse only exact model and item matches.

## Primary diagnostic

Use three cycles, with order rotated to put each strategy in each position once.

| Repetition | First | Second | Third |
|---:|---|---|---|
| 0 | census | fresh | shared |
| 1 | fresh | shared | census |
| 2 | shared | census | fresh |

Replay seeds as specified for DataDecide using the name **pythia-2.8b-arc** and the zero-based repetition. Also replay repetitions 0 through 31 from the full census to show the distribution of uncached work and decisions. The 32 repetitions include the three timed draws.

Record elapsed wall time from just before requesting the first model through the final decision, including model changes, hash checks, selection, tokenization, inference and cache operations. Include CUDA synchronization. Exclude interpreter startup, library imports, one-time question parsing, hardware checks and validation against the separately recorded census. Record model-change time as a subset, scored questions, choices, model loads, peak allocated GPU bytes and peak process working set. Also retain the ordered IDs and actual predictions per submitted request. Validate them after timing, including answers unused at stopping. Record any observed decision errors. Invalid or interrupted trials supply no timing evidence. Rerun the same arm after correcting a technical fault and keep a log of substantive exceptions.

Report every timing and the median of the paired fractional time reductions versus fresh, then versus a complete sweep. Call the speedup consistent only if all three runs are faster than the respective comparator and every sampled prediction matches. Three runs on one shared desktop cannot establish a population effect. Failures to reduce elapsed time matter even if answer counts fall. A passing-only panel says nothing about empirical false clearance. No pooling with the DataDecide results or with the warm-reference benchmark.
