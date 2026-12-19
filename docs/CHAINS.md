# Can we avoid full reference scans?

The [first checkpoint study](TRAJECTORIES.md) showed that almost all savings disappear if a user insists on a complete new reference at every step. Suppose the required product is a decision for each neighboring pair. Can we pay for only two partial score vectors and reuse work when a candidate becomes the next reference?

This design was written locally after seeing the first study. The file names and metadata of the three mixtures below were inspected. Their item outcomes have not been downloaded or used for this design. The protocol has no external timestamp or independent investigator. Keep results separate from the first experiment.

## Target

Take every available nonzero 750M and 1B checkpoint in **dolma1.7-no-code, falcon and fineweb-pro** from the pinned [DataDecide archive](https://huggingface.co/datasets/allenai/DataDecide-eval-instances). Use the same eight tasks, order, item validation and character-normalized score as in [the earlier design](CHECKPOINTS.md). Include every supplied training seed with at least two snapshots. Require an identical ordered suite across all runs. Score every adjacent pair, even after a block. Pretraining sources, task content and conventions can overlap the earlier study.

Fix the entire trajectory, models, item responses, rules and attempted comparisons before sampling. A candidate fails if any task loses more than three percentage points of net accuracy. Each chain begins with **no** scored items. Each previously unseen (model, question) pair costs one. A cache hit is free. Count all requests, including any that do not affect the final decision in their round. Nothing carries between repetitions or runs.

## Methods

Both random designs use the same paired sequential test. Draw a uniform random question order separately for each task. Every round takes 64 more questions per active task, clipped at its remaining size. Query both models on the same IDs. Retire tasks as they clear, stop a comparison at a block and run the next comparison regardless. The cache only answers questions after the test requests them. It cannot affect order, evidence, scheduling or model selection.

- **Fresh order** draws an independent order at every edge. Cache every response and exploit any overlap with the preceding edge. This is the primary comparator. Charging twice for every duplicate would artificially disadvantage it.
- **Shared order** reuses one permutation per task across every edge in the fixed chain. Each interior model's task cost is the maximum of the depths on its two incident edges.
- Show a complete census. Also use the cost of fully scoring every checkpoint except the last as an optimistic lower bound on strategies requiring complete references. In this comparison the final candidate is free.

For a task of size N take D as previous correctness minus candidate correctness. Block when its sum is at least k = floor(3N/100) + 1. To clear, test a null signed total at least B=k with sign +1. To block, test at least B=1−k with sign −1. Maintain separate wealths initialized to 2⁴⁰. At batch start let t be draws, m the signed sum and h the number of changes. Set u=(B−m)/(N−t), v=m/(t+32), q=(h+4)/(t+32)−v². Use floor(256(u−v)(1−u)/(q+(u−v)²)) clipped to [0,230] as the stake a for the batch. Before each signed draw x set R=N−t and L=B−m. Multiply the wealth by

$$
1+\frac{a(L-Rx)}{256(R-L)}
$$

and round the product down to an integer. Skip bets outside −R ≤ L < R. Check only at batch ends, applying deterministic completion bounds first. On E edges and G tasks use multiples **40E** for clearing and **40EG** for blocking. This budgets at most 2.5% probability for any wrong pair decision in a fixed chain. Report false clearances and false blocks separately. Shared permutations give no conditional protection against models trained in response to earlier queries. Use fresh randomness for adaptive candidates.

## Decision and diagnostics

Run 32 repetitions per trajectory. The replay seed is the first 128 bits of the SHA-256 digest of the UTF-8 string **chain-1/{run}/{rep}/{marker}** read as a big-endian integer. Use file stem for run, zero-based repetition, and either **all** for the common order or the zero-based edge number for the marker. Use NumPy's default generator seeded by [seed, zero-based task index]. No result-dependent tuning or exclusion.

Within each run take one minus the ratio of mean paid items (shared divided by fresh). Average these savings equally over trajectories. Use 10,000 whole-run bootstrap draws, seed 730101, and the 2.5% and 97.5% linear quantiles for a descriptive interval. Show each mixture, size and run. Require a **lower endpoint above 5%**, positive mean in every mixture, savings versus census and observed frequencies below 2.5% for each defined chain error type to call the improvement material. An empty class provides no error-rate evidence. Repeated audits and shared benchmarks do not create independent training trajectories.

Report the same-sample prefix-overlap bound by sorting depths across repetitions at each interior task and comparing the resulting sum of maxima. This holds the empirical depth marginals fixed and does not bound a different test. Show no-cache costs and any runs or replicates made worse. Count two active score vectors. Count model loads if only one set of weights fits, visiting uncached reference IDs first, then candidate IDs, in each round. Compute the equivalent cost per extra model load where a full sweep becomes cheaper. Saved questions may differ from savings in money, energy or time. A complete accuracy report still requires a census.
