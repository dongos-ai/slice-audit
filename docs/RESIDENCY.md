# How many model changes require a weight load?

December 20, 2026. This follow-up uses known [Record](RECORD-RESULTS.md) and [Lazy](PEAK-RESULTS.md) bills and switch counts. It was designed after the one-slot break-even price was known. It does not use the task-order transfer panel. This local record fixes the resource model before counting multi-slot loads on the archived traces.

## One experiment on actual requests

Replay all 35 eligible development and additional trajectories with the original small-first order and batches of 64. Include the first checkpoint. For each trajectory and method collapse consecutive requests for the same model, carrying the last model across offer boundaries. Keep the model identity on every remaining visit and verify all recorded outcomes, bills, model changes and final prefix depths per offer. Record does not revisit an earlier checkpoint. Lazy can return repeatedly to the same accepted one. Do not infer load counts from only the number of switches.

Use a cold cache per trajectory with $k$ identical slots. Every model in a trajectory has the same nominal size. A request to a nonresident model loads it into a slot, evicting an old resident if necessary. No direct execution without residency, no prefetch or overlap, free evictions. A **switch** changes the model being queried whether or not it was already resident. A **load** brings an absent model into the cache, including the first one. The cache holds weights. The stored prefix counts used for decisions remain available across weight evictions.

For every $k$ from one through the largest number of distinct checkpoints in either panel, compare online least-recently-used (LRU) replacement with offline eviction of a resident whose next use is farthest in the future. Give an independent minimum proof using intervals and compare to exhaustive small examples. Check all one-slot counts against switches plus one. Record the minimum capacity at which every checkpoint can be loaded just once and check it against overlap of lifetimes.

## Separate the costs

Within each panel pool work in equivalent answer units. Price one previously unscored answer at one unit, each switch at $s\ge0$ and each cold load at $w\ge0$. Let $A$ be answers saved by Lazy relative to Record, $D$ the extra switches and $L(k)$ the extra loads. The break-even boundary is

$$
D s+L(k)w=A.
$$

Report this boundary even when one coefficient vanishes. Profile the smallest capacity where Lazy becomes strictly cheaper under LRU or any feasible eviction controller for $w=1,10,100,1000$ and $s=0,1,2$. Preserve ties and impossibilities. These are sensitivity prices, not measurements. Retain each run and both panels separately. No throughput, deployment latency or device capacity is inferred. The [timing studies](ARC.md) use different models and workloads.
