# Recheck the cold-chain results offline

From the repository root, use Python 3.10 or later. The first command performs a quick consistency check. The second regenerates **all 33,536 sampled decisions and bills**. It requires more CPU time. Neither needs site packages, model downloads or a GPU.

```sh
python -S verify_chains.py
python -S verify_chains.py --exact
python -S -m unittest discover -s tests -p "test_verify_chains.py"
```

The [checker](../verify_chains.py) starts from the shipped [correctness bits](../results/chain_inputs/) and [stopping ledger](../results/chains/decisions.csv). It uses the array reader, table comparators, suite constants and PCG64 random stream from [verify_trajectories.py](../verify_trajectories.py). It imports no audit or analysis implementation.

## What should reproduce

| Check | Expected result |
|---|---|
| Census of 542 checkpoints in 18 runs | 122 of 524 neighboring pairs fail |
| All 32 replays per run per policy | 33,536 decisions and one false clearance |
| Pooled paid scores | 168,535,937 fresh and 144,916,974 shared |
| Equal-weight mean of run savings | 14.01%, with a descriptive 95% interval of 13.52% to 14.54% |
| Shared orders under the most favorable matching of observed depths | 139,847,958 scores |

For each task, subtract the candidate's correct count from its predecessor's count. A pair fails if any net loss **exceeds** 3% of task size. Every ledger row must match the resulting census, model pair, repetition and policy in order. The checker validates batch boundaries, possible completion bounds, the reported decision and its error classification.

Shared prefixes give exact overlap. If a task previously reached `p` and now reaches `d`, the reference owes `max(0, d − p)` answers. For prefetch, round `d` up to the window end and clip at task size. A bit mask counts each window needing a reference visit once, even when several tasks miss together. The verifier rebuilds [all window totals](../results/chains/windows.csv), [load-price comparisons](../results/chains/capacity.csv), [repetitions](../results/chains/replications.csv), [runs](../results/chains/runs.csv) and [summary fields](../results/chains/summary.json). The bootstrap draws whole runs 10,000 times with seed 730101.

The empirical floor has a second calculation. Align sorted task depths across replays at every edge. For each rank, pad the resulting sequence with zero at each end. Its contribution is the sum of the depths plus half the sum of absolute jumps, by `2 max(a,b) = a + b + |a − b|`. This bound holds for the recorded depth distributions.

## Inspect the one error

On FineWeb-Pro 750M seed 2, replay 11, the checker reconstructs **47,500 → 48,750** on all eight tasks. It derives the [question order](../results/chains/miss_order.csv) from the [public seed rule](CHAINS.md), using a reverse Fisher–Yates shuffle. It checks every ID, round and both correctness bits. It recomputes both stakes with rational arithmetic, floors wealth after each draw and checks every task's first stopping round.

BoolQ gained 19 net correct answers on the first 192 items. The [third-round clearance wealth](../results/chains/miss_evidence.csv) was exactly `7043542783257128`, above `2000 × 2⁴⁰`. The full task lost 120 answers, exceeding the allowed 98. The [tests](../tests/test_verify_chains.py) swap two questions with identical answers. The evidence remains the same, but the seed check catches the swap.

## Which purchases does the checker reconstruct?

**Quick check.** For fresh orders the checker regenerates the first cache intersection in replay zero of **each run**. Elsewhere it checks the aggregate of the overlap bounds `max(0, p + d − n)` through `min(p, d)` for task size `n`, batch capacities, load counts and the resulting bills. A coordinated change within the bounds could survive these checks. Only the false clearance gets a full betting replay.

**Exact check.** For every run and repetition, generate a separate permutation per task and edge for fresh sampling, or one per task for the shared chain. From the two checkpoints’ correctness bits, the [independent integer test](../verify_decisions.py) reconstructs each synchronized round with denominator 40 times the number of edges. It checks both boundaries and determines the first blocking task or final clearance without reading any stopping depths from the ledger.

At each edge, the checker intersects every 64-item batch with the preceding candidate’s actual purchased IDs in that task. A round with any missing answers sends one combined reference request before the candidate request. The checker tracks which model is resident, counts loads and retains only the new candidate’s prefix for the next edge. It compares every stop, reason, depth, purchase, cache credit, submission and load count against the ledger. A [regression test](../tests/test_verify_chains.py) changes three cost fields together by one item. The quick bounds accept that row and the exact replay rejects it.

For a complete comparison against the study implementation, run `EXACT=1 bash chains.sh` with NumPy and a separate output directory. The [script](../chains.sh) compares the regenerated files against the archive and then runs the independent exact check on that archive.

## Where the evidence ends

Both modes start from archived correctness bits. They cannot authenticate upstream answers, establish independence of training runs or infer an error guarantee from a single observed miss. The request IDs are reconstructed from the seeds. The ledger records counts and stopping depths, with a full ID trace only for the false clearance. See the [assumptions and proof](DIFFERENCE.md).
