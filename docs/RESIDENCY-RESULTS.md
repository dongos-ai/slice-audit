# A second weight slot changes the bill

[Design](RESIDENCY.md) · [Minimum-load proof](RESIDENCY-PROOF.md) · [Original comparison](RECORD-RESULTS.md) · [Verifier](../verify_residency.py)

**Two slots cut Lazy's extra weight loads from 9,795 to 464 on the additional panel** under least recently used replacement (LRU). The same requests still made 9,795 extra switches. Even with enough memory to eliminate every reload, a switch costing two answers puts Lazy behind Record by 437 answer units.

Record settles the threshold for future offers before retiring each checkpoint. Lazy can leave that work unfinished and return later. We replayed the actual requests for both policies on the same 35 trajectories, smallest task first, in batches of up to 64. Verdicts, first failing tasks, per-offer charges and purchase depths matched the original records for each policy.

## Loads for the same requests

Each run starts empty. A slot holds one checkpoint. Switching to a resident model needs no load. A miss requires a load even for a single request. Evicting weights leaves the purchased answers intact. Record loads each visited checkpoint exactly once. Lazy visits the same set on these runs.

| Panel | Runs | First loads per policy | Record scores | Lazy scores | Scores saved | Extra switches |
|---|---:|---:|---:|---:|---:|---:|
| Development | 18 | 518 | 6,475,503 | 6,456,743 | 18,760 | 10,068 |
| Additional | 17 | 515 | 6,171,930 | 6,152,777 | 19,153 | 9,795 |

The next table counts **reloads** summed within each panel. LRU uses past visits alone. The offline minimum allows the eviction rule to see the whole request sequence. It gives a lower bound for every online rule on those fixed requests.

| Slots | Development LRU | Development minimum | Additional LRU | Additional minimum |
|---:|---:|---:|---:|---:|
| 1 | 10,068 | 10,068 | 9,795 | 9,795 |
| 2 | 450 | 247 | 464 | 272 |
| 3 | 144 | 41 | 173 | 54 |
| 4 | 59 | 7 | 84 | 20 |
| 5 | 26 | 1 | 55 | 7 |
| 6 | 13 | 0 | 39 | 2 |
| 7 | 10 | 0 | 18 | 0 |
| 8 | 7 | 0 | 10 | 0 |
| 9 | 4 | 0 | 8 | 0 |
| 10 | 4 | 0 | 5 | 0 |
| 11 | 0 | 0 | 4 | 0 |
| 12–14 | 0 | 0 | 2 | 0 |
| 15–16 | 0 | 0 | 1 | 0 |
| 17–52 | 0 | 0 | 0 | 0 |

The most demanding run depends on the rule. On *dclm-baseline-25p-dolma1.7-75p-750M-14*, four slots could eliminate reloads with foresight, while LRU took 17. On the corresponding 750M run 2, the minimum was seven slots and LRU took 15. The last few reloads can dictate capacity even when they barely affect the pooled cost.

## When does Lazy win?

Price one new answer at one unit, each model switch at $s$ and each weight load at an additional $w$. With $L$ extra loads from the table, Lazy's net saving is

$$
\begin{aligned}
\text{Development}&\quad 18{,}760-10{,}068s-Lw \\
\text{Additional}&\quad 19{,}153-9{,}795s-Lw.
\end{aligned}
$$

Positive savings favor Lazy. Zero means a tie. Once $L=0$, the switch prices that tie are $4690/2517$ and $19153/9795$ respectively, regardless of load price.

For example, price a switch at one answer and a load at 100. On the additional panel with three slots, Lazy **loses 7,942** units with LRU but **saves 3,958** with optimal eviction. With four slots, even LRU saves 958. A deployment would need its own measurements to choose prices.

Each entry below gives the fewest slots for a strict pooled Lazy win as **LRU / offline minimum**. At $s=2$ Lazy cannot win on either panel at any capacity or nonnegative load price. No tested capacity tied on the specified price grid.

| Panel | Switch price | Load 1 | Load 10 | Load 100 | Load 1,000 |
|---|---:|---:|---:|---:|---:|
| Development | 0 | 1 / 1 | 2 / 2 | 3 / 3 | 6 / 4 |
| Development | 1 | 2 / 2 | 2 / 2 | 4 / 3 | 8 / 4 |
| Additional | 0 | 1 / 1 | 2 / 2 | 3 / 3 | 7 / 5 |
| Additional | 1 | 2 / 2 | 2 / 2 | 4 / 3 | 9 / 5 |

## Check the replay

~~~sh
python -S verify_residency.py
python -S verify_residency.py --json
~~~

The [collector](../scripts/resident_study.py) simulates LRU and farthest-next-use eviction. The verifier reconstructs both policies' requests from archived answers, counts distinct intervening models for LRU and packs reuse intervals to check the minimum independently. The JSON report retains each trajectory and all capacities.

This follow-up used known switch and answer bills. It estimates the effect of cache capacity on those fixed traces under equal model sizes within a run, free evictions and no prefetch or overlap. It cannot establish how many models a device can hold, how long each load takes or how a different query order would perform.
