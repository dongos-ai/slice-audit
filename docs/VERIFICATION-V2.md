# Reproduce Slice Audit

Run these commands from the repository root. [Trace a release decision](../peaks.html), [price checks the logger skipped](../ordering.html#logs) or [inspect the evidence for a winner](../ordering.html#buy).

| Goal | Starting point | What you need |
|---|---|---|
| Check archived claims and proofs | [Offline checks](#one-command-no-installation) | Python 3.10+ and the checkout |
| Exercise the library, including recovery after a restart | [Install and test](#install-and-test) | Python and NumPy |
| Rebuild the experiments and compare outputs | [Reduced answers](#recompute-from-the-reduced-answers) | CPU, NumPy, Bash and GNU command-line tools |
| Check the upstream checkpoint scores | [Publisher files](#start-from-the-publisher-files) | Pinned DataDecide archives, downloaded or cached |
| Score the Pythia models and take new timings | [Hardware reproduction](#reproduce-arc-and-scale) | Separate inference environment, weights, ARC data and compatible GPU |

## One command, no installation

~~~sh
python -B -S verify_all.py
~~~

[The runner](../verify_all.py) checks the inventory and hashes of local design records, then runs the offline evidence checks. Add `--verbose` for individual reports. A study can miss its criterion and still pass verification. For example, the [transfer gain](ORDERING-RESULTS.md) fell short even though every bill agreed.

Use `python -B -S verify_all.py --exact` for the slower independent reconstruction of seeded schedules, stopping decisions and cache hits where the default checks use bounds. It also replays the reverse-order and single-item controls for the original peak policies. Both modes check the offline minima, one-visit charges, residency and exhaustive transfer prices. Neither runs the production NumPy callbacks, downloads models or takes new timings.

The default runs one check at a time. With spare CPU and memory, `python -B -S verify_all.py --exact --jobs 4` allows four concurrent checks. Each uses a separate Python process. Design records are checked first. Output stays in the same order, so long replays can delay later messages. The checks keep their own timers. Overlapping times cannot be added to measure the whole run.

### Deterministic releases and proofs

For a short review run `python -B -S verify_order.py`, `python -B -S verify_censored.py` and `python -B -S scripts/batch_certificate.py`. These print the price of proving the release decisions, the bills attainable with missing answers and the extra purchases that certify one cheapest order. The three prices answer different questions.

| Question | Command | Scope |
|---|---|---|
| Can valid local approvals accumulate losses? | `python -S scripts/drift.py` | Local census votes, initial model and previous accepted highs |
| Would protecting every task peak change approvals? | `python -S verify_peaks.py results --exact --json` | Both promotion paths, all four original policies, complete-run minimum proofs and per-run training cadence |
| Can each model be retired after one visit? | `python -S verify_record.py results --json` | Derives Record, Terminal and Commit depths and replays Lazy across all three settings |
| How much could switching cost? | `python -S scripts/record_prices.py results --json` | Exact pooled ties, per-run bills and hypothetical wins, ties and losses |
| Which visits need weight reloads? | `python -S verify_residency.py --json` | Least recently used replacement and minimum loads with foresight on the same visits |
| What does naming the first failure cost? | `python -S verify_order.py --exact --json` | Minimum proofs, arbitrary answers, ordered prefixes, batches and the online controls |
| Does a fitted order transfer? | `python -B -S verify_ordering.py --json` | Fits checked against all 40,320 orders, four transfer schedules, all hindsight prices and paired intervals |
| What can incomplete logs establish? | `python -B -S verify_censored.py --json` | [Both logging orders](#replay-the-incomplete-logs), sharp answer bounds, possible and actual first-failure changes and per-run savings |
| How much evidence identifies the cheapest order? | `python -B -S scripts/batch_certificate.py results --json` | [One-batch decisions and controls](#verify-selective-purchases), charges, partial prefixes and a necessary cost |

### Randomized comparisons and feedback

| Question | Command | Scope |
|---|---|---|
| Can group reports break order reuse? | `python -S scripts/five_bits.py` and `python -S scripts/eleven_bits.py` | Finite counting and integer evidence on constructed models |
| Which real error changed the reference? | `python -S scripts/decision_miss.py` | Replays two complete paths including a wrong promotion |
| What did the incumbent policy pay? | `python -S verify_decisions.py --exact` | 80,000 live and forced replay comparisons |
| What did order restarts cost? | `python -S verify_restarts.py --exact` | 112,000 comparisons and three matched controls |
| What do group reports cost? | `python -S verify_coverage.py --exact` | 96,000 comparisons, independent group interleaving and two matched controls |
| How much does one minimum group name cost? | `python -S scripts/least_bound.py` and `python -S verify_least.py --exact` | Exact fixed-prefix expectation, a small enumeration and 64,000 archive comparisons |
| Do repeated challenges change the best exchange? | `python -S scripts/anchor_price.py`, `python -S scripts/anchor_floor.py`, `python -S scripts/anchor_exception.py`, `python -S scripts/anchor_menu.py` and `python -S verify_anchor.py --exact` | Exact union sizes, a six-item exception, bounds for changing minima and 64,000 comparisons with promotion-dependent plans |
| What did reordering alone cost? | `python -S scripts/anchor_cross.py` | Two exchange rules priced at identical observed depths and promotions, recalculating both bills |
| When can either exchange save in expectation? | `python -S scripts/anchor_uses.py` | Compare the first two uses and later uses on a common census path, including replays after wrong verdicts |
| Can the variable-minimum construction be sampled? | `python -S scripts/anchor_draw.py --turns 128 --seed 7` | A seeded demonstration with actual permutations. See the [integer ticket construction](ANCHOR-MENU.md#sampling-the-construction-directly) for the law. |
| What if every update advances? | `python -S verify_chains.py --exact` and `python -S scripts/pair_sensitivity.py` | All 33,536 votes and their model loads, with [batch-level cache reconstruction](CHAIN-CHECKS.md) and a draw-pairing sensitivity |
| What if the reference is already known? | `python -S verify_trajectories.py --exact` | [All five policies across 152,160 trial rows](TRAJECTORY-CHECKS.md), including repeated comparisons |

See [ARC and SCALE](#reproduce-arc-and-scale) for separate offline timing checks. These checks establish consistency of the supplied files. They cannot authenticate an upstream training history, date a local design or recover unseen measurements. The [original multilingual project](../FIRST-STUDY.md) retains its own study records.

## Install and test

The research replays use Python 3.12 and NumPy 2.2.6. The distribution is `sliceaudit-local` and the import is `sliceaudit`. Keep the checkout for the examples and stored answers. The examples use NumPy and the installed library. Offline installation from source requires local copies of the build dependencies, including setuptools 69 or newer. The verification commands above need none of these packages. The commands below use Bash. On native Windows use `.venv\Scripts\python.exe` directly in place of the activated interpreter.

~~~sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.2.6 .
source .venv/bin/activate
python -m unittest discover -s tests -v
python examples/peaks.py
python examples/task_order.py
python examples/record_session.py
python examples/censored_order.py
python examples/learn_order.py
python examples/release.py
python examples/chain.py
python examples/incumbent.py
python examples/coverage.py
python examples/least.py
python examples/receipt.py
~~~

The [six-policy example](../examples/peaks.py) uses a recorded trajectory. The [order fit](../examples/task_order.py), [restart](../examples/record_session.py) and [incomplete log](../examples/censored_order.py) examples use constructed data. In the incomplete log, expect a bill of 13, a range of 7–8 after reordering and exactly 10 if every first failure must stay fixed.

The [selective purchase examples](../examples/learn_order.py) first certify a bill of seven with one new answer. In the second case, check that reranking after each batch buys 64 answers versus 2,048 when waiting for a task verdict. Both certify the same bill of 2,228. See [the callback contract](INTEGRATE.md#pay-for-missing-answers-only-when-they-matter).

For the full restart comparison, run the following with NumPy available.

~~~sh
python -B -m scripts.restart_session results
~~~

The [restart checker](../scripts/restart_session.py) serializes and restores the initial state and every completed offer across all four transfer orders. It compares each model, ordered ID batch, purchase depth, verdict, blocker and bill against uninterrupted Record, checks the deposited switch ledger and recomputes thresholds from the full scores. It reports the largest snapshot. This is an in-memory check. The caller must provide [stable identities and durable writes](INTEGRATE.md#resume-record-between-offers), prevent rollback and account separately for failed requests.

See [callback conventions](INTEGRATE.md#select-a-callback-contract) before replacing a lookup. The scored-reference callback accepts **errors**. The paired and peak callbacks accept **correctness**. For a new randomized audit omit the replay seeds. Private shuffles use bounded Fisher–Yates swaps, and their guarantees depend on controlling feedback, including timing.

## Recompute from the reduced answers

Use fresh output directories outside `results`. The example separates the output of each driver because some also copy their controls. Keep LF line endings for exact byte comparisons. These commands assume the installed environment above. Set `REDUCE=0` and `INFER=0` for offline CPU replay.

~~~bash
(
  set -e
  export WORKERS=3 REDUCE=0 INFER=0
  mkdir -p rerun
  replay="$(mktemp -d "$PWD/rerun/replay-XXXXXXXX")"
  for study in chains trajectories decisions restarts coverage least anchor peaks order ordering censored arc arc_chain scale
  do
    SLICE_OUT="$replay/$study" bash "$study.sh"
  done
)
~~~

To run just one driver, for example, use `SLICE_OUT="$PWD/rerun/transfer" bash ordering.sh`. Each checks its design records and compares regenerated artifacts with those in the repository. For large replays the number of CPU cores and disk layout affect elapsed time.

- **Chains** reconstructs 576 fixed schedules per policy. It repeats the replay with prefetch, charges all unused answers, checks the one false clearance and regenerates the chart. Add `EXACT=1` for independent reconstruction of each on-demand schedule.
- **Trajectories** checks a combined digest of filenames, steps and decompressed answers for all 24 input runs. Six C4 development runs stay out of the estimates. The 18 held-out runs contain 543 checkpoints and 152,160 trials, including overlapping comparisons between cadences. `EXACT=1` adds the independent seeded replay.
- **Decisions** repeats the entire incumbent workload and the forced census controls. It reconstructs the sample error, feedback exhibits and trial records. **Restarts** reconstructs all seven disclosure schedules. Prefix either command with `EXACT=1` for the independent seeded check as well.
- **Coverage** reconstructs six resolutions including the endpoints. **Least** checks the fixed-prefix bound and all four policies on the partition with equal eligible groups. **Anchor** uses the plan from the incumbent’s first appearance and reconciles the three unchanged controls, including the immediately preceding plan. The exact option is available for each. Together with the incumbent and restart studies this gives 416,000 seeded comparison records, including repeated controls, for the independent implementation. These records reuse the same 500 offers.
- **Peaks** rebuilds six policies, offline certificates, weight residency records and the [interactive report](../peaks.html). **Order** reconstructs first-failure proofs. **Ordering** checks a fitted permutation on three further mixtures. **Censored** fits from partial logs, [replays extremal completions](#replay-the-incomplete-logs) and [repeats the purchase searches](#verify-selective-purchases).
- **ARC**, **ARC chain** and **Scale** rebuild reports from recorded inference. The [hardware section](#reproduce-arc-and-scale) distinguishes replayed workloads from measured trials.

## Start from the publisher files

The DataDecide studies use **16 distinct compressed sources** across the [scored-reference](artifacts.json), [chain](chains.json), [incumbent](decisions.json), [additional peak](peaks.json) and [order transfer](ordering.json) manifests. They specify sizes, source commits and digests. Allow tens of gigabytes for the cache. Reduction checks archived model scores and suite alignment on CPU. It does not retrain the models or run inference.

~~~bash
(
  set -e
  export SLICE_CACHE="$PWD/cache" WORKERS=3
  mkdir -p rerun
  rebuilt="$(mktemp -d "$PWD/rerun/from-source-XXXXXXXX")"
  for study in trajectories chains restarts peaks ordering
  do
    REDUCE=1 SLICE_OUT="$rebuilt/$study" bash "$study.sh"
  done
)
~~~

Set `export OFFLINE=1` to require a complete cache. The restart driver includes the incumbent replay. The peak driver reduces the six archives behind the fitted order. The ordering driver reduces **only the three transfer archives** and refits from the stored training matrices already checked against source by the peak driver. Run both to cover all nine inputs, then `bash censored.sh` for the incomplete logs. That driver reads the matched matrices under `results` and has no separate reduction step.

For the remaining feedback experiments, use `REDUCE=1 bash coverage.sh` and `REDUCE=1 bash anchor.sh` with separate fresh `SLICE_OUT` paths. Both repeat the incumbent reduction. Anchor also runs the minimum-group study. See the [DataDecide notes](TRAJECTORIES.md#data-and-model-provenance) and [irregular-step ledger](DECISION-RESULTS.md#what-entered-the-panel).

## Rebuild the peak study

**Check the panels separately.** Development reuses 518 checkpoints in 18 runs and 500 offers. The [additional panel](PEAK-RESULTS.md#the-additional-panel) has 515 eligible checkpoints in 17 runs and 498 offers. Dolma 1.7 without math or code, 1B seed 4, has only step 57,500. One model gives no comparison. The offline check matches the [exclusion row](../results/peak_inputs/ineligible.csv) to the exact identity, step, suite and answer digest pinned in [the verifier](../verify_peaks.py). Only reduction from source recomputes that digest from the excluded answers. Missing and extra steps for eligible runs appear in `runs[].available` with `--json`.

**Rebuild from stored answers or from source.** With the Python and NumPy environment above, choose one of these commands. [The script](../peaks.sh) creates a fresh subdirectory under `SLICE_OUT` each time, compares decompressed records and checks the rebuilt page byte for byte. `REDUCE=1` also processes three incumbent archives and the three additional ones. Set `OFFLINE=1` to require an existing cache.

~~~sh
bash peaks.sh
REDUCE=1 bash peaks.sh
~~~

**Check the scope of each claim.**

- [PEAK](PEAKS.md) compared Complete, Eager, Commit and Lazy. The main order is shortest task first in batches of up to 64. `--exact` adds replay with reversed priority and with single-item batches. In the JSON check `additional.counts` for 45 approvals exclusive to the local rule and none exclusive to the peak rule. In `additional.methods.main.effect`, Lazy saved **0.5188%** over Commit averaged equally across the 17 runs, below the required 2%. Only this comparison has a [materiality test](PEAK-RESULTS.md).
- [Record and Terminal](RECORD.md) reuse both panels in an exploratory follow-up. [Their checker](../verify_record.py) uses hit and miss positions to establish the shortest admissible prefixes, recomputes Commit and Lazy and compares purchases after every offer. Record must be ready to continue. Terminal knows the last offer in advance.
- [Switch pricing](RECORD-RESULTS.md) pools bills. On the main additional panel Lazy saved 19,153 answers versus Record and incurred 9,795 extra switches. The pooled tie is exactly `19153/9795` question costs per switch. `no_lazy_win` gives the prices at which Lazy wins on **no individual run**.
- [Residency](RESIDENCY-RESULTS.md) fixes the actual visit sequences on the main setting. Each run starts empty. A switch to a resident model needs no load. Two slots with least recently used replacement reduced Lazy’s extra loads on the additional panel to 464. The [minimum-load proof](RESIDENCY-PROOF.md) allows foresight on that same sequence. Both load and switch prices are hypothetical. No serving time was measured here.

**Inspect a single proof.** Use a new filename for the export. The checker then needs only that file and Python’s standard library.

~~~sh
python -S scripts/peak_receipt.py export minimum.json --results results
python -S scripts/peak_receipt.py check minimum.json
~~~

The standalone check deduces the verdict sequence from revealed answers. Question marks are unconstrained. [Full verification](../verify_peaks.py) also checks the witness against the archived values and proves the [offline minimum](PEAK-PROOF.md). That proof can select any answers in hindsight. The [one-visit bound](RECORD-PROOF.md) requires fixed prefixes, whole batches and the first failing task.

**Separate the cost of each restriction.** In `verify_order.py --json` inspect `additional.main.pooled`. Each column adds a requirement on the same 17 runs. The first four are separately optimized [hindsight proofs](ORDER-RESULTS.md).

| Verdicts only | Also [first failure](FIRST-BITS-PROOF.md) | Also [item order](ORDER-PROOF.md) | Also batches of 64 | Online Lazy |
|---:|---:|---:|---:|---:|
| 4,298,786 | 4,979,339 | 6,041,099 | 6,111,978 | 6,152,777 |

Subtract `batches` from `lazy`. Only **40,799 answers** separate Lazy from the minimum under matching constraints. In `additional.reverse.pooled`, Lazy buys 799,069 fewer than in the main replay, but reversing task priority can change the required first failure. The default verifier checks all four minima under both priorities. `bash order.sh` rebuilds the witnesses from stored answers, compares decompressed archives and runs `--exact` for the online controls.

To regenerate just the page from verified archives, run `python -B -S scripts/peak_view.py results replay-peaks.html`. Compare it with [peaks.html](../peaks.html) and inspect the [switch-price control](../peaks.html#visits).

## Rebuild the order transfer study

[Ordering](ORDERING.md) asks whether one fitted task permutation reduces Record’s purchases on further models. The questions stay fixed. Fit on 35 earlier runs with 998 offers, then compare four frozen orders on 18 further runs with 524 offers. The last scheduled promotion still pays for continuation. The [transfer report](ORDERING-RESULTS.md) records the shortened DCLM trajectory and the corrected Falcon archive path.

~~~sh
python -B -S verify_ordering.py --json
bash ordering.sh
~~~

The first command reconstructs the training optimum and failure-rate ranking, checks each offer against the census and prices every permutation on both panels. The frozen training winner beat large first on nine transfer runs and tied on nine. The 1.424% mean saving had a 0.562% lower endpoint, missing the required **lower endpoint above 2%**. The [Bash driver](../ordering.sh) refits with the [subset solver](ORDERING-PROOF.md), compares the fit with [the frozen file](fitted-order.json), calls Record for all four orders, compares every decompressed receipt and checks the [restart path](../scripts/restart_session.py).

With `REDUCE=1 bash ordering.sh`, the driver first verifies the fit on stored training data, then rebuilds the transfer matrices and manifests from the three [pinned sources](ordering.json). For the training sources run `REDUCE=1 bash peaks.sh` separately. The driver compares the new receipts with the originals and regenerates the page from the deposited results.

To regenerate the [page](../ordering.html) and [acquisition figure](../results/batches/figure.svg) use `python -B -S -m scripts.ordering_view results replay-ordering.html --figure replay-acquisition.svg`. Choose unused filenames. The [exporter](../scripts/ordering_view.py) checks the four bills, all permutation prices, the incomplete logs and the purchase evidence. The Bash driver compares both outputs byte for byte.

## Replay the incomplete logs

The [retrospective study](CENSORED-RESULTS.md) hides answers on the **same** 35 training and 18 transfer runs after the original study had seen the full data. Each logger stops a rejected challenger at its first failure. Initialization and promotion cleanup cost the same in every order. Only the rejected challengers can change the bill.

~~~sh
python -B -S verify_censored.py --json
bash censored.sh
~~~

- **Check the archive.** The [verifier](../verify_censored.py) reconstructs each log and checks both fits against [all 40,320 permutations](../scripts/censored_bound.py). In `large.fit.prices`, subtract `robust.upper` from `logger.paid` for the guaranteed saving of **418,021 answers**, or `robust.paid` for the observed 471,518. The first failure changed on 15 offers out of 24 possible. The `preserve` endpoints coincide, with 116,462 saved and zero possible changes. These [bounds](CENSORED-PROOF.md) hold over missing answers on the fixed histories. They give no confidence level or guarantee on future offers.
- **Rebuild with NumPy.** The [driver](../censored.sh) fits each plan in a separate process given only its own training log. It compares the [six decompressed receipts](../results/censored/) and runs [Record on constructed completions](../scripts/censored_witness.py). These preserve the observations and attain both cost endpoints and the maximum number of changed first failures in separate replays. The witness check covers the logger, minimax, preservation and free-pass rules on both panels for both loggers.

**Check the comparator.** In `large.orders`, `robust` and `greedy` are identical. The minimax fit recovered the full-data failure-rate order from a cheaper source. On transfer the training optimum saved 17,216 more answers than this common order. Buying its evidence would have cost much more.

## Verify selective purchases

The [acquisition study](ACQUISITION-RESULTS.md) prices hypothetical purchases of already archived answers. Each method starts over from the same log. It can extend a skipped task only in whole batches of up to 64. Unseen bits can vary freely. Each run, checkpoint and question identifies a separate answer. Both loggers and panels appear in each report. A search on `test` learns from the transfer panel itself. Use the [frozen order](ORDERING-RESULTS.md) for the earlier transfer claim.

~~~sh
python -B -S scripts/acquisition_price.py results --json
python -B -S scripts/learn_certificate.py results --json
python -B -S scripts/insertion_floor.py results --json
python -B -S scripts/batch_certificate.py results --json
~~~

In each JSON report open `large.fit`. The table counts **additional answers beyond the original 10,360,080**.

| Check | Field | Extra answers |
|---|---|---:|
| Fill every gap in the full table | `census_extra` in [acquisition_price](../scripts/acquisition_price.py) | 3,686,654 |
| [Exact minimum for all 40,320 prices](ACQUISITION-PROOF.md) on this history | `actual` in the same report | 3,296,406 |
| Reconsider after a complete sweep | `extra` in [learn_certificate](../scripts/learn_certificate.py) | 3,251,057 |
| Lower bound to prove one winner and its bill | `floor` in [insertion_floor](../scripts/insertion_floor.py) | 1,672,648 |
| Reconsider after one batch | `extra` in [batch_certificate](../scripts/batch_certificate.py) | 1,764,124 |

**What did the evidence buy?** In the batch report, `seen + extra` gives 12,124,204 answers spent. It includes unfinished tasks in `partial_paid`. The certified historical bill `total` is 9,882,405. The [lower bound](INSERTION-PROOF.md) includes 36,552 mandatory answers on the winning path plus evidence against rivals. The minimum cost to prove the first winner and its exact bill remains unknown.

**Check the mechanism.** The batch checker verifies the [purchased prefixes](../results/batches/) force that bill and the lexicographically first winning order. Compare `controls.width-vote.extra` with `extra`. Reconsidering after each batch saved just 960 answers over finishing one task at the same priority. To verify the purchase choices themselves run `bash censored.sh` with NumPy. The [driver](../censored.sh) repeats the sweep, [batch search and three controls](../scripts/batch_study.py) and compares receipts. The three controls were added after seeing the batch results.

## Seven additional sizes

~~~sh
python -B -S verify_shift.py
bash shift.sh
REDUCE=1 WORKERS=3 bash shift.sh
~~~

Both modes of the main runner call the first command. It audits the [208 histories](SHIFT-RESULTS.md) on all smaller sizes in the same 16 archives. It checks the post-reduction hit digest, recomputes the 30,820 exact decisions, prices every fixed permutation, reproduces the mixture bootstrap and verifies the [shared-log](../scripts/shared_log.py) and [variable-order](../scripts/shift_flex.py) follow-ups. It compares the result with [the saved report](../results/shift.json). The preceding purchase checks in the full runner validate the training fee independently.

The second command reconstructs every bill with the NumPy scorer, then regenerates the [interactive exhibit](../shift.html) and chart. The third starts from 78,288,631,059 bytes in the [locked inventory](size-shift.json) and first matches all schedules, identities and response arrays. Set `OFFLINE=1` to require cached files. Reuse the cache populated by the preceding DataDecide commands. All three commands leave the deposited evidence in place.

## Reproduce ARC and SCALE

### Check saved predictions and timings offline

~~~sh
python -B -S verify_weights.py
python -B -S verify_arc.py --exact
python -B -S verify_scale.py --exact --draws
python -B -S scripts/scale_pairing.py
~~~

- [Weight verification](IDENTITY.md) checks deposited comparisons. The optional publisher checks examine a signed zero and a distinguishing coordinate. Recomputing all parameter hashes requires the model files.
- [ARC](ARC.md#reproduction) checks eight censuses and the separate 143k repeat. The repeat contributes no new trial. The default check matches [trial identities](../results/arc/trials.csv), census decisions and purchase bounds, then recomputes [summaries](../results/arc/summary.json) for all seven and the five late updates. `--exact` replays all 2,016 scored-reference trials across five net and four retention policies, including their stopping reasons and choice bills. The twelve warm benchmarks retain aggregates. Their submitted IDs cannot be recovered from those logs.
- [Cold ARC](ARC-CHAIN.md) has three timed rotations of three arms. Exact verification reconstructs all 32 rotations, including the nine timed trials, and checks those trials’ submission boundaries and predictions. The [six earlier transcripts](ARC-RESTART.md) stay separate from the primary timing estimates.
- [SCALE](SCALE-RESULTS.md) has five candidates, three arms and three measured cycles each, for 45 timed trials. The 32 draws include the first three measured draws. Exact verification independently reconstructs 320 sampled decisions across the two screening methods. `--draws` prints the selections, bills and errors. [Pairing](../scripts/scale_pairing.py) shows when routed and uniform requests coincided.

With NumPy installed, `bash arc.sh`, `bash arc_chain.sh` and `bash scale.sh` regenerate tables and exhibits from saved inferences. The SCALE driver also checks the exact schedule. These checks cannot authenticate a clock or measure another machine.

### Take new measurements

Use a separate inference environment and fresh, distinct cache and output paths. Follow the [ARC commands](ARC.md#reproduction) or [native Windows guide](WINDOWS.md). Full ARC staging needs at least 140 GB for model data alone. In Bash, `INFER=1 RETIME=1 bash arc.sh` stages and scores the eight checkpoints and times the warm comparison. Then use `INFER=1 bash arc_chain.sh` with the same cache and output root for the nine cold trials.

SCALE requires a separately staged offline cache of the ARC test files and five candidate exports. Use [the Windows instructions](WINDOWS.md#reproduce-the-five-model-scale-screen) or `INFER=1 bash scale.sh` with a **new** `SLICE_OUT`. It checks compatibility with the archived 2.8B reference environment and reuses that scored reference. Each timed trial starts with [cleared policy caches](SCALE-CACHE.md) and a resident model. To compare separate runs, use `python -B -S scripts/scale_compare.py results /path/to/rerun`. The comparison requires matching input identities, predictions and requests while permitting different clocks and raw likelihoods.

## Interpretation

The peak policies are deterministic. They require stable answers for each model and item, including across visits. The randomized guarantees require taskwise uniform orders and the specified limits on feedback. Public replay seeds reconstruct historical draws and offer no secrecy. Hardware measurements cover one device on a shared desktop, with serialized questions and different batching assumptions from high-throughput serving.
