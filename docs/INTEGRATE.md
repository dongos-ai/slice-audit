# A bounded release check

Choose the release rule first. To limit a decline from **any accepted model**, start with [task peaks](#protect-every-earlier-peak). To compare against **one reference**, pick a randomized interface below and follow its feedback rules.

Install the local distribution `sliceaudit-local` from the checkout. Its import name is `sliceaudit`. These commands use Bash. On Windows substitute `.venv\Scripts\python.exe` for `.venv/bin/python` throughout.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.2.6 .
.venv/bin/python examples/peaks.py
.venv/bin/python examples/release.py
.venv/bin/python examples/chain.py
.venv/bin/python examples/incumbent.py
.venv/bin/python examples/coverage.py
.venv/bin/python examples/least.py
.venv/bin/python examples/receipt.py
.venv/bin/python examples/task_order.py
.venv/bin/python examples/record_session.py
.venv/bin/python examples/censored_order.py
.venv/bin/python examples/learn_order.py
```

The first four examples use stored answers from the checkout. The rest use constructed cases. The wheel includes the library only. All examples run with NumPy on CPU. To request real model likelihoods, see the [harness adapter](../src/harness.py) and [inference environment](WINDOWS.md).

## Select a callback contract

| Interface | What the scorer returns | What happens next |
|---|---|---|
| [audit_peaks](../src/peak.py) | One aligned Boolean NumPy vector per requested model. **True means correct.** | Exact verdicts against each task’s best accepted count. A scoring failure aborts. |
| [RecordSession.offer](../src/record_session.py) | Same aligned **correctness** array. | One Record decision at a time. Resume from a [completed snapshot](#resume-record-between-offers). |
| [learn_batches and learn_order](#pay-for-missing-answers-only-when-they-matter) | Aligned **correctness** for `(run_index, model, ids)`. | Buy missing prefixes to certify the cheapest historical order and bill. |
| [AuditPlan.run](../src/session.py) | Mapping from item ID to Python Boolean. **True means candidate error.** The plan starts with known reference correctness. | Reports one decision, including an explicit unresolved outcome for handled timeouts or invalid replies. |
| [audit_pair](../src/difference.py) | Boolean NumPy array of shape `(2, len(ids))`. **True means correct**. The reference comes first. | Returns one verdict. Set `den` to the risk denominator for this comparison. Missing answers abort. |
| [audit_chain](../src/chain.py) | Aligned Boolean NumPy array. **True means correct** for the requested model. | Always moves to the next pair, even after a rejection. Missing answers abort. |
| [audit_offers and audit_phases](../src/incumbent.py) | Same aligned **correctness** array for the requested model. | Only a pass changes the incumbent. A rejected offer leaves the reference cache intact. Missing answers abort. |
| [audit_coverage](../src/coverage.py) | Same aligned **correctness** array. | Promote on a pass. Disclose complete planned group sequences after each verdict. |
| [audit_least](../src/least.py) | Same aligned **correctness** array. | Promote on a pass. Disclose just a least-represented group per task for a fixed planned window. |

The optional `LiveChoices` adapter returns **error** bits. For a correctness callback use `return ~readers[model](ids)` with one fresh reader per model per audit. Passing its raw array can silently reverse a decision.

## Protect every earlier peak

Import with `from sliceaudit.peak import audit_peaks` and call `audit_peaks(sizes, initial, offers, choose, score, policy="lazy")`. The initial model is accepted. With `N` items and a best accepted score of `P` correct on a task, the challenger needs at least `max(0, P - 3*N//100)` hits. A tie passes. Every task must pass. Different models can hold the records, and a rejected model sets none.

- Supply positive task sizes in suite order, a nonempty initial name and a positive offer count. `choose(incumbent, decisions)` returns a new, distinct name. The incumbent is the latest approval. The tuple contains earlier `"ship"` and `"block"` votes.
- `score(name, ids)` receives consecutive global zero-based IDs on one task. Return a Boolean NumPy array of the same shape in request order. Each model’s answers must stay fixed across batches and visits. `batch` defaults to 64 and accepts 1 through 64. `task_order` defaults to shortest task first, ties by index. To override it, supply a permutation of task indices.
- The result is a tuple of frozen `PeakOffer` records. Inspect `decision`, `challenger`, `next_incumbent` and `failed_task` (first failing index or `None`). `paid` is incremental and includes initialization on offer one. `depths` holds cumulative prefix lengths by model in introduction order, then by task in suite order.

| `policy` | When the scorer can release the model |
|---|---|
| `"lazy"` (default) | Keep all accepted models available. A later vote may need more answers from any of them. |
| `"record"` | Release each model after one visit. On acceptance establish only the exact next passing count on each task. |
| `"terminal"` | Same as Record until the declared last offer. Skip final cleanup only if no further challenger can arrive. |
| `"commit"` | Finish scoring every accepted model. Pause cleared tasks while testing a challenger and discard unread tails on rejection. |
| `"eager"` | Finish each passing task immediately. End the offer at the first certified failure. |
| `"complete"` | Score every model on all tasks, even after failure. |

All six must match the census for every completion of the unseen answers. They use no random draws. Earlier logs may inform future choices if answers stay fixed. For a fair cost comparison, keep the same challengers, task order and batch size. A switch counts a change of model between consecutive scorer calls. The first load is free in the [hypothetical price comparison](RECORD-RESULTS.md). It gives no timing guarantee.

The [six-policy example](../examples/peaks.py) finds the first disagreement with local approvals on a real trajectory. [Follow the votes](../peaks.html) or [change the switch price](../peaks.html#visits). The [one-visit minimum](RECORD-PROOF.md) assumes a fixed item order, whole batches and the first failing task. The [offline certificate](PEAK-PROOF.md) can select individual answers in hindsight. Neither result predicts performance on new questions.

### Resume Record between offers

**Starting a fresh audit at the latest approval loses earlier peaks.** With 100 items, a model with 97 hits can replace one with 100. The next model still needs 97. Restarting at the latest model would let 94 through. Run [the restart example](../examples/record_session.py) to see both paths.

Import `from sliceaudit.record_session import RecordSession`. Create `session = RecordSession(sizes, initial, suite=suite_id, task_order=None, batch=64)` once. Give each model a stable, distinct name. Bind `suite_id` to the exact ordered tasks, items, labels and scoring procedure. These identities are supplied by the caller. Changing model answers between batches or retries, including through nondeterministic inference, invalidates the guarantee.

1. Call `row = session.offer(challenger, score)`. The first offer scores the initial model. Each later offer needs only its challenger. The frozen row has the same fields as a peak offer, with `depths` covering **only the challenger**. Its incremental `paid` includes initialization on offer one.
2. Save `session.to_bytes()` and the verdict together in one durable, atomic write **before** acting on it. Use one writer per history. After a failed write, resolve which version committed before continuing. Never continue two branches from the same snapshot.
3. Restore with `RecordSession.from_bytes(data, suite=suite_id)` using the expected external identity. Check `session.offers` against your last completed write. The state keeps the task configuration, incumbent, cumulative `paid`, exact `thresholds` in suite order and all used model names. Its size grows with tasks and model identities. Store purchase logs separately if you need replay.

A scoring exception leaves the last committed state intact, even during promotion cleanup. Log and charge failed or repeated submissions separately. The session counts only successful calls to `offer`. Only load bounded, trusted snapshots. The format, checksum and range checks catch corruption but cannot authenticate a writer, detect rollback or prove the recorded answers.

### Fit a fixed order for Record

Run `python examples/task_order.py` for a [three-task example](../examples/task_order.py) that needs no archive. Import `from sliceaudit.task_order import fit_order` and call `plan = fit_order(sizes, trajectories, batch=64)`. Supply 1–16 tasks and a nonempty iterable of complete historical NumPy Boolean matrices. Each matrix has at least two rows and `sum(sizes)` columns in the scorer’s global ID order. True means correct. Row zero is the initial model and each later row is the next offer. Each matrix starts a new history.

The frozen `OrderPlan` contains the [minimum-cost training order](ORDERING-PROOF.md) and a static ranking by failures per answer in `plan.order` and `plan.greedy`. Their pooled training bills are `total` and `greedy_total`. Both include `base`, the cost of initialization and all promotions including cleanup. `trajectories` and `offers` count the histories and challengers supplied.

Freeze the order before scoring new offers. Call `audit_peaks(sizes, initial, offers, choose, score, policy="record", task_order=plan.order, batch=64)` with the same task sizes, item order and batch used for fitting. Keep the original column order. Only the visit sequence changes. The first reported failure can change, so compare costs on the same challengers. The training optimum gives no guarantee on a new stream.

### Fit from logs with missing answers

Record stops at the first failed task. A zero depth on a later task can mean it was skipped. To price a different order without buying those answers, import `from sliceaudit.censored_order import CensoredOrder` and create `fit = CensoredOrder(sizes, logging_order, batch=64)`. Supply 1–16 tasks and the permutation actually used for logging.

After each successful `row = session.offer(challenger, score)`, call `fit.add(row, session.thresholds)`. Include rejections. Keep the frozen `RecordOffer` and **post-offer** thresholds together in your log. On a rejection the thresholds stay unchanged. A final session snapshot alone lacks the earlier depths and thresholds.

Pool whole histories in sequence using one suite, item order, logging order and batch size. The first offer of each history must include its initialization charge. Use distinct model identities within each history. The [fitter](../src/censored_order.py) assumes trusted logs, fixed proposals and no constraints linking unseen answers across tasks or models.

- `fit.price(order)` returns `(lower, upper, possible_changes)`. Both limits are attainable pooled answer counts, including initialization and every promotion’s cleanup. The last number counts rejections that could name a different first failure. It can occur on a different completion from the highest bill.
- `fit.fit()` minimizes the upper bill. `fit.fit(preserve=True)` also requires the same first failure on **every** completion. Both return the lexicographically first minimizing tuple of task indices.

Run [the three-task example](../examples/censored_order.py) with `python examples/censored_order.py`. Each task has one question. The first challenger fails A, so its B and C answers are unavailable. The next three pass A and B and fail C.

| Policy | Order | Total answers | Possible changes to first failure |
|---|---|---:|---:|
| Logged | A B C | 13 | 0 |
| Minimum worst cost | C A B | 7–8 | 1 |
| Preserve every first failure | A C B | 10 | 0 |

Checking C first saves two answers on each of the last three offers. On the first offer, C could fail immediately or pass and require checking A. Freeze the chosen order before using it on new challengers. The [bounds](CENSORED-PROOF.md) apply only to the recorded offers.

### Pay for missing answers only when they matter

An existing log can support three different questions. Keep a list of complete histories. Each history is the sequence of `(row, session.thresholds)` pairs captured immediately after each offer, as above. Use the same item IDs, task order and batch size as the original logger.

| Desired result on those histories | Code | New answers |
|---|---|---|
| Cheapest order in the worst case | `CensoredOrder.fit()` | None |
| Exact cheapest order and bill | [learn_batches](../src/batch_order.py) or [learn_order](../src/learn_order.py) | Selected prefixes on skipped tasks |
| Prices for every order | [acquire](../src/acquisition.py) | Every skipped positive-hurdle task through its vote |

For up to eight tasks, give either learner a **three-argument** callback `score(run_index, model, ids)`. Look up the model within that zero-based history and return a Boolean NumPy correctness vector in the supplied ID order. Keep rejected models available. A request may continue a partial prefix after visiting other models.

Import `learn_batches` from `sliceaudit.batch_order`. Call `plan = learn_batches(sizes, logging_order, histories, score, batch=64)`.

- **Recheck after each batch.** With `priority="width"`, divide each eligible offer’s price range by the number of unread answers on its first unresolved task. Buy the next batch where that ratio is largest. Set `priority="chronological"` to take the earliest eligible rejection. The default `reconsider="batch"` reranks after each call. Set `reconsider="vote"` to finish that one task before reranking. In both modes `rounds` counts calls, including a short final batch.
- **Recheck after a complete sweep.** Import `learn_order` from `sliceaudit.learn_order` and pass the same five inputs. It finishes checking the proposed order on every rejection before reranking. Its `rounds` is a tuple of records `(order, prior_lower_bound, bill, new_answers)`.

Both return the lexicographically first cheapest historical order in `plan.order`. Its `plan.total` includes initialization and promotion cleanup. The additional purchases in `plan.extra` can differ. Neither search guarantees the fewest purchases. Each call starts from the original logs. Keep a separate ledger for retries and any reuse between searches.

**To price every order**, import `acquire` from `sliceaudit.acquisition`. For each offer call `acquire(sizes, logging_order, row, thresholds, batch=64)` for sharp extra-answer bounds `best` and `worst`. Pass `score=score_for_run`, a **two-argument** callback accepting `(model, ids)`, to obtain `actual` and evaluate `price(order)`. Sum across offers. This interface supports up to 16 tasks.

Try `python examples/learn_order.py`. The [first example](../examples/learn_order.py) learns the cheapest bill after asking only about C. Pricing every order also requires B. The [second example](ACQUISITION-PROOF.md#a-32-fold-gap-in-the-stated-search) shows why one batch can settle the order even while the task's own verdict remains open.

## Private draws and archive replay

For randomized audits, keep full records with the trusted auditor. Deliver only permitted reports to model selection on a fixed schedule. Hide timing, failures, scorer logs and process state. The Python callbacks do not enforce isolation. Abort on scoring failure.

The chain and incumbent records expose `.paid` for purchases. Their nested `.audit.calls` counts paired questions, including reference cache hits. A standalone `audit_pair` returns the audit directly and asks for both answers per question. Batches here apply **per active task**. With reference prefetch a callback can receive several rounds at once.

**For a new randomized audit, omit the seed arguments.** Freeze the ordered suite and the scoring rule first. Each model must have fixed answers once chosen. For a shared `audit_chain`, fix every model and pair before the first draw. `AuditPlan.run` and `audit_pair` default to `seed=None`. The chain and incumbent interfaces default to `seeds=None`.

The auditor uses a [Fisher–Yates shuffle](../src/difference.py) with a fresh `secrets.randbelow(j + 1)` at each swap. Paired audits shuffle each task separately. `AuditPlan` shuffles priorities across the suite and sorts the rows of each task or stratum by those priorities. Under independent uniform bounded draws, the relative orders on disjoint sets are independent and uniform. A shared order stays fixed for its declared chain or phase.

**For a randomized archive replay**, an explicit integer seed selects the deterministic NumPy stream. Supply one seed per edge or offer for fresh orders, one for a shared or limited run, or one per phase for `audit_phases`. For `audit_coverage` and `audit_least`, use `(shared, fresh_0, ..., fresh_E_minus_1)` for $E$ offers. The latter uses the per-offer seeds only to select initial ties or new markers. Use distinct seeds within each list. The archived timings and counts describe those seeded runs. A public seed cannot protect a comparison if a model can be tailored to its order.

## Connect another scorer

```python
from sliceaudit.session import AuditPlan

def check(tasks, correct, evaluate):
    plan = AuditPlan(tasks, correct, pct=3, attempts=4, method="routed")
    result = plan.run(evaluate, max_items=10000)
    if result.decision != "unresolved":
        plan.replay(result)
    return result.decision
```

Use an ordered mapping of group names to sizes. Concatenate items in that order. Supply one Boolean reference-correct bit per item. The scorer receives a tuple of **global integer row IDs** and returns a mapping from exactly those IDs to Boolean **candidate error** bits. No duplicate or missing IDs, default answers or changes in model behavior with batching. The optional absolute monotonic deadline is checked before and after each batch. Configure the transport timeout separately. All submitted work counts even when a batch times out. Budget exhaustion, malformed identities and transport timeouts return `unresolved`. Unexpected programming failures propagate. Neither case authorizes a release.

Convert an SDK-specific timeout to the built-in `TimeoutError` inside the callback if it should return `unresolved`. A report of unresolved must never become a pass by default.

Keep the complete [reply](../src/session.py) with the auditor. A private draw has `reply.seed is None` and `reply.priorities` contains eight bytes per suite item, including the ranks of **unqueried items**. The transcript contains requested IDs and returned error bits. On a completed check, `plan.replay(reply)` uses the same plan, stored replies and priorities without drawing again or calling the model. A seeded reply instead carries its seed and empty priority bytes. An unresolved attempt cannot be replayed as a completed decision.

For the paired interfaces, ordinary offer records alone cannot reconstruct a private order. A private chain has `record.seed is None`. For a record of actual purchases, the trusted scorer can log the model, ordered IDs and answers. Keep those logs isolated. Never reroll a failed audit to manufacture clearance.

The `AuditPlan` default denominator is 40 for one fixed candidate. Setting `attempts=4` spends at most 1/160 per direction on each of four checks. The caller must enforce the limit and count abandoned attempts. The guarantee follows by a union bound with fresh randomization each time. A campaign requires separately tracked budgets. There is no guarantee on future traffic, a corrupted baseline, an order-sensitive scorer or labels selected after inspecting the candidate. This API makes no release action. See the [proof](PROFILE.md) and [frozen comparison](CHECKPOINTS.md).

### A receipt for a private minimum-group run

A log of purchased IDs misses something important. A task can stop at 64 questions while its public report still depends on the first 256 positions. The missing 192 items may determine which group wins. `audit_least(..., record=True)` retains the first **full** permutation, partitions, depth, exchange mode, all reports, ordered paid responses and offer records. It returns a [LeastReceipt](../src/receipt.py) only on a completed private run. The ordinary return value is available as `receipt.offers`. Seeded archive mode rejects this option.

Run [the four-offer example](../examples/receipt.py) with `python examples/receipt.py`. It scores a constructed adaptive sequence and then replays purchases without a model. The auditor can call `receipt.replay()` or pass `receipt.to_bytes()` to `LeastReceipt.from_bytes` on a second trusted instance. Loading verifies the canonical JSON, each permutation and mark, every cache miss in callback order and the resulting promotions. Replay reconstructs plans using the group queues and reuses the integer stopping engine. The independent archive verifiers remain separate.

Keep the entire object and its bytes private, including after a rejection. There is no automatic storage, encryption or authentication. Read only bounded files from a trusted source. A changed order that still produces the same valid reports and purchases may also pass. A replay establishes internal consistency. It cannot establish random sampling, faithful reporting of the choices, which weights were evaluated or isolation between scorer and chooser.

## Which group reports can the chooser see?

Use [audit_coverage](../src/coverage.py) for reports of **planned** group coverage. With one fixed partition per task, the auditor refreshes the group sequence on each offer and preserves the secret order inside each group. This permits a chooser to see the previous planned group labels and verdicts. A disclosed group could contain a single identifiable item. Do not export actual query logs, early stopping depths, costs, timing or within-group ranks.

Run `python examples/coverage.py` on a local install. The [constructed chooser](../examples/coverage.py) uses only the least represented group among the first 256 planned positions to select a model. The replay shows how that group's count can change on the next audit. See the [proof and limitations](COVERAGE-PROOF.md). If the designer needs the actual transcript, use a phase boundary instead.

## When only one group matters

For [the smaller report](LEAST-PROOF.md), pass `count` equally sized groups per task labeled `0` through `count - 1`. A leftover group labeled `count` is never reported. Use the fixed `depth` of the planned window. Hide all group counts. The first offer chooses uniformly among tied minima. Later offers swap the current and next group names throughout the planned order. The chooser learns one index per task after each verdict.

[Try the example](../examples/least.py). It uses that index to select a failing challenger. Keeping the entire order and publishing the same information can [break the guarantee](STRATA.md). Never disclose the planned word in this protocol.

### Keep a plan for a recurring incumbent

With `audit_least(..., anchor=True)` each exchange starts from the incumbent’s first marked plan, including its unused suffix. Rejection preserves that plan. Promotion installs the challenger’s plan. The default uses the preceding plan. Both modes report one group index per task. The [cost proof](ANCHOR-PROOF.md) fixes equal prefix lengths, so it cannot rank the policies under early stopping. See [the replay](../least.html#repeat), [results](ANCHOR-RESULTS.md) and [variable-minimum case](ANCHOR-MENU.md).

For private replay, `audit_least(..., record=True)` creates a [sensitive receipt](#a-receipt-for-a-private-minimum-group-run). The separate `audit_peaks(..., policy="record")` option controls model visits.

## Who sees a diagnostic?

Use fresh orders when challengers can adapt to each failure report. Within a phase, the only new audit feedback allowed to influence selection is the verdict history. Declare boundaries as completed offer counts before starting. At each boundary the optional `disclose` callback receives the finished phase’s `Offer` records. The auditor then asks `choose` for the next challenger before drawing new private orders. The surviving incumbent keeps its answers. The number of offers in the **entire run** sets the budget.

This two-item example closes the first phase after one offer. Model `b` loses a correct answer, so `a` stays. The second phase promotes `c` and then chooses `d` using the preceding verdict. Every comparison fits into one batch, making the checks independent of the private order.

~~~python
import numpy as np
from sliceaudit.incumbent import audit_phases

def choose(incumbent, verdicts):
    if len(verdicts) < 2:
        return ("b", "c")[len(verdicts)]
    return "d" if verdicts[-1] == "ship" else "e"

def score(model, ids):
    return np.array([True, model != "b"], dtype=bool)[ids]

closed = []
records = audit_phases(
    [2], "a", 3, choose, score, boundaries=(1,), disclose=closed.append
)
assert closed == [records[:1]]
assert [r.next_incumbent for r in records] == ["a", "c", "d"]
assert [r.paid for r in records] == [4, 2, 2]
~~~

The [archive example](../examples/incumbent.py) reports after every four offers. The trusted scorer may release completed logs at those boundaries. Keep the current phase’s IDs, stopping depths, costs, timing and scorer state hidden from model selection. The callbacks run in one process, so the integration must provide that isolation. See [the proof](RESTART-PROOF.md), [what leaks](STRATA.md) and [the local drift example](DECISION-RESULTS.md#what-if-the-benchmark-itself-moves).
