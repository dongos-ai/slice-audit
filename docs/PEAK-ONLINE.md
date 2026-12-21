# How to stop a slow regression

Suppose three successive checkpoints get **34, 33, 32** questions right out of 34. A three-point tolerance permits one lost answer. Comparing each challenger with the latest release admits both updates. Comparing with the best accepted count admits 33 and blocks 32. The floor stays at 33.

Apply this rule separately to every task. Different models can hold different records. The initial model counts as accepted. A rejection leaves every record unchanged.

## Replay a recorded disagreement

After [installing the package](INTEGRATE.md), run the [example](../examples/peaks.py) from the checkout with the same interpreter.

```sh
python examples/peaks.py
```

It uses the Falcon-with-CC 750M seed 2 development run, selected for [known drift](DECISION-RESULTS.md). It checks the four original policies and both [one-visit variants](RECORD-PROOF.md) against a census, counts purchases and model switches, then shows the **first** local pass the peak rule blocks. Up to that offer both paths share an incumbent. Later comparisons can involve different models. The archived answers live outside the wheel.

## Integrate the scorer

```python
from sliceaudit.peak import audit_peaks

records = audit_peaks(sizes, initial, offers, choose, score, policy="lazy", batch=64)
```

- `sizes` lists task lengths in suite order. `initial` is a model name and `offers` is a positive count. Each `choose(incumbent, decisions)` returns a new distinct name. The incumbent is the latest promotion. The tuple of earlier decisions contains `"ship"` and `"block"`.
- `score(model, ids)` receives consecutive zero-based global item IDs on one task. Return an aligned Boolean NumPy vector with **True for correct**. Answers must be fixed across requests, batch sizes and histories. Keep older accepted models available. Scoring failures abort the audit.
- Tasks run shortest first, breaking ties by index. Override with a permutation in `task_order`. Batches contain up to `batch` items, from 1 to 64. Each record's `paid` counts new model-item pairs, including initial work on offer one. Its `depths` gives cumulative prefix lengths by model in introduction order and task in suite order.

## Decide without knowing the peak

On a task of size N, each model's final count lies between observed hits and N minus observed misses. Take the largest lower and largest upper counts among accepted models. Subtract `floor(3N/100)` from each to obtain bounds **[L, U] on the pass threshold**. Write **[a, b]** for the challenger's count bounds.

1. If a ≥ U, clear this task. If b < L, block the offer. Ship once every task clears.
2. If **a < L and b ≥ U**, buy the next challenger batch. Even knowing the exact threshold would leave this prefix undecided.
3. Otherwise refine the accepted model with greatest upper count, breaking ties by earliest acceptance. Here L < U, so a model attaining that upper count must have unread items.

Each read shortens a finite unseen tail. Both decisions hold under every completion of the remaining answers. Induction over offers therefore gives exactly the census path, even when the next proposal depends on earlier results.

## Why every prefix costs no more

Fix the same proposals, answers, task order and batch width. After **each completed offer**, the cumulative sets of purchased model-item pairs satisfy

**Lazy ⊆ Commit ⊆ Eager ⊆ Complete.**

- **Commit** knows every accepted model in full. It pauses a task on a certified pass, stops on the first failure and finishes all paused tails only on promotion. Every older model Lazy revisits was already paid for by Commit. Every challenger batch Lazy buys in step 2 is mandatory for Commit at the same prefix. Both reach the same first failing task, if any.
- **Eager** uses the same failure test and finishes every passing task immediately. It buys even the tails Commit can skip on a later failure. Both start with a complete initial model.
- **Complete** buys every answer, including tasks after failure.

Lazy can shift old work to a later offer. Individual incremental bills need not follow this ordering. A controller that changes its proposals in response to different work logs can also break the common-path comparison.

**A smaller bill can require more switches.** Take two models A and B, each correct then wrong on two items, with batch size one. The tolerance is zero. Lazy calls **A, B, A**. A now has one hit and B already has at least one, so B ships. Commit calls **A, A, B, B**, finishing B on promotion. Lazy pays three scores versus four but switches models twice versus once. With one resident model, reloads can dominate.

The guarantee concerns fixed answers on this suite. It gives no accuracy bound on new items or wall-time guarantee. See the [evaluation design](PEAKS.md) and the separate [offline minimum certificate](PEAK-PROOF.md), which can use knowledge of the entire answer table.
