# Run an audit on your own predictions

Run `python check_update.py my_predictions.csv --compare` from the repository with Python 3.12 and NumPy 2.2.6. This is a replay tool. Every prediction already exists in the CSV. The reported call count is how many candidate examples the policy requested, excluding optional full validation.

Use one row for every example in a fixed labeled suite. Example rows below are invented to illustrate the format.

```csv
id,group,label,reference,candidate,risk
001,fr,lights_up,lights_up,lights_down,0.91
002,fr,alarm,alarm,alarm,0.34
001,de,lights_up,lights_up,lights_up,0.50
002,de,alarm,music,alarm,0.21
```

- The pair of group and ID must be unique. Each example belongs to exactly one group. Each group must contain a reference-correct example. Label strings must use the same spelling in all three columns.
- Risk is a finite priority score known before candidate evaluation. Larger scores go first. A negative logit margin is one option. The example is too small for meaningful savings. A single error blocks groups of fewer than 20 eligible rows.
- The default method, `exact`, counts proved violations and requires a census for a pass. `--method focused` and `--method uniform` use the [statistical rules](METHOD.md). Choose fresh randomization after freezing the candidate. Replay an archived draw with `--seed`. Do not reroll to obtain a pass.
- `ship` means that this one compatibility check cleared. An automated deployment or product safety decision is outside its scope. `group` on the returned audit is a zero-based index into the sorted groups, or −1 when no single group blocked. A check's `bad` count is the **remaining** number of errors needed to block that group.

## Connect a local inference function

```python
import secrets
import numpy as np
from src.gate import audit, bucketize, witness_only

def check_model(group, reference, labels, scores, predict, exact=True):
    labels = np.asarray(labels)
    sets = bucketize(group, np.asarray(reference) == labels)

    def ask(indices):
        predicted = np.asarray(predict(indices))
        if predicted.shape != indices.shape:
            raise ValueError("one class required per row")
        return predicted != labels[indices]

    if exact:
        return witness_only(sets, scores, ask)
    return audit(sets, scores, ask, seed=secrets.randbits(64), detail=True)
```

Return one prediction for each requested index in exactly the supplied order. Keep labels, candidate function, tokenization, model version and grouping fixed. Do not let row order, batching, retries or previous calls affect correctness. A timeout or malformed response should abort the audit. Do not substitute a guess. When these conditions cannot be enforced, the statistical guarantee does not apply. See [the timed local service](../scripts/benchmark.py) for a complete implementation with a class consistency check.
