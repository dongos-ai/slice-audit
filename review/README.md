# How can two valid checks exceed the error budget?

Run from the repository root with Python 3.10 or newer. No models, dependencies or network access are needed.

~~~bash
python review/challenge.py
~~~

## Reviewer challenge

A reference gets 80 questions right. A candidate breaks three. A three-percentage-point tolerance permits only two errors, so the candidate must block. Shuffle the questions once and consider two possible shortcuts.

- Clear after 56 questions if all were correct.
- Clear after 73 questions if at most one was wrong.

Each shortcut alone falls back to a census. Before running the code, predict whether trying the second shortcut whenever the first fails keeps the chance of an erroneous clearance below 2.5%.

[The script](challenge.py) counts all 82,160 equally likely triples of error positions. The two early-clear events overlap. Their union clears the failing candidate on **3,200 paths**, about **3.895%**. An independent coin that selects just one rule before the draw stays within budget.

This is a counterexample to naïve reuse of fixed-look tests. Compare the actual [routed audit proof](../docs/PROFILE.md) and [scheduler](../src/race.py). Identify which pilot bits choose a task's branch, which enter its own likelihood, and why a third look is covered. For an operational review also ask who pays for scoring every item in the next model's reference.

## Owner exercise · A jointly calibrated two-look gate

Implement [owner.py](owner.py) independently. Choose both cutoffs before sampling. Let $k$, $m$, $t$ and $D$ denote `bad`, `first`, `second` and `den`. The inputs satisfy $1\le k\le n$, $1\le m<t<n$ and $D\ge2$.

For a fixed total of $F$ wrong answers, their positions are uniformly distributed among $n$ slots. The full decision blocks at $F\ge k$. Inspect the first $m$ items and, if needed, the first $t$ in the **same** order. At each look, count all errors seen so far. Clear if the count is at most that look's cutoff. Block if it reaches $k$. Unresolved cases after the second look use a full census. Charge the stopping position, including every item in the batch.

Return a pair of Python integers `(early_cut, late_cut)`. Each ranges from $-1$ through the smaller of the look position and $k-1$. A cutoff of $-1$ disables that clearance.

1. Require the probability of a false clearance to be at most $1/D$ for **every failing total**, even one with zero prior weight.
2. Minimize the expected count of scored items. The $n+1$ nonnegative integers in `weights` specify relative probabilities for totals $0,\ldots,n$ and sum to a positive number.
3. Break ties by smaller worst-case false-clear probability, then smaller early cutoff, then smaller late cutoff. Compare exactly.

~~~bash
python review/challenge.py --check
python review/challenge.py --check --seed 781
~~~

The judge enumerates all error strings and cutoff pairs for 70 small cases and checks three larger analytic cases. Explain how overlap enters the risk calculation, why the rule cannot falsely block, and how your method scales beyond enumeration.

Codex wrote the challenge and judge. The owner implementation is blank. A passing run does not establish authorship or independent review.
