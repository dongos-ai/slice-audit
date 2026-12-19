# Two-minute walkthrough

**0:00–0:25** Open [the replay](../index.html) on update 20. Have the reviewer choose a decision using the accuracy change alone. Then show how 667 repairs can coexist with 564 new errors. The 104 losses among 1,994 previously correct Korean examples cross the cutoff by four.

**0:25–0:55** Compare repeat 0 and repeat 3. Rewind to the initial screen. Point out that 42 actual Korean errors are already known. The audit deducts that count and the 128 inspected examples before testing a fresh random sample from the remainder. It never multiplies the targeted error rate by the population.

**0:55–1:25** Run `python demo.py` and show the probability of seven or fewer failures under the boundary case. The candidate that gained 0.46 percentage points passed incorrectly on repeat 3. A fixed risk budget permits this outcome. A release policy that cannot tolerate it can require a full census to clear, while retaining early blocks based on observed failures.

**1:25–2:00** Show [the figure](../results/figure.svg) and [actual inference timings](../results/timing_summary.json). The focused audit particularly helps when the screen can prove a violation. On healthy models the probe often adds work. Ask whether a realistic evaluation queue contains that many regressions and whether the old risk scores are already available.

## Five questions to defend

1. Why can you condition on a targeted prefix? Give a concrete failure mode if you resume targeting after looking at the random sample.
2. Why does the false-block bound divide by the number of groups while the false-clear bound does not? What changes if you repeatedly audition new candidates?
3. A single reference was used to fit the screen on development data. Which aspects of the main study do the four additional reference models probe? Which uncertainties do they share?
4. Why do 8,192 audits correspond to only 64 candidate updates? Rebuild the within-regime interval without treating random permutations as independent releases.
5. If cached prefix inference is ten times faster, should a product team cache it? Account for memory, one-time construction, which weights may change and the possibility that batching changes a predicted class.

## Independent exercise

Start with a pencil and two groups of 20 previously correct examples each. Work out the earliest possible deterministic pass as well as the earliest possible block. Write your own stopping rule for unequal groups that cannot disagree with a full census, then compare its mean calls with [the existing conservative variant](../src/gate.py) across all updates. Explain why observing zero errors on the panel is insufficient as proof. Keep the argument and your changes in a separate commit.

## Assistance and potential résumé wording

Codex authored the implementation, design, experiments, tests, documentation and analysis, and executed the local runs. The owner requested the project. This work does not claim independent owner implementation, model deployment, human annotation or collaboration with model providers.

After personally reproducing the experiments and defending the method, one possible line is

> Reproduced and analyzed an AI-assisted multilingual regression audit across 64 transformer updates. Using 42% fewer calls than a uniform sequential audit, it missed one of 5,376 failing trials. Evaluated the exact fallback and measured GPU latency at two batch sizes.

Before using this wording, run the replay, explain why the false release occurred, derive both risk allocations and trace the callback through an actual GPU batch. State your own work separately. If you implement the independent exercise, report its measured result in your own words.
