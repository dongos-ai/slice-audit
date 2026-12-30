# Slice Audit

**Can we catch regressions in one language without rerunning every test?**

Of 64 real multilingual transformer updates, 15 raised overall accuracy while breaking more than 5% of previously correct requests in at least one locale. Targeting low-margin examples before random sampling used **42% fewer candidate calls** than uniform sequential testing under the same error budget. It missed **one of 5,376** audits of failing updates. Uniform missed none on this panel. Passing updates were more expensive to audit with the screen.

Open [the interactive replay](index.html) locally or run `python demo.py` with Python 3.10+ and no dependencies. Switch between two samples of update 20 to see the missed regression. Use `python replay.py` with NumPy 2.2.6 to regenerate the main comparison from the included predictions.

![Average model calls in each of the eight update regimes](results/figure.svg)

[Research report](docs/REPORT.md) · [The missed regression](docs/FAILURE.md) · [Mathematical argument](docs/METHOD.md) · [Verification](docs/VERIFICATION.md) · [Two-minute walkthrough](docs/WALKTHROUGH.md)

## Why it works

Count the failures found by a targeted inspection. If a locale has already crossed its blocking count, stop. Otherwise, draw a fresh uniform sample from the remaining rows and test only the outstanding count. The biased screen never supplies a population rate. The upper bound on each direction of decision error is 2.5% **for one fixed model on this finite suite** under fresh audit randomization. The method cannot establish safety on future requests or across repeated release attempts.

- [Exact integer tests](src/bounds.py) and [the audit callback](src/gate.py) separate selection from inference. A [path counter](scripts/check_risk.py) verifies 155 boundary conditions on the recorded panel.
- The [more conservative option](results/witness.json) clears only after checking all eligible rows. It caught all violations and saved 56.2% of calls versus a census in this workload through early deterministic blocks.
- [Four additional reference fits](results/parents.csv) contributed 256 new updates. All four reproduced a cost reduction. Both statistical policies made errors in the follow-up.
- [GPU timing](results/timing_summary.json) includes selection, tokenization and inference at two batch sizes. [Transfer to published language model results](docs/REPORT.md#transfer-to-published-language-model-outputs) includes the cost of the prior scores.
- [Audit your own predictions](docs/USAGE.md) with CSV or a callback. The default CSV policy requires a complete census to pass.

## Reproduce

### Portable, offline replay

Use `python verify.py` for a standard-library cross-check of the archived records. For a fresh replay, run the following from the repository root in a Python 3.12 environment with `numpy==2.2.6`.

```bash
python -m unittest discover -s tests -v
python replay.py
```

This rebuilds `rerun/summary.json` and the detailed audit logs from [the primary panel](results/panel.npz). With Bash, `OFFLINE=1 bash reproduce.sh` also reruns the four additional panels, verifies the risk calculations, rebuilds the figure and viewer, and compares the results with the archive. No model loading, network or GPU use in these paths.

### Retrain and validate

The full lock targets Linux x86-64 with CPython 3.12. The recorded machine used Ubuntu 24.04 under WSL2 and an RTX 5070 Ti. With uv and a compatible driver, run

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.txt
source .venv/bin/activate
bash reproduce.sh
```

The script verifies inputs, trains the development and test candidates, replays all five reference panels, runs the separate WILD transfer test and compares arrays, decisions, losses and logs. Allow space for PyTorch and CUDA packages, about 630 MB of inputs and local weights. The largest measured training allocation was 6.42 GB on the GPU. CPU training is possible in code but unbenchmarked and may produce different arrays. The exact comparison intentionally fails on numerical drift.

Set `RUN_BENCHMARK=1` on the full command to also retime on-demand inference. Set `SLICE_CACHE` or `SLICE_OUT` for separate download and output directories. The default is `cache/` and `rerun/`. The full run fetches public inputs directly and requires no API keys. [Inputs, licenses and array layout](docs/DATA.md) · [Primary protocol](docs/PROTOCOL.md) · [Transfer design](docs/TRANSFER.md) · [Follow-up design](docs/FOLLOWUP.md)

Amazon MASSIVE 1.1 examples and derived labels are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study ran locally. The [walkthrough](docs/WALKTHROUGH.md#scope-and-résumé-wording) lists the checks to reproduce before reporting these results.
