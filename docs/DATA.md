# Inputs and attribution

## What the offline checks use

| Source | Included records |
|---|---|
| [Allen Institute for AI · DataDecide](TRAJECTORIES.md#data-and-model-provenance) | The [checkpoint responses](../results/checkpoints/) and the `chain_inputs`, `decision_inputs`, `peak_inputs`, `ordering_inputs` and [shift_inputs](../results/shift_inputs/) directories contain aligned correctness bits, steps, task sizes, names and identity digests. The [smaller-model study](SHIFT.md) adds 208 histories. The [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) attribution covers these reductions and the tables built from them. |
| [Allen Institute for AI · ARC](ARC.md#sources-and-rights) | The ARC-derived labels, choice metadata and score records in `arc`, `arc-attempt`, `arc-chain`, `replica`, `scale` and retained diagnostics share the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) notice. The [size comparison](SCALE.md) scores the same questions on five smaller Pythia models. |
| [Amazon · MASSIVE](#multilingual-intent-classification) | Eight locales, intent labels, IDs, class predictions, margins and selected examples. See the [array layout](#public-panel-layout) and CC BY 4.0 credit below. |
| [Kensho · WILD](#transfer-and-sensitivity) | Aggregate model comparisons, including accuracy and token totals. [CSV](../results/transfer.csv) · [Summary](../results/transfer.json) |

No model checkpoints are bundled. To test whether eight Pythia files represented different numerical states, the [identity check](IDENTITY.md) records [one bias value per original revision](../results/identity/witness.json), together with offsets and tensor hashes. The check compares the same coordinate across all eight revisions.

## Multilingual intent classification

[Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) supplies multilingual intent labels. [FitzGerald et al.](https://arxiv.org/abs/2204.08582) describe the corpus and [MASSIVE's source project](https://github.com/alexa/massive) documents the upstream release. Copyright Amazon.com, Inc. or its affiliates. The dataset is based on [SLURP](https://aclanthology.org/2020.emnlp-main.588/) and is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve this attribution with the derived panel, labels and illustrative examples. Changes here select eight locales, remove cross-split duplicates and add derived classifications, scores and statistics. The original archive is not bundled.

[Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) is a pretrained sentence transformer from the sentence-transformers project, model-card license [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Model revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. The scripts retrieve safetensors and tokenizer files, check exact digests and disable remote model code. Local runs modify the last transformer block and add a classifier. No upstream or trained weights ship in the repository.

See [data.py](../src/data.py) for SHA-256 checks and exact URLs. Full retraining uses the original dataset archive and a fixed model snapshot. The offline experiment reads only [panel.npz](../results/panel.npz), loaded with pickle disabled.

## Public panel layout

All arrays share the same example axis. The source identity is the pair of locale and MASSIVE ID. Parallel translations share a source ID. This panel supports direct rescoring without a model endpoint.

| Array | Meaning |
|---|---|
| `language` | Integer index in en-US, de-DE, es-ES, fr-FR, hi-IN, ar-SA, ja-JP, ko-KR order |
| `uid` | Original utterance ID |
| `truth` | Intent index in [labels.json](../results/labels.json) |
| `reference` | Reference prediction |
| `risk` | Second-largest reference logit minus the largest. Values closer to zero are prioritized |
| `dev_risk` | Smoothed frequency of disagreement with previously correct labels in a locale and reference-margin bin, estimated from development updates |
| `candidates` | 64 rows of class IDs in [training.csv](../results/training.csv) order |

No production requests or private checkpoints were used. The labels have the limitations of an existing multilingual benchmark. Normalization removes literal duplicates across partitions. It cannot identify every paraphrase or rule out exposure in pretraining.

## Transfer and sensitivity

The separate [Kensho WILD response matrix](https://huggingface.co/datasets/kensho/WILD) is labeled Apache 2.0 by its publisher. See the [WILD paper](https://arxiv.org/abs/2604.01418), [selection plan](TRANSFER.md) and [extraction script](../scripts/transfer.py). WILD supplies recorded correctness bits and token counts. No prompts, generated text or source parquet files ship here. The upstream benchmarks retain their own terms. Model identifiers in this experiment denote third-party records and imply no endorsement.

[parents.npz](../results/parents.npz) contains four additional reference class vectors, their negative logit margins, and the corresponding 64-update class matrices. They use the same row order, labels, IDs and attribution as the main panel. The independent reference seeds and analysis design appear in [FOLLOWUP.md](FOLLOWUP.md).
