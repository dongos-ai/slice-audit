# Three Pythia exports contain the final checkpoint's numerical weights

**Retraction.** The first ARC runs labeled 100k and 120k produced identical answers and margins on all 3,548 questions. We withdraw both as evidence about those training steps. The [discarded runs](../results/identity/discarded/) remain available for diagnosis. The source audit also rejects the 140k export.

The three published `model.safetensors` files share one SHA-256 digest despite having distinct commit IDs in the [original lock](artifacts.json). All three downloads passed their individual checksums. The error became visible when comparing checkpoints.

## What matched

For each pinned Pythia-2.8B revision, compare its export with the original `pytorch_model.bin` from the **same commit**. Count equal hashes of corresponding FP16 tensors, including learned biases and both untied embeddings. Regenerated attention masks and rotary buffers are listed separately in the [tensor records](../results/identity/).

| Export step | Matches its own original | Matches the 143k original |
| --- | ---: | ---: |
| 100k, 120k, 140k | 0 / 388 | 387 / 388 |
| 138k, 139k, 141k, 142k | 388 / 388 | 0 / 388 |
| 143k | 388 / 388 | 388 / 388 |

The sole tensor separating the three stale exports from 143k is `gpt_neox.layers.8.input_layernorm.bias`. Its 2,560 values occupy 5,120 bytes. The [100k export](../results/identity/step100000.json) represents all three identical files. The [143k export](../results/identity/step143000.json) matches its original on every tensor.

| Publisher export | Inclusive byte range | FP16 word at index 201 |
| --- | --- | --- |
| 100k | 5,288,218,706–5,288,223,825 | `0x0000` (+0.0) |
| 143k | 5,288,207,088–5,288,212,207 | `0x8000` (−0.0) |

Both the local check and the online check succeeded. The latter fetched **10 KiB of tensor payload** in two HTTP range responses. It required status 206, the exact content ranges and matching tensor hashes. Comparing all 2,560 little-endian words found one bit difference, the sign of zero at zero-based index 201. Combined with the other 387 hashes, this gives zero numerically different learned values across 2,775,208,960 parameters. This finding concerns the recorded weights. It cannot establish training history or guarantee identical computation on every input.

## Are the eight originals numerically distinct?

The same bias tensor answers this question. The first value at **index 0** has a different finite, nonzero numerical value in each original. In step order its half-precision words are `208a`, `2038`, `2006`, `200a`, `2001`, `1ff6`, `2002` and `1ffd`. A single unequal coordinate suffices to establish a difference between two arrays. An equal coordinate alone cannot establish equality. The complete tensor comparison above supplies the other half of the argument. The eight labels describe **five numerical states among the exports and eight among the originals**.

This coordinate was identified after inspecting the weights. The [witness](../results/identity/witness.json) records offsets and tensor hashes. The local check reads the original ZIP member at each position. The online check fetched eight complete 5,120-byte tensors from the pinned original files, verified all eight hashes and reproduced the witness using **40 KiB** of payload. Each small check relies on the tensor names and digests recorded during the full conversion.

## Correction and scope

The [amendment](WEIGHTS.md) followed discovery of the duplicate. It keeps all eight revisions and the [evaluation design](CHECKPOINTS.md). The [converter](../scripts/weights.py) verifies the [original files](weights.json), reads restricted PyTorch metadata on CPU, checks storage offsets and checksums, and writes the learned FP16 bytes to a separate local cache. It rereads every tensor and checks the [corrected identities](corrected.json). All eight originals have distinct learned-state hashes. The [scorer](../scripts/arc.py) records the source identity and answer archive digest. [Replay](../scripts/arc_report.py) checks both before comparing steps.

Prior reports appear in [the model discussion](https://huggingface.co/EleutherAI/pythia-2.8b/discussions/8) and [EleutherAI issue 205](https://github.com/EleutherAI/pythia/issues/205). We make no priority claim. These results apply to the pinned revisions. The separate DataDecide study reads AI2's archived evaluations.

## Reproduce the evidence

From the repository root, Python 3.10+ suffices for the following commands.

~~~bash
python -I -S verify_weights.py
python -I -S scripts/signed_zero.py --online
python -I -S scripts/numeric_witness.py --online
~~~

The first checks archived hashes and prints the full comparison matrix offline. The second checks the sign of zero against the publisher. The third checks the distinguishing coordinate. Substitute `--cache PATH` for `--online` to use cached files. Recomputing **all** hashes from the original model files requires the [inference environment](../requirements-harness.txt) and `python scripts/weights.py PATH`. The [synthetic tests](../tests/test_weights_stage.py) use NumPy and simulated range responses.
