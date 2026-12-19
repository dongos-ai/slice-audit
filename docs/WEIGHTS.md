# Checkpoint identity amendment

On 19 December 2026 the first two local Pythia censuses gave exactly the same answers and margins on all 3,548 ARC questions. The [original source lock](artifacts.json) explains this result. The monolithic safetensors objects for step100000, step120000 and step140000 share the complete SHA-256 digest **ab496f1c3fd79e3c749a9d5414136a2c8e4224f94eecb261970315cdb0f813fe** despite different revision identifiers. A checksum verified transport integrity but missed a duplicate across commits.

This issue has been reported independently in [the model repository](https://huggingface.co/EleutherAI/pythia-2.8b/discussions/8) and [EleutherAI issue 205](https://github.com/EleutherAI/pythia/issues/205). A different file digest can be caused by metadata or buffers alone. It is necessary to check the parameters actually used for inference.

## Resolution recorded before scoring the corrected panel

Keep the exact eight revisions, fixed ARC tasks, risk limits, policies, inference settings and evaluation order in [the design](CHECKPOINTS.md). For **all eight revisions**, verify the original PyTorch weight file from the same EleutherAI model and commit using the [supplementary source lock](weights.json). Use the learned tensors from those originals as the consistent source for the primary result. Require distinct, correctly shaped learned weights, with a digest over names, dimensions, data type and values. Compare all learned parameters with the corresponding monolithic export and publish the comparison. A change of file container is not proof that the tensors differ. Refuse to count a duplicated learned state as an adjacent training step. Do not select checkpoints based on benchmark performance.

Read only the pinned original files with the restricted weights-only loader on CPU. No repository code or arbitrary checkpoint fallback is needed. Materialize the exact half-precision parameters in a local safetensors file, verify it, and stream those bytes in the evaluation process. Do not ship weights. Detach the first two duplicate observations from the analysis. Keep them as an input-integrity diagnostic. Public step names record the publisher's revision assignments. They cannot independently certify training history.

This is a post-discovery amendment. The DataDecide experiments use the separate AI2 archives and are unaffected. Both sources may share ARC items.
