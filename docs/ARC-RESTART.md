# Restart the timing rotation after a memory interruption

This is a local implementation note written after two complete rotations and a technical interruption in the third. The [original timing design](ARC-CHAIN.md) remains in effect. Keep all responses, seeds, thresholds, prefetch rules, loading charges, clock boundaries, workloads, trial order and analyses. Run **all nine trials again** with one corrected reader. Use this full rotation for the timing comparison. Keep the six earlier observations separate. Do not pool or select the faster observation.

## Failure record

On 20 December 2026 at 18:41 UTC, an external host monitor interrupted the first trial of rotation 2 during `safe_open` in the tensor header check. Reported remaining commit reached 71,213,056 bytes despite more than 14 GB of free physical RAM. The protective interruption produced no completed timing observation. The [earlier measurements, per-process memory observations and probe](../results/arc-attempt/) remain available. In particular, the earlier completed Fresh trial in rotation 0 also saw a small transient remaining commit of 137,916,416 bytes. Minimum readings concern the entire host and sample at intervals. They cannot isolate a process or guarantee that an intervening minimum was observed.

In a [small CPU-only experiment](../scripts/header_probe.py) on the same Windows machine, checking a single tensor shape in a 256 MiB zero fixture raised process private commitment by 268,967,936 bytes with the PyTorch reader. NumPy showed a similar increase. The [bounded parser](../src/streaming.py) showed no increase in this warmed counter at 32, 128 or 256 MiB. That does not imply zero allocation. This probe does not establish the sole cause of a transient system-wide observation.

## Change

Continue to hash the full file at every model change. Read a length and at most one million bytes of metadata, validate each dtype, shape and offset, and require an exact gap-free partition of that file. Check every learned parameter against the model before transfer. No whole-file mapping is needed for the member table. The full input hashes, scoring, deadlines, logging and answer checks stay fixed. The monitor remains outside the published timing code. It can end the attempt without granting a result.

The staged library corrections for private sampling and order replay have also been included before restarting. The recorded seeds still select the same NumPy streams. Verify all regenerated unprefetched and prefetched work against the [existing schedule](../results/arc-chain/work.csv) and compare the overlapping request transcripts with the earlier series. Fresh timings replace the interrupted series even if the timing conclusion changes.

For the [separate compact screen](SCALE.md), load checked FP32 source segments and cast to FP16 without a full-file map. The model is loaded and its values are independently checked before the timed region. No compact candidate has yet been scored in this study.
