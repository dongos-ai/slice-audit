"""Compare deterministic SCALE evidence across two independently validated results roots.

Each run must satisfy its own reference environment. Timings, memory, hardware
and floating-point scores need not match between runs. Use verify_scale.py
--exact separately to reconstruct the statistical stopping paths.
"""

import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_scale as check
from verify_trajectories import require, unique_fields
from verify_weights import read, small_file, vector


def reference(root):
    """Compare the incumbent's actual answers, even when two errors score alike."""
    arc = root / "arc"
    meta = read(arc / "step143000.json")
    fields = {k: meta[k] for k in ("step", "split", "source", "fingerprint")}
    # The file digest includes floating-point margins. Compare the input
    # vectors in question order after validating each file against its digest.
    with check.arc.archive(arc / "step143000.npz", meta["answers_sha256"]) as z:
        for key in ("truth", "choices", "pred"):
            fields[key] = vector(z, key, "|u1", 1, sum(check.arc.SIZES))
    return fields


def load(root, size):
    with gzip.open(root / "scale" / f"{size}.json.gz", "rt", encoding="utf8") as f:
        return json.load(f, object_pairs_hook=unique_fields)


def candidate(size, old, new):
    """Compare two validated logs including batch boundaries and actual answer IDs."""
    for key in ("size", "revision", "identity", "state"):
        require(old[key] == new[key], f"{size} changed {key}")
    for key in ("lengths", "predictions"):
        for i, (a, b) in enumerate(zip(old[key], new[key], strict=True)):
            require(a == b, f"{size} changed {key} at question {i}")
    fields = sorted(check.TIMED - {"seconds", "peak_bytes", "peak_kib"})
    for i, (a, b) in enumerate(zip(old["runs"], new["runs"], strict=True)):
        for key in fields:
            require(a[key] == b[key], f"{size} changed {key} in trial {i}")


def compare(archive, rerun):
    archive, rerun = Path(archive), Path(rerun)
    require(not (archive / "scale").samefile(rerun / "scale"), "give two distinct SCALE folders")
    for root in (archive, rerun):
        # Check each lock, recompute length-normalized winners, and reconcile
        # its trial order, answers and charges before comparing the two runs.
        check.verify(root)
    old, new = reference(archive), reference(rerun)
    for key in old:
        require(old[key] == new[key], f"changed reference {key}")
    for size in check.SIZES:
        candidate(size, load(archive, size), load(rerun, size))
    require(
        small_file(archive / "scale" / "screens.csv") == small_file(rerun / "scale" / "screens.csv"),
        "changed screen records",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original results root with arc/ and scale/")
    parser.add_argument("rerun", type=Path, help="second results root with arc/ and scale/")
    args = parser.parse_args()
    compare(args.archive, args.rerun)
    print("Matched reference inputs, five state digests, normalized answers, 45 trials and 320 decisions.")
    print("Hardware, clocks, memory and raw floating-point likelihoods are run-specific.")


if __name__ == "__main__":
    main()
