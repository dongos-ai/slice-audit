"""Run the offline Slice Audit evidence checks from a clean standard-library Python."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
CHECKS = (
    ("verify_censored.py", "Order costs and diagnostic guarantees with incomplete logs"),
    ("scripts/acquisition_price.py", "Sharp cost to identify all fixed-order bills"),
    ("scripts/learn_certificate.py", "Selective prefix purchases and exact historical optimum"),
    ("scripts/insertion_floor.py", "Necessary evidence for the winner and disjoint rivals"),
    ("scripts/batch_certificate.py", "Exact winner certificates after partial batch purchases"),
    ("verify_shift.py", "Order transfer to seven sizes and the net cost of evidence"),
    ("scripts/five_bits.py", "Coverage disclosure"),
    ("scripts/eleven_bits.py", "Two other finite counterexamples"),
    ("scripts/decision_miss.py", "Fresh false clearance and cache recovery"),
    ("scripts/drift.py", "Cumulative losses under correct local verdicts"),
    ("verify_peaks.py", "Protect each task peak and check minimum certificates"),
    ("verify_order.py", "Price the first blocker, prefix order and batch sizes"),
    ("verify_ordering.py", "Frozen task order on further mixtures and every hindsight price"),
    ("verify_residency.py", "Model switches versus reloads at each capacity"),
    ("scripts/record_prices.py", "Minimum one-visit purchases and switch costs"),
    ("verify_decisions.py", "Incumbent and forced controls"),
    ("verify_restarts.py", "Disclosure schedules"),
    ("verify_coverage.py", "Planned group coverage"),
    ("scripts/least_bound.py", "Exact price and a five-item conditional check"),
    ("verify_least.py", "Group exchanges and the five-bit report"),
    ("scripts/anchor_price.py", "Exact union prices for repeated prefixes"),
    ("scripts/anchor_floor.py", "Rank bounds with unrestricted minimum counts"),
    ("scripts/anchor_exception.py", "Variable minimum and optimal three-prefix exception"),
    ("scripts/anchor_menu.py", "Integer union bound and variable-minimum price"),
    ("verify_anchor.py", "Anchoring on each incumbent's first order"),
    ("scripts/anchor_cross.py", "Paid scores at matched stopping depths"),
    ("scripts/anchor_uses.py", "Incumbent reuse on the census path"),
    ("verify_chains.py", "Fixed chains"),
    ("scripts/pair_sensitivity.py", "Alternative pairings of fixed-chain draws"),
    ("verify_trajectories.py", "Fully scored references"),
    ("verify_weights.py", "Weight identity evidence"),
    ("verify_arc.py", "Measured GPU workload"),
    ("verify_scale.py", "Smaller replacement candidates"),
    ("verify.py", "Original multilingual study"),
    ("review/challenge.py", "Constructed failure"),
)


# Guard against accidentally omitting a complete design record from a release.
# This local inventory is neither a signature nor an independent timestamp.
DESIGNS = {
    "SHIFT.sha256": "b773ec9aa92fe6f0e0912a002a0721a8596dd6d6c4d96376af39d7544bf6f9c2",
    "BATCHES.sha256": "6dc441294bd3222b23fed69b92cd712a469403b6d5b67460ef7ebd3c6031e25e",
    "ACQUISITION.sha256": "e1f53c97ee99c8060f2b1d90ab489527300f84806f63f4f799b4fca583c685c5",
    "CENSORED.sha256": "e132d61811e866e0d4517e7d072c5128829b4a0add0a5737784f4c4fc923ae1a",
    "FITTED-ORDER.sha256": "9e0a01201d22811521d864ae753781bab04c3c4d0255dcecf1872fcdfa0e8db0",
    "ORDERING.sha256": "3e2c9815e2a17443b7ab086b873c5cf8f521e11919a723c9e35f52af50281a5c",
    "PRICE-OF-ORDER.sha256": "1b7d17535f626e4519eca7c583f6a4c99c7e0823f32fed19d67f26685249fbcf",
    "RESIDENCY.sha256": "ee18d0fc4a95c38ef35ec236567185ccb39996116b28de8f58179b0ef3d1570d",
    "RECORD.sha256": "65a059c18a9a9cd41cde7fb998827ac8b19ad1cd7d4f07f9b7d0d9c0c00d1856",
    "PEAKS.sha256": "bee7924b841c954eda7a58ea627108221263ea0a8dd520fecc417730d775d7bb",
    "ANCHOR.sha256": "575c4b1322ef922183bd6c6bdfbd57a9c058c38b8a4d2feb983ed633cdd9649d",
    "SCALE-CACHE.sha256": "6dccca54e44162e68cd7f115681baaa757d32d052724167c4ad2ce95b891ee1c",
    "SCALE.sha256": "a49604a7729003a0d1c5c9229df603452c6811352eb54d5d6229f38940c1e15f",
    "ARC-RESTART.sha256": "10b2194b32b8e77a6793044be4ae0afa6ea491d227f3d4b06426d19ab4185dbe",
    "ARC-CHAIN.sha256": "8d7b31520215312c5a34f0051c3a91eae1623095cfadc5cda5976ca5f9ea126b",
    "CHAINS.sha256": "0eaa77c9d9e3d1bea69cbc816462faf7df60dbb30808940d1a445b63cdd4887f",
    "CHECKPOINTS.sha256": "c24f96f31e2db72ed2f8b7b279e40da892ef7e62a071040323458462e77a6f78",
    "CORRECTED.sha256": "6c618b6b2ec8172c390eab95dd1577354b9d4747d031d829adad6205d81b5774",
    "COVERAGE.sha256": "76d086673346b575b67559718a66824e6b5a7d46b32e5aad17c7a10aa619c76f",
    "DECISIONS.sha256": "b809b983d77a2a128dc04be80a82f1751400eb0be6965935ba8cf20967d25236",
    "FOLLOWUP.sha256": "504e8804b669dd260d4eded3754f1241b683fb9666a1ba0624356456d1904c90",
    "LEAST.sha256": "1878d933dbf08f555b6c9d8430be7fb45ca269a6017f7630d21bb97bc4567321",
    "PROTOCOL.sha256": "ec17ce01a51692c3ec579c35720ac62c1a916201e287809c4e12d13057501eb2",
    "RESTARTS.sha256": "cc385d837c8e46157350e579cf70d116019963a8bbe2a9db3506e40eeb706a43",
    "TRANSFER.sha256": "2bf906ddc8a1c8f27b7704d0aaeb36d54a7d7f7441e51a78ccb835c90835b4dd",
    "WEIGHTS.sha256": "534261dc843cd103b63b36be809523cb83b4d3d552033561b242bf06230c1f43",
}


def locks():
    count = 0
    found = {p.name: p for p in (ROOT / "docs").glob("*.sha256")}
    if found.keys() != DESIGNS.keys():
        raise ValueError(
            f"design record inventory changed: {sorted(found.keys() ^ DESIGNS.keys())}"
        )
    for name, digest in DESIGNS.items():
        lock = found[name]
        if sha256(lock.read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed design record {name}")
        lines = lock.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise ValueError(f"empty design record {lock.name}")
        for line in lines:
            digest, target = line.split(maxsplit=1)
            p = (ROOT / target).resolve()
            if not p.is_relative_to(ROOT) or sha256(p.read_bytes()).hexdigest() != digest:
                raise ValueError(f"changed design input {target}")
            count += 1
    if not count:
        raise ValueError("missing design records")
    return count


EXACT_FIRST = (
    "verify_trajectories.py",
    "verify_coverage.py",
    "verify_restarts.py",
    "verify_anchor.py",
    "verify_least.py",
    "verify_chains.py",
    "verify_decisions.py",
    "verify_order.py",
    "verify_peaks.py",
    "verify_arc.py",
    "verify_scale.py",
)


def run_one(filename, exact):
    cmd = [sys.executable, "-B", "-S", "-X", "utf8", filename]
    if exact and filename in EXACT_FIRST:
        cmd.append("--exact")
    start = perf_counter()
    result = subprocess.run(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8"
    )
    return result, perf_counter() - start


def checked_results(jobs, exact):
    """Schedule expensive replays early. Print receipts in a stable order."""
    names = [filename for filename, _ in CHECKS]
    if len(names) != len(set(names)) or not names:
        raise ValueError("expected distinct checks")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if jobs == 1:
        for filename, label in CHECKS:
            yield filename, label, run_one(filename, exact)
        return
    priority = [name for name in EXACT_FIRST if exact and name in names]
    priority.extend(name for name in names if name not in priority)
    pool = ThreadPoolExecutor(max_workers=min(jobs, len(names)))
    try:
        tasks = {name: pool.submit(run_one, name, exact) for name in priority}
        for filename, label in CHECKS:
            yield filename, label, tasks[filename].result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verbose", action="store_true", help="show each study's individual receipt")
    p.add_argument(
        "--exact",
        action="store_true",
        help="also regenerate the samples, stopping decisions and purchases for all seeded replays",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="maximum simultaneous offline checks (default 1). Each runs in its own process.",
    )
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive")
    print(f"Matched {locks()} entries in the local design records.", flush=True)
    failures = []
    for filename, label, (result, elapsed) in checked_results(args.jobs, args.exact):
        if result.returncode:
            failures.append(filename)
        flag = "FAIL" if result.returncode else "ok"
        print(f"{flag:4}  {elapsed:6.2f}s  {label}  ({filename})", flush=True)
        if result.returncode or args.verbose:
            print(result.stdout.rstrip(), flush=True)
    if failures:
        raise SystemExit("Checks failed in " + ", ".join(failures))
    print(f"All {len(CHECKS)} offline checks passed.")
    print(
        "These checks start from archived evidence. See docs/VERIFICATION-V2.md for source and inference replay."
    )


if __name__ == "__main__":
    main()
