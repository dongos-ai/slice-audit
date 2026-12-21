"""Check exact correctness-vector overlap without excluding any SHIFT observation."""

from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations, islice, product
import json
from pathlib import Path
import re

from verify_decisions import panels
from verify_trajectories import N, ROOT, SUITE, require, unique_fields


DOCS = ROOT / "docs"
FOLDERS = {
    "artifacts": "checkpoints",
    "chains": "chain_inputs",
    "decisions": "decision_inputs",
    "peaks": "peak_inputs",
    "ordering": "ordering_inputs",
}
# Same fixed exclusion as verify_peaks.panel_runs. The ledger supplies the hash.
SINGLETON = ("dolma1.7-no-math-no-code", "1B", 4, 57500)
SINGLETON_SHA = "65b1866d99a587827b8e567ed7c6e7ba6a09bad621cb16f857732f451e3d8363"


def _schedules(plan):
    require(plan["suite"] == SUITE, "wrong SHIFT question identity")
    old, new, singletons = {}, {}, []
    for mix, members in plan["members"].items():
        for key, steps in members.items():
            match = re.fullmatch(r"([1-9][0-9]*M|1B)/(0|[1-9][0-9]*)", key)
            require(
                match
                and type(steps) is list
                and steps
                and all(type(x) is int and x >= 0 for x in steps)
                and steps == sorted(set(steps)),
                "invalid SHIFT member ledger",
            )
            size, seed = match.groups()
            positive = tuple(x for x in steps if x)
            if size in ("750M", "1B"):
                if len(positive) < 2:
                    singletons.append((mix, size, int(seed), *positive))
                    continue
                target = old
            else:
                require(int(size[:-1]) < 750 and len(positive) >= 2, "unexpected SHIFT run")
                target = new
            target[f"{mix}-{size}-{seed}"] = positive
    require(old and new and singletons == [SINGLETON], "unexpected history inventory")
    return old, new


def _prior(root, mixtures):
    """Reuse the strict NPZ and CSV reader, including C4 and irregular final steps."""
    seen = set()
    for source, directory in FOLDERS.items():
        manifest = json.loads(
            (DOCS / (source + ".json")).read_text(encoding="utf8"),
            object_pairs_hook=unique_fields,
        )
        mixes = []
        for name in manifest:
            if name.startswith("traces/"):
                match = re.fullmatch(r"traces/([a-z0-9.\-]+)\.tar\.gz", name)
                require(match and match[1] in mixtures and match[1] not in seen, "source identity")
                seen.add(match[1])
                mixes.append(match[1])
        require(mixes, "missing source group")
        exclusions = {SINGLETON[:3]} if source == "peaks" else set()
        yield from panels(root / directory, mixtures=mixes, exclusions=exclusions)
    require(seen == set(mixtures), "prior mixture inventory")


def _singleton_id(root):
    mix, size, seed, step = SINGLETON
    with (root / FOLDERS["peaks"] / "ineligible.csv").open(encoding="utf8", newline="") as f:
        require(
            list(csv.reader(f))
            == [
                "mixture size seed step items suite hits_sha256".split(),
                [mix, size, str(seed), str(step), str(N), SUITE, SINGLETON_SHA],
            ],
            "singleton identity",
        )
    return f"{mix}-{size}-{seed}@{step}"


def _index(runs, expected):
    """The plan fixes all step IDs even where the nominal cadence is irregular."""
    vectors, histories = defaultdict(list), defaultdict(list)
    pending = expected.copy()
    for name, mix, size, steps, hits, _ in runs:
        require(name in pending, f"duplicate or unexpected run {name}")
        require(name.rsplit("-", 2)[:2] == [mix, size], f"wrong run metadata {name}")
        require(
            tuple(steps) == pending.pop(name)
            and all(type(x) is int for x in steps)
            and len(steps) == len(hits),
            f"step identity {name}",
        )
        sequence = []
        for step, bits in zip(steps, hits, strict=True):
            require(
                type(bits) is bytes and len(bits) == N and max(bits) <= 1,
                f"invalid bits {name}@{step}",
            )
            digest = sha256(bits).hexdigest()
            vectors[digest].append(f"{name}@{step}")
            sequence.append(digest)
        histories[tuple(sequence)].append(name)
    require(not pending, "missing histories " + ", ".join(sorted(pending)))
    return vectors, histories


def _matches(new, old=None):
    """Count all matching pairs without materializing large Cartesian products."""
    matched_keys = matched_new = matched_old = pairs = 0
    examples = []
    for key in sorted(new):
        left = sorted(new[key])
        if old is None:
            if len(left) < 2:
                continue
            pairs += len(left) * (len(left) - 1) // 2
            ids = combinations(left, 2)
        else:
            if key not in old:
                continue
            right = sorted(old[key])
            matched_old += len(right)
            pairs += len(left) * len(right)
            ids = product(left, right)
        matched_keys += 1
        matched_new += len(left)
        examples.extend(list(pair) for pair in islice(ids, 5 - len(examples)))
    result = dict(
        matched_keys=matched_keys,
        matched_new=matched_new,
        duplicate_entries=matched_new - matched_keys if old is None else matched_new,
        pairs=pairs,
        examples=examples,
    )
    if old is not None:
        result["matched_old"] = matched_old
    return result


def collisions(root, new_runs, plan):
    """Compare the full audited SHIFT panel to all earlier published checkpoints.

    Call with the sealed plan and new rows already checked for suite and item order.
    Vectors use SHA-256 of one 0/1 byte per item. A trajectory matches on its
    complete ordered sequence of digests, even if the numeric step labels differ.
    Within-panel duplicate entries exclude each first copy. Cross-panel duplicate
    entries count each new ID with a match once, regardless of prior multiplicity.
    """
    root = Path(root)
    old_steps, new_steps = _schedules(plan)
    new, new_paths = _index(new_runs, new_steps)
    old, old_paths = _index(_prior(root, plan["members"]), old_steps)
    singleton = _singleton_id(root)
    old[SINGLETON_SHA].append(singleton)
    return dict(
        scope=(
            "SHA-256 of ordered correctness bytes for every positive checkpoint, "
            "including C4. The prior singleton uses its ledger digest. Trajectories compare "
            "complete sequences of two or more vectors regardless of step labels. "
            "A match establishes identical hit patterns on this suite. Individual "
            "wrong choices and model weights can still differ. All observations retained."
        ),
        new_runs=len(new_steps),
        old_runs=len(old_steps),
        new_checkpoints=sum(map(len, new.values())),
        old_checkpoints=sum(map(len, old.values())),
        old_hash_only=1,
        old_hash_only_ids=[singleton],
        within_new=_matches(new),
        new_to_old=_matches(new, old),
        trajectories=dict(
            within_new=_matches(new_paths),
            new_to_old=_matches(new_paths, old_paths),
        ),
    )
