"""Audit the Pythia identity records offline with Python 3.10+ and its standard library."""

import argparse
from ast import literal_eval
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite, prod
from pathlib import Path
import re
import struct
import sys
from zipfile import BadZipFile, ZipFile
import zlib


ROOT = Path(__file__).resolve().parent
STEPS = (100000, 120000, 138000, 139000, 140000, 141000, 142000, 143000)
PUBLISHER = "https://huggingface.co/EleutherAI/pythia-2.8b/resolve/"
# The original study and amendment pinned these two small metadata files.
PINS = {
    "artifacts.json": "1bdab5318430c54d23f08f3e62c525fb5eef727b85b4f1a2eaa75a72c4abd44c",
    "weights.json": "59201dc902bbd57e83582d3bde8c1fbeeb3ef30227ce1570a3c82718a8d88357",
}
PARAMETERS = 2_775_208_960
SCOPE = (
    "Identities use reported per-tensor hashes. A hash mismatch can arise from signed zero. "
    "See scripts/signed_zero.py for the scalar comparison. "
    "Verifying raw files requires rebuilding from the pinned weights. "
    "Revision names alone cannot establish training history."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def small_file(path):
    require(path.stat().st_size <= 2_000_000, f"expected a small record at {path.name}")
    return path.read_bytes()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"duplicate key in {path.name}")
        return obj

    raw = small_file(path)
    if path.name in PINS:
        require(sha256(raw).hexdigest() == PINS[path.name], f"source lock changed in {path.name}")
    if path.name == "corrected.json":
        fields = small_file(path.with_name("CORRECTED.sha256")).decode("ascii").splitlines()
        expected = sha256(raw).hexdigest()
        require(
            len(fields) == 1
            and fields[0].split() in ([expected], [expected, "docs/corrected.json"]),
            "corrected identity lock checksum mismatch",
        )
    return json.loads(raw, object_pairs_hook=unique)


def dimensions():
    """Independent GPT-NeoX contract, including both untied embeddings."""
    width = 2560
    shapes = {"gpt_neox.embed_in.weight": [50304, width], "embed_out.weight": [50304, width]}
    blocks = {
        "input_layernorm": [width],
        "post_attention_layernorm": [width],
        "attention.query_key_value": [3 * width, width],
        "attention.dense": [width, width],
        "mlp.dense_h_to_4h": [4 * width, width],
        "mlp.dense_4h_to_h": [width, 4 * width],
    }
    for suffix in ("weight", "bias"):
        shapes[f"gpt_neox.final_layer_norm.{suffix}"] = [width]
        for block, shape in blocks.items():
            for layer in range(32):
                key = f"gpt_neox.layers.{layer}.{block}.{suffix}"
                shapes[key] = shape if suffix == "weight" else shape[:1]
    require(
        len(shapes) == 388 and sum(map(prod, shapes.values())) == PARAMETERS, "invalid architecture"
    )
    return shapes


SHAPES = dimensions()


def semantic(members):
    """Hash the canonical sequence of names, FP16 layouts and payload digests."""
    require(members.keys() == SHAPES.keys(), "incomplete or unexpected learned tensor names")
    h = sha256(b"[")
    for i, name in enumerate(sorted(SHAPES)):
        require(digest(members[name]), f"invalid tensor hash at {name}")
        if i:
            h.update(b",")
        row = [name, "F16", SHAPES[name], members[name]]
        h.update(json.dumps(row, separators=(",", ":")).encode("ascii"))
    h.update(b"]")
    return h.hexdigest()


def buffer_bytes(buffers):
    """Only the known nonlearned attention buffers may be omitted from the identity."""
    families = {
        "bias": ([1, 1, 2048, 2048], ("U8", "BOOL")),
        "masked_bias": ([], ("F16", "F32")),
        "rotary_emb.inv_freq": ([10], ("F16", "F32")),
    }
    sizes = {"U8": 1, "BOOL": 1, "F16": 2, "F32": 4}
    count = 0
    for key, desc in buffers.items():
        match = re.fullmatch(r"gpt_neox\.layers\.(0|[1-9]|[12][0-9]|3[01])\.attention\.(.+)", key)
        require(match and match[2] in families, f"unexpected ignored tensor {key}")
        shape, dtypes = families[match[2]]
        require(
            desc.keys() == {"shape", "dtype"}
            and desc["shape"] == shape
            and all(type(x) is int for x in desc["shape"])
            and desc["dtype"] in dtypes,
            f"unexpected buffer layout at {key}",
        )
        count += prod(shape) * sizes[desc["dtype"]]
    return count


def check_step(step, item, members, original, export):
    tag = f"step {step}"
    require(
        members.keys() == {"original", "export", "original_buffers", "export_buffers"},
        f"{tag} missing member ledger",
    )
    for kind, source in (("original", original), ("export", export)):
        key = "parameters_sha256" if kind == "original" else "export_parameters_sha256"
        require(semantic(members[kind]) == item[key], f"{tag} {kind} learned identity mismatch")
        payload = 2 * PARAMETERS + buffer_bytes(members[kind + "_buffers"])
        require(
            0 < source["size"] - payload < 1_000_000, f"{tag} {kind} implausible container size"
        )
    changes = sum(members["original"][key] != members["export"][key] for key in SHAPES)
    require(
        type(item["different_parameters"]) is int and changes == item["different_parameters"],
        f"{tag} wrong changed tensor count",
    )
    return changes


def compare(artifacts, weights, corrected, load_members):
    """Compare every publisher export with every original, including the final step."""
    require(corrected.keys() == set(map(str, STEPS)), "missing or extra corrected revisions")
    require(
        weights.keys() == {f"upstream/step{s}/pytorch_model.bin" for s in STEPS},
        "missing or extra original revisions",
    )
    origins, exported, changes, by_file = {}, {}, {}, {}
    originals, exports = {}, {}
    for step in STEPS:
        item = corrected[str(step)]
        rev = item["revision"]
        prefix = f"step{step}/"
        url = PUBLISHER + rev + "/"
        original = weights["upstream/" + prefix + "pytorch_model.bin"]
        export = artifacts[prefix + "model.safetensors"]
        require(
            re.fullmatch("[0-9a-f]{40}", rev)
            and original["url"] == url + "pytorch_model.bin"
            and item["source_sha256"] == original["sha256"]
            and item["export_sha256"] == export["sha256"],
            f"step {step} source pin mismatch",
        )
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "model.safetensors",
        ):
            require(artifacts[prefix + name]["url"] == url + name, f"step {step} mixed revisions")
        require(
            type(item["parameters"]) is int
            and item["parameters"] == PARAMETERS
            and type(item["tensors"]) is int
            and item["tensors"] == len(SHAPES)
            and digest(item["file_sha256"]),
            f"step {step} invalid conversion record",
        )
        members = load_members(step)
        changes[step] = check_step(step, item, members, original, export)
        originals[step], exports[step] = members["original"], members["export"]
        state = item["parameters_sha256"]
        require(state not in origins, f"duplicate learned state at step {step}")
        origins[state] = step
        exported[step] = item["export_parameters_sha256"]
        view = (exported[step], members["export_buffers"])
        require(
            by_file.setdefault(item["export_sha256"], view) == view,
            "one publisher file has conflicting identities",
        )
    for field in ("revision", "source_sha256", "file_sha256"):
        require(
            len({item[field] for item in corrected.values()}) == len(STEPS), f"duplicate {field}"
        )
    matches = {step: origins.get(state) for step, state in exported.items()}
    # Equality of the aggregate hash answers only the exact-match question.
    # Count same-name tensor matches as well, including across different revisions.
    overlaps = {
        step: {
            other: sum(tensors[k] == record[k] for k in SHAPES)
            for other, record in originals.items()
        }
        for step, tensors in exports.items()
    }
    final = STEPS[-1]
    nearest_final = {}
    for step, row in overlaps.items():
        exact = [other for other, n in row.items() if n == len(SHAPES)]
        require(
            exact == ([] if matches[step] is None else [matches[step]]), "crossmatch inconsistency"
        )
        if matches[step] is None and step != final and row[final] > max(row[s] for s in STEPS[:-1]):
            nearest_final[step] = [
                k for k in sorted(SHAPES) if exports[step][k] != originals[final][k]
            ]
    return dict(
        original_states=len(origins),
        export_states=len(set(exported.values())),
        changed_tensors=changes,
        export_matches_original=matches,
        matching_tensors=overlaps,
        earlier_exports_matching_final=[s for s in STEPS[:-1] if matches[s] == final],
        nearest_final_mismatches=nearest_final,
    )


def vector(archive, name, dtype, width, n):
    """Read the fixed one-dimensional NPY v1 vectors in the discarded diagnostics."""
    info = archive.getinfo(name + ".npy")
    require(info.file_size <= n * width + 1024, f"oversized {name}")
    raw = archive.read(info)
    require(raw[:8] == b"\x93NUMPY\x01\x00", f"unexpected {name} array version")
    start = 10 + int.from_bytes(raw[8:10], "little")
    header = literal_eval(raw[10:start].decode("ascii"))
    require(
        header == dict(descr=dtype, fortran_order=False, shape=(n,))
        and len(raw) == start + n * width,
        f"unexpected {name} shape or type",
    )
    return raw[start:]


def discarded(folder):
    """The two old censuses are diagnostics, excluded from the corrected study."""
    n = 3548
    files = []
    for step in STEPS[:2]:
        meta = read(folder / f"step{step}.json")
        raw = small_file(folder / f"step{step}.npz")
        files.append(sha256(raw).hexdigest())
        with ZipFile(BytesIO(raw)) as z:
            require(len(z.namelist()) == len(set(z.namelist())), "duplicate archived array")
            pred, truth, choices = (vector(z, k, "|u1", 1, n) for k in ("pred", "truth", "choices"))
            margin = vector(z, "risk", "<f8", 8, n)
            require(
                all(isfinite(x) and x <= 0 for (x,) in struct.iter_unpack("<d", margin)),
                "invalid discarded margin",
            )
            require(
                all(
                    max(x, y) < k and 2 <= k <= 8
                    for x, y, k in zip(pred, truth, choices, strict=True)
                ),
                "invalid discarded choices",
            )
            require(
                meta["step"] == step
                and meta["split"] == "test"
                and meta["n"] == n
                and meta["questions"] == n
                and meta["choices"] == sum(choices)
                and meta["correct"] == sum(x == y for x, y in zip(pred, truth, strict=True)),
                "incorrect discarded census",
            )
    require(files[0] == files[1], "discarded answer archives differ")
    return files[0]


def verify(root=ROOT):
    docs = root / "docs"
    records = root / "results" / "identity"
    report = compare(
        read(docs / "artifacts.json"),
        read(docs / "weights.json"),
        read(docs / "corrected.json"),
        lambda s: read(records / f"step{s}.json"),
    )
    report.update(discarded_answers_sha256=discarded(records / "discarded"), scope=SCOPE)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT, help="Slice Audit repository root")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    try:
        report = verify(args.root)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        BadZipFile,
        EOFError,
        zlib.error,
        SyntaxError,
        struct.error,
    ) as exc:
        print(f"Identity verification failed | {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(
        f"Distinct learned-parameter digests | {report['original_states']} original, "
        f"{report['export_states']} exported"
    )
    print("Matching tensor hashes out of 388. Rows are exports and columns are originals.")
    print("Export   " + " ".join(f"{step:>6}" for step in STEPS))
    for step, row in report["matching_tensors"].items():
        print(f"{step:>6}   " + " ".join(f"{row[s]:>6}" for s in STEPS))
    early = report["earlier_exports_matching_final"]
    print(
        "Earlier exports matching all final tensor hashes |", ", ".join(map(str, early)) or "none"
    )
    for step, names in report["nearest_final_mismatches"].items():
        different = ", ".join(names) if len(names) <= 3 else f"{len(names)} tensors"
        print(f"{step} is closest to {STEPS[-1]}. Different tensor hashes | {different}")
    print("Both discarded ARC answer archives are identical across 3,548 questions.")
    print(SCOPE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
