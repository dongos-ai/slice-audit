"""Build the offline Pythia walkthrough from the archived comparison and range report."""

import argparse
import json
from math import prod
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.signed_zero import FOCUS, LENGTH, STARTS
from verify_weights import PARAMETERS, ROOT, SHAPES, STEPS, read, require, verify


def scalar_record(markdown):
    """Extract the documented words. No raw tensor payload or network is needed."""
    header = re.search(r"FP16 word at index (\d+)", markdown)
    require(header is not None, "missing scalar index")
    index = int(header[1])
    require(index == 201 and 2 * index < LENGTH, "unexpected scalar index")
    require(LENGTH == 2 * prod(SHAPES[FOCUS]), "wrong bias dimension")
    rows = re.findall(r"^\| (\d+)k \| ([\d,]+)–([\d,]+) \| `0x([0-9a-fA-F]{4})`", markdown, re.M)
    require(len(rows) == 2, "missing range evidence")
    result = []
    for label, start, end, word in rows:
        step = int(label) * 1000
        lo, hi = (int(x.replace(",", "")) for x in (start, end))
        require(STARTS.get(step) == lo and hi + 1 - lo == LENGTH, "unexpected tensor range")
        bits = int(word, 16)
        value = struct.unpack("<e", bits.to_bytes(2, "little"))[0]
        require(value == 0, "expected signed zeros")
        result.append(dict(step=step, start=lo, end=hi, word=word, value=f"{value:+.1f}"))
    require([row["step"] for row in result] == sorted(STARTS), "unexpected steps")
    require([row["word"] for row in result] == ["0000", "8000"], "wrong sign comparison")
    return dict(index=index, words=result)


def verify_witness(record, steps, states, focus):
    """Resolve numeric uniqueness using one archived value from each bias tensor."""
    rows = record["rows"]
    require(record["tensor"] == FOCUS and record["index"] == 0, "changed scalar witness")
    require([row["step"] for row in rows] == list(STEPS), "incomplete scalar witness")
    values = set()
    for item, row in zip(steps, rows, strict=True):
        require(row["sha256"] == states[item["original"]][focus], "wrong witness tensor hash")
        require(re.fullmatch(r"[0-9a-f]{4}", row["bits"]), "invalid witness word")
        value = struct.unpack(">e", bytes.fromhex(row["bits"]))[0]
        require(value == row["value"] and abs(value) <= 65504, "incorrect FP16 witness")
        values.add(value)
    require(len(values) == len(STEPS), "the witness does not separate all original states")
    return rows


def payload(folder):
    """Verify all 64 comparisons and store each distinct learned digest vector once."""
    root = folder.resolve().parents[1]
    docs = root / "docs"
    report = verify(root)
    scalar = scalar_record((docs / "IDENTITY.md").read_text(encoding="utf8"))
    corrected = read(docs / "corrected.json")
    first, final = (row["step"] for row in scalar["words"])
    stale = [
        s
        for s in STEPS
        if corrected[str(s)]["export_sha256"] == corrected[str(first)]["export_sha256"]
    ]
    require(stale == [100000, 120000, 140000], "the documented file group changed")
    require(
        report["nearest_final_mismatches"] == {s: [FOCUS] for s in stale},
        "the archived scalar comparison no longer applies",
    )
    require(
        all(report["changed_tensors"][s] == (len(SHAPES) if s in stale else 0) for s in STEPS),
        "different own-step comparison",
    )
    require(
        report["export_matches_original"][final] == final, "final export disagrees with original"
    )
    names = sorted(SHAPES, key=lambda name: re.sub(r"\d+", lambda m: m[0].zfill(3), name))
    states = {}
    steps = []
    for step in STEPS:
        item = corrected[str(step)]
        ledger = read(folder / f"step{step}.json")
        steps.append(
            dict(
                step=step,
                revision=item["revision"],
                file=item["export_sha256"],
                source=item["source_sha256"],
                export=item["export_parameters_sha256"],
                original=item["parameters_sha256"],
            )
        )
        for field in ("export", "original"):
            vector = [ledger[field][key] for key in names]
            require(
                states.setdefault(steps[-1][field], vector) == vector, "conflicting tensor vectors"
            )
    n_files = len({x["file"] for x in steps})
    require(n_files == report["export_states"] == 6, "changed export groups")
    witness = verify_witness(read(folder / "witness.json"), steps, states, names.index(FOCUS))
    return dict(
        steps=steps,
        states=states,
        stale=stale,
        names=names,
        witness=witness,
        shapes=[SHAPES[key] for key in names],
        focus=names.index(FOCUS),
        scalar=scalar,
        parameters=PARAMETERS,
        discarded=report["discarded_answers_sha256"],
        examples=read(folder / "discarded" / f"step{first}.json")["questions"],
    )


def figure(data):
    """Compact evidence summary for Markdown, with the two recorded binary16 words."""
    words = data["scalar"]["words"]
    steps = {s["step"]: s for s in data["steps"]}
    labels = " · ".join(f"{step // 1000}k" for step in data["stale"])
    final = words[1]["step"]
    old = words[0]["step"]
    n = len(data["names"])
    index = data["scalar"]["index"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 475" role="img" aria-labelledby="title desc">',
        '<title id="title">Three Pythia exports share the final checkpoint’s numerical weights</title>',
        f'<desc id="desc">{labels} share a file. Compared with {final // 1000}k the sole learned bit difference '
        f"is the sign of zero at bias index {index}.</desc>",
        '<rect width="1160" height="475" fill="#f6f7f3"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#112b2a">',
        '<text x="36" y="42" font-size="16" fill="#006e58" font-weight="bold" letter-spacing="2">SLICE AUDIT  /  PYTHIA-2.8B</text>',
        '<text x="1124" y="42" font-size="17" text-anchor="end" fill="#45625d">8 distinct originals  ·  6 export files  ·  5 numerical export states</text>',
        '<text x="36" y="94" font-size="39" font-family="Georgia,serif">Three export labels. One file. A single sign bit from 143k.</text>',
        '<rect x="36" y="126" width="423" height="273" rx="14" fill="#ffffff" stroke="#cad7d1"/>',
        f'<text x="58" y="167" font-size="23" font-weight="bold">{labels}</text>',
        f'<text x="58" y="199" font-size="17" fill="#45625d">File SHA-256  ·  {steps[old]["file"][:16]}…</text>',
        '<path d="M58 223 H437" stroke="#cad7d1"/>',
        '<text x="58" y="256" font-size="16">Matching learned tensor digests</text>',
        '<text x="58" y="300" font-size="19">vs. own original</text>',
        f'<text x="434" y="300" text-anchor="end" font-size="23" fill="#973a1f" font-weight="bold">0 / {n}</text>',
        '<text x="58" y="348" font-size="19">vs. 143k original</text>',
        f'<text x="434" y="348" text-anchor="end" font-size="23" fill="#006e58" font-weight="bold">{n - 1} / {n}</text>',
        '<rect x="477" y="126" width="647" height="273" rx="14" fill="#112b2a"/>',
        '<g fill="#ffffff">',
        f'<text x="501" y="167" font-size="21" font-weight="bold">Layer 8  ·  Input layer norm bias  ·  Index {index}</text>',
        '<g fill="#bdd6cd" font-size="15" text-anchor="middle"><text x="634" y="207">Sign</text><text x="725" y="207">Exponent</text>'
        '<text x="945" y="207">Fraction</text></g>',
    ]
    for i, row in enumerate(words):
        y = 224 + 59 * i
        parts.append(
            f'<text x="501" y="{y + 26}" font-size="19">{row["step"] // 1000}k  {row["value"]}</text>'
        )
        for bit, char in enumerate(f"{int(row['word'], 16):016b}"):
            x = 622 + 28 * bit + 8 * (bit > 0) + 8 * (bit > 5)
            bg, fg = ("#a7efcf", "#112b2a") if bit == 0 else ("#34504d", "#ffffff")
            parts.append(
                f'<rect x="{x}" y="{y}" width="24" height="38" rx="4" fill="{bg}"/>'
                f'<text x="{x + 12}" y="{y + 26}" text-anchor="middle" font-size="19" font-family="monospace" fill="{fg}">{char}</text>'
            )
    parts.append(
        '<text x="501" y="367" font-size="18" fill="#a7efcf">Different FP16 words, equal numerical values.</text></g>'
        f'<text x="36" y="445" font-size="18">The archived comparison covers {data["parameters"]:,} learned values. It cannot establish training history or identical behavior.</text>'
        "</g></svg>"
    )
    return "\n".join(parts) + "\n"


def write(folder, output):
    data = payload(folder)
    template = Path(__file__).with_name("identity.html").read_text(encoding="utf-8-sig")
    require(template.count("__IDENTITY__") == 1, "missing payload marker")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("__IDENTITY__", encoded), encoding="utf8", newline="\n")
    (folder / "figure.svg").write_text(figure(data), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=ROOT / "results" / "identity")
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "identity.html")
    args = parser.parse_args()
    write(args.results, args.output)
