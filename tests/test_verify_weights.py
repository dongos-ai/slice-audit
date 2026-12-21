"""Small synthetic identity ledgers and discarded answer archives, standard library only."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

import verify_weights as check


def token(text):
    return sha256(text.encode("ascii")).hexdigest()


def canonical(members):
    rows = [[k, "F16", check.SHAPES[k], members[k]] for k in sorted(members)]
    return token(json.dumps(rows, separators=(",", ":")))


def ledger():
    records = {s: {k: token(f"{s}/{k}") for k in check.SHAPES} for s in check.STEPS}
    artifacts, weights, corrected, receipts = {}, {}, {}, {}
    for step, original in records.items():
        # Two earlier export files contain the final learned state. Another
        # differs at only one tensor and has no exact match anywhere.
        tag = 143000 if step in (100000, 120000) else step
        exported = records[tag].copy()
        if step == 139000:
            exported["embed_out.weight"] = token("unmatched")
        receipts[step] = dict(
            original=original, export=exported, original_buffers={}, export_buffers={}
        )
        rev = f"{step:040x}"
        item = dict(
            revision=rev,
            parameters=2_775_208_960,
            tensors=388,
            source_sha256=token(f"bin{step}"),
            file_sha256=token(f"converted{step}"),
            export_sha256=token(f"export{tag}"),
            parameters_sha256=canonical(original),
            export_parameters_sha256=canonical(exported),
            different_parameters=1 if step == 139000 else 388 * int(tag != step),
        )
        corrected[str(step)] = item
        base = check.PUBLISHER + rev + "/"
        weights[f"upstream/step{step}/pytorch_model.bin"] = dict(
            url=base + "pytorch_model.bin", sha256=item["source_sha256"], size=5_550_517_920
        )
        for filename in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "model.safetensors",
        ):
            artifacts[f"step{step}/{filename}"] = dict(
                url=base + filename, sha256=item["export_sha256"], size=5_550_467_920
            )
    return artifacts, weights, corrected, receipts


def answers(margin):
    n = 3548
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as z:
        for key, dtype, value in (
            ("pred", "|u1", b"\0"),
            ("truth", "|u1", b"\0"),
            ("choices", "|u1", b"\4"),
            ("risk", "<f8", struct.pack("<d", margin)),
        ):
            desc = repr(dict(descr=dtype, fortran_order=False, shape=(n,))).encode("ascii")
            desc = desc.ljust(117, b" ") + b"\n"
            z.writestr(
                key + ".npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", len(desc)) + desc + value * n
            )
    return stream.getvalue()


class WeightIdentity(unittest.TestCase):
    def test_canonical_tensor_contract_and_buffer_allowlist(self):
        members = dict.fromkeys(reversed(check.SHAPES), "0" * 64)
        self.assertEqual(
            check.semantic(members),
            "b5aeca569ac05ddbb6d3fd9b62b5f04eb413ed20169a39e6433216f64307a715",
        )
        self.assertEqual(check.SHAPES["gpt_neox.layers.31.mlp.dense_4h_to_h.weight"], [2560, 10240])
        for key in ("embed_out.weight", "gpt_neox.layers.7.attention.dense.bias"):
            modified = members.copy()
            modified[key] = "not a digest"
            with self.assertRaises(ValueError):
                check.semantic(modified)
            del modified[key]
            with self.assertRaises(ValueError):
                check.semantic(modified)
        bias = dict(dtype="U8", shape=[1, 1, 2048, 2048])
        prefix = "gpt_neox.layers.0.attention."
        self.assertEqual(check.buffer_bytes({prefix + "bias": bias}), 2048**2)
        for key in (
            prefix + "query_key_value.bias",
            prefix + "rotary_emb.inv_freq",
            "gpt_neox.layers.32.attention.bias",
        ):
            with self.assertRaises(ValueError):
                check.buffer_bytes({key: bias})

    def test_crossmatches_detect_relabelled_final_and_unmatched_single_change(self):
        a, w, c, r = ledger()
        result = check.compare(a, w, c, r.__getitem__)
        self.assertEqual(result["original_states"], 8)
        self.assertEqual(result["export_states"], 6)
        self.assertEqual(result["earlier_exports_matching_final"], [100000, 120000])
        self.assertEqual(result["changed_tensors"][139000], 1)
        self.assertIsNone(result["export_matches_original"][139000])
        self.assertEqual(result["export_matches_original"][140000], 140000)

    def test_consistent_looking_duplicate_original_is_rejected(self):
        a, w, c, r = ledger()
        r[120000]["original"] = r[100000]["original"].copy()
        c["120000"]["parameters_sha256"] = c["100000"]["parameters_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate learned"):
            check.compare(a, w, c, r.__getitem__)

    def test_one_changed_tensor_separates_a_near_match_from_an_exact_match(self):
        a, w, c, r = ledger()
        name = "gpt_neox.layers.8.input_layernorm.bias"
        step = 138000
        changed = r[143000]["original"] | {name: token("different payload")}
        r[step]["export"] = changed
        c[str(step)].update(export_parameters_sha256=canonical(changed), different_parameters=388)
        result = check.compare(a, w, c, r.__getitem__)
        self.assertEqual(result["matching_tensors"][step][143000], 387)
        self.assertEqual(result["matching_tensors"][step][step], 0)
        self.assertIsNone(result["export_matches_original"][step])
        self.assertEqual(result["nearest_final_mismatches"], {step: [name]})

    def test_changed_member_counts_and_mixed_revisions(self):
        a, w, c, r = ledger()
        for change in (
            dict(different_parameters=387),
            dict(source_sha256=token("different")),
            dict(export_sha256=token("different")),
            dict(tensors=387),
            dict(parameters_sha256=token("altered")),
        ):
            fake = c | {"100000": c["100000"] | change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(a, w, fake, r.__getitem__)
        a["step100000/tokenizer.json"] = a["step120000/tokenizer.json"]
        with self.assertRaisesRegex(ValueError, "mixed revisions"):
            check.compare(a, w, c, r.__getitem__)

    def test_old_answer_archives_must_match_including_margins(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = answers(-0.125)
            for step in (100000, 120000):
                meta = dict(
                    step=step, split="test", n=3548, questions=3548, choices=3548 * 4, correct=3548
                )
                (folder / f"step{step}.json").write_text(json.dumps(meta))
                (folder / f"step{step}.npz").write_bytes(raw)
            self.assertEqual(check.discarded(folder), sha256(raw).hexdigest())
            for margin, reason in ((-0.1, "differ"), (float("nan"), "margin")):
                (folder / "step120000.npz").write_bytes(answers(margin))
                with self.assertRaisesRegex(ValueError, reason):
                    check.discarded(folder)

    def test_locks_and_duplicate_fields(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in check.PINS:
                path = folder / name
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError, "source lock changed"):
                    check.read(path)
            path = folder / "corrected.json"
            path.write_text("{}")
            receipt = folder / "CORRECTED.sha256"
            receipt.write_text(token("{}") + "  docs/corrected.json\n")
            self.assertEqual(check.read(path), {})
            for line in (
                token("{}") + "  docs/other.json",
                token("other") + "  docs/corrected.json",
            ):
                receipt.write_text(line)
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    check.read(path)
            path = folder / "record.json"
            path.write_text('{"original": {}, "original": {}}')
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                check.read(path)
