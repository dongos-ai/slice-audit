"""Tiny offline exercises for checkpoint staging and the two range reads."""

from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
from zlib import crc32

from scripts import signed_zero, weights


class Staging(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.bin"

    def test_header_covers_all_learned_values_without_allocating_the_model(self):
        raw = weights.header()
        length = struct.unpack("<Q", raw[:8])[0]
        self.assertEqual((length, length % 8), (len(raw) - 8, 0))
        fields = json.loads(raw[8:])
        self.assertEqual(fields.pop("__metadata__"), {"format": "pt"})
        self.assertEqual(len(fields), 388)
        self.assertEqual(fields["embed_out.weight"]["shape"], [50304, 2560])
        self.assertEqual(fields["gpt_neox.embed_in.weight"]["shape"], [50304, 2560])
        cursor = 0
        for name in sorted(fields):
            item = fields[name]
            self.assertEqual(item["dtype"], "F16")
            end = cursor + 2 * prod(item["shape"])
            self.assertEqual(item["data_offsets"], [cursor, end])
            cursor = end
        self.assertEqual(cursor, 5_550_417_920)
        self.assertEqual(weights.check(fields), {})

        # A learned attention projection bias must survive buffer filtering.
        bias = "gpt_neox.layers.8.attention.query_key_value.bias"
        self.assertEqual(fields[bias]["shape"], [7680])
        missing = fields.copy()
        del missing[bias]
        for bad in (missing, fields | {bias: dict(dtype="F32", shape=[7680])}):
            with self.assertRaises(ValueError):
                weights.check(bad)
        # Same element count, wrong axes.
        key = "gpt_neox.layers.31.mlp.dense_4h_to_h.weight"
        with self.assertRaises(ValueError):
            weights.check(fields | {key: dict(dtype="F16", shape=[10240, 2560])})
        rotary = "gpt_neox.layers.31.attention.rotary_emb.inv_freq"
        extra = {rotary: dict(dtype="F16", shape=[10])}
        self.assertEqual(weights.check(fields | extra), extra)
        for key in (rotary, rotary.replace(".31.", ".32."), "unexpected.bias"):
            with self.assertRaises(ValueError):
                weights.check(fields | {key: dict(dtype="F16", shape=[11])})

    def make_zip(self, endian=b"little", compression=ZIP_STORED):
        first = ZipInfo("model/data/0")
        first.extra = struct.pack("<HH2s", 0xCAFE, 2, b"ok")
        first.compress_type = compression
        with ZipFile(self.path, "w") as archive:
            archive.writestr("model/byteorder", endian)
            archive.writestr(first, b"abcdefgh")
            archive.writestr("model/data/1", b"XYZ")
        return first.header_offset

    def test_stored_zip_members_and_invalid_local_extents(self):
        at = self.make_zip()
        raw = self.path.read_bytes()
        parts = (b"abcdefgh", b"XYZ")
        expected = {raw.index(b): (len(b), crc32(b)) for b in parts}
        self.assertEqual(weights.zip_offsets(self.path), expected)
        # Corrupt only the first local record. The central directory stays valid.
        # A fabricated extra-field length can place the start one byte before
        # the next tensor, or send it beyond the archive entirely.
        overlap = raw.index(parts[1]) - 1 - at - 30 - len("model/data/0")
        for extra, message in ((overlap, "overlapping"), (65535, "extent")):
            broken = bytearray(raw)
            struct.pack_into("<H", broken, at + 28, extra)
            self.path.write_bytes(broken)
            with self.assertRaisesRegex(ValueError, message):
                weights.zip_offsets(self.path)
        broken = bytearray(raw)
        broken[at] = 0
        self.path.write_bytes(broken)
        with self.assertRaisesRegex(ValueError, "local header"):
            weights.zip_offsets(self.path)
        self.make_zip(endian=b"big")
        with self.assertRaisesRegex(ValueError, "endianness"):
            weights.zip_offsets(self.path)
        self.make_zip(compression=ZIP_DEFLATED)
        with self.assertRaisesRegex(ValueError, "storage"):
            weights.zip_offsets(self.path)

    @patch.object(weights, "LEARNED", {"a.bias": [2], "b.weight": [2, 2]})
    def test_stream_orders_by_name_and_preserves_the_sign_bit(self):
        # Source payload is in reverse name order and begins after a short prefix.
        a = struct.pack("<HH", 0, 0x8000)
        b = struct.pack("<4e", 1.0, -2.5, 0.125, 0.0)
        self.path.write_bytes(b"pad" + b + a)
        bias = dict(dtype="F16", shape=[2], data_offsets=[8, 12], crc=crc32(a))
        matrix = dict(dtype="F16", shape=[2, 2], data_offsets=[0, 8], crc=crc32(b))
        entries = {"b.weight": matrix, "a.bias": bias}
        sink = BytesIO()
        identity, by_name, ignored = weights.fingerprint(self.path, (3, entries), sink)
        raw = sink.getvalue()
        start = 8 + struct.unpack("<Q", raw[:8])[0]
        self.assertEqual(raw[start:], a + b)
        self.assertEqual(ignored, {})
        self.assertEqual(by_name["a.bias"], sha256(a).hexdigest())
        self.assertEqual(by_name["b.weight"], sha256(b).hexdigest())
        output = self.path.with_suffix(".converted")
        output.write_bytes(raw)
        header = json.loads(raw[8:start])
        header.pop("__metadata__")
        self.assertEqual(weights.fingerprint(output, (start, header)), (identity, by_name, {}))
        for change, error in (
            (dict(data_offsets=[8, 11]), ValueError),
            (dict(data_offsets=[9, 13]), EOFError),
            (dict(crc=crc32(a) ^ 1), ValueError),
        ):
            altered = entries | {"a.bias": bias | change}
            with self.subTest(change=change), self.assertRaises(error):
                weights.fingerprint(self.path, (3, altered), BytesIO())
        for bits in (0x7C00, 0xFC00, 0x7E01):
            self.path.write_bytes(b"pad" + b + struct.pack("<HH", 0, bits))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                weights.fingerprint(self.path, (3, entries), BytesIO())


class Response(BytesIO):
    """A stricter substitute for an HTTP response. No network access."""

    def __init__(self, data, interval, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": interval}

    def read(self, size=-1):
        if self.status != 206 or size != 5121:
            raise AssertionError("unbounded or unapproved range read")
        return super().read(size)


class SignedZero(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "docs").mkdir()
        self.records = self.root / "results" / "identity"
        self.records.mkdir(parents=True)
        anchor = patch.object(signed_zero, "ROOT", self.root)
        anchor.start()
        self.addCleanup(anchor.stop)
        # Forbid unmocked requests in every test, including malformed inputs.
        network = patch.object(signed_zero.urllib.request, "urlopen")
        self.request = network.start()
        self.addCleanup(network.stop)
        self.request.side_effect = AssertionError("unexpected request")
        self.old = bytes(5120)
        self.final = bytearray(self.old)
        struct.pack_into("<H", self.final, 2 * 201, 0x8000)
        self.sources = {}
        for step in (100000, 120000, 140000, 143000):
            payload = self.final if step == 143000 else self.old
            self.record(step, payload)
            if step in signed_zero.STARTS:
                url = f"https://huggingface.co/EleutherAI/pythia-2.8b/resolve/{step:040x}/model.safetensors"
                self.sources[f"step{step}/model.safetensors"] = dict(url=url, size=6_000_000_000)
        (self.root / "docs" / "artifacts.json").write_text(json.dumps(self.sources))

    def record(self, step, payload):
        members = dict.fromkeys(weights.LEARNED, "a" * 64)
        members[signed_zero.FOCUS] = sha256(payload).hexdigest()
        record = dict(export=members, original=members)
        (self.records / f"step{step}.json").write_text(json.dumps(record))

    def local(self, step, payload, **change):
        path = self.root / f"step{step}" / "model.safetensors"
        path.parent.mkdir(exist_ok=True)
        field = dict(dtype="F16", shape=[2560], data_offsets=[0, 5120]) | change
        header = json.dumps({signed_zero.FOCUS: field}).encode().ljust(248, b" ")
        path.write_bytes(struct.pack("<Q", len(header)) + header + payload)

    def test_local_signed_zero_and_real_numeric_difference(self):
        with patch.object(signed_zero, "STARTS", {100000: 256, 143000: 256}):
            self.local(100000, self.old)
            self.local(143000, self.final)
            result = signed_zero.run(self.root)
            self.assertEqual(result["index"], 201)
            self.assertEqual(result["nonzero_numeric_differences"], 0)
            # The smallest positive subnormal is a real numerical change.
            struct.pack_into("<H", self.final, 2 * 202, 1)
            self.local(143000, self.final)
            self.record(143000, self.final)
            with self.assertRaisesRegex(ArithmeticError, "FP16"):
                signed_zero.run(self.root)
            for change in (dict(data_offsets=[1, 5121]), dict(shape=[1280]), dict(dtype="F32")):
                self.local(100000, self.old, **change)
                with self.assertRaisesRegex(ValueError, "offset or shape"):
                    signed_zero.part(100000, self.root)
        self.request.assert_not_called()

    def test_mocked_range_requests_use_exact_inclusive_boundaries(self):
        calls = []

        def serve(request, timeout):
            step = (100000, 143000)[len(calls)]
            payload = self.old if step == 100000 else self.final
            source = self.sources[f"step{step}/model.safetensors"]
            self.assertEqual(request.full_url, source["url"])
            start = signed_zero.STARTS[step]
            self.assertGreater(start, 2**32)
            bounds = f"{start}-{start + 5119}"
            headers = {key.lower(): value for key, value in request.header_items()}
            self.assertEqual(headers["range"], "bytes=" + bounds)
            self.assertEqual(headers["accept-encoding"], "identity")
            calls.append(step)
            return Response(payload, f"bytes {bounds}/{source['size']}")

        self.request.side_effect = serve
        self.assertEqual(signed_zero.run(None)["payload_bytes"], 10_240)
        self.assertEqual(calls, [100000, 143000])

    def test_reject_full_response_bad_range_and_corrupt_payload(self):
        start = signed_zero.STARTS[100000]
        valid = f"bytes {start}-{start + 5119}/6000000000"
        for body, interval, status in (
            (self.old, valid, 200),
            (self.old, valid.replace("6000000000", "6000000001"), 206),
            (self.old, "bytes 0-5119/6000000000", 206),
            (self.old[:-1], valid, 206),
            (self.old + b"x", valid, 206),
            (self.final, valid, 206),
        ):
            self.request.side_effect = None
            self.request.return_value = Response(body, interval, status)
            with self.assertRaises(ValueError):
                signed_zero.part(100000, None)

    def test_reject_nonfinite_or_misaligned_words(self):
        for data in (b"", b"x", struct.pack("<H", 0xFC00), struct.pack("<H", 0x7C01)):
            with self.assertRaises(ValueError):
                signed_zero.compare(data, b"\0\0")
