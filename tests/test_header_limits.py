"""Read only the member table, even for large declared payloads."""

from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from src.streaming import table


def encode(header,payload=b"\x00"*5):
    raw=header if isinstance(header,bytes) else json.dumps(header).encode()
    return struct.pack("<Q",len(raw))+raw+payload


def entry(span=(0,4),shape=(2,),dtype="F16"):
    return dict(shape=shape,data_offsets=span,dtype=dtype)


class TestHeader(unittest.TestCase):
    def decode(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.safetensors"
            path.write_bytes(data)
            return table(path)

    def test_scalars_and_different_key_order(self):
        header={"y":entry((4,5),(),"U8"),"x":entry(),"__metadata__":{"format":"pt"}}
        raw=encode(header)
        offset,rows=self.decode(raw)
        self.assertEqual(offset,len(raw)-5)
        self.assertEqual(rows["y"]["shape"],[])
        self.assertEqual(rows["x"]["data_offsets"],[0,4])

    def test_header_read_does_not_scale_with_the_payload(self):
        n=5_550_417_920
        header=encode({"p":entry((0,n),(n//2,))},b"")
        class Fake(BytesIO):
            def fileno(self):
                return 17

            def read(self,size=-1):
                if size<0 or size>len(header)-self.tell():
                    raise AssertionError("unexpected payload read")
                return super().read(size)
        with patch.object(Path,"open",return_value=Fake(header)),patch("os.fstat") as info:
            info.return_value.st_size=n+len(header)
            offset,rows=table("shape-only")
            self.assertEqual(offset,len(header))
            self.assertEqual(rows["p"]["shape"],[n//2])

    def test_malformed_table_or_payload_cannot_pass(self):
        bad=[
            b"", struct.pack("<Q",1_000_001),encode([]),encode({}),
            encode(b'{"x":{},"x":{}}'), encode(b'{"x":{"dtype":"F16","dtype":"F32","shape":[1],"data_offsets":[0,4]}}',b"\x00"*4),
            encode({"p":entry()}), # trailing byte
            encode({"p":entry()},b"\x00"*3),
            encode({"p":entry(),"q":entry((3,5),(1,))}),
            encode({"p":entry((1,5))}),
            encode({"p":entry(shape=(True,2))},b"\x00"*4),
            encode({"p":entry(dtype="B16")},b"\x00"*4),
            encode({"p":entry(),"__metadata__":{"type":3}},b"\x00"*4),
        ]
        for i,payload in enumerate(bad):
            with self.subTest(i=i),self.assertRaises(ValueError):
                self.decode(payload)


if __name__=="__main__":
    unittest.main()
