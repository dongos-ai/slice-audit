"""A receiver can deduce every vote from the revealed item bits alone."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.peak_certificate import solve
from scripts.peak_receipt import deduce, disclose, main


def receipt(sequence):
    sizes = tuple(map(len,sequence[0]))
    scores = [[w.count("1") for w in row] for row in sequence]
    result = solve(sizes,scores)
    doc = dict(
        steps=list(range(1,len(sequence)+1)),run="toy",tasks=[str(k) for k in range(len(sizes))],
        answers=[[disclose(bytes(map(int,w)),a,b) for w,a,b in zip(items,pos,neg,strict=True)]
                 for items,pos,neg in zip(sequence,result["positive"],result["negative"],strict=True)],
    )
    return doc,result


class PeakDisclosure(unittest.TestCase):
    def test_removing_any_witness_bit_loses_a_verdict(self):
        # Enumerate all trajectories of three distinct 2-item classifiers.
        for seq in product(("00","10","01","11"),repeat=3):
            doc,opt = receipt([[s] for s in seq])
            cost,votes = deduce(doc)
            self.assertEqual(cost,opt["paid"])
            self.assertEqual([0]+[j for j,x in enumerate(votes,1) if x=="ship"],opt["accepted"])
            for row in doc["answers"]:
                word = row[0]
                for j,b in enumerate(word):
                    if b=="?":
                        continue
                    row[0] = word[:j]+"?"+word[j+1:]
                    with self.assertRaisesRegex(ValueError,"both verdicts possible"):
                        deduce(doc)
                row[0] = word

    def test_nonrecord_model_with_cheaper_witness(self):
        doc,opt = receipt([["1"*v+"0"*(100-v)] for v in (90,89,85)])
        self.assertEqual(opt["paid"],112)
        self.assertEqual(deduce(doc),(112,["ship","block"]))
        self.assertEqual(doc["answers"][0][0].count("1"),0)

    def test_unknown_early_bit_can_destroy_a_decision(self):
        doc = dict(steps=[1,2,3],run="x", tasks=["t"],answers=[["??"],["01"],["00"]])
        with self.assertRaisesRegex(ValueError,"step 2"):
            deduce(doc)

    def test_standalone_file_rejects_contradictory_answer_tables(self):
        header = '{"run":"toy","steps":[1,2],"tasks":["t"],'
        block = '"answers":[["1"],["0"]]'
        ship = r'"\u0061nswers":[["0"],["1"]]'
        with TemporaryDirectory() as temp:
            path = Path(temp) / "answers.json"
            with patch.object(sys, "argv", ["peak_receipt.py", "check", str(path)]):
                for field, verdict in ((block, "block"), (ship, "ship")):
                    path.write_text(header + field + "}", encoding="ascii")
                    output = StringIO()
                    with redirect_stdout(output):
                        main()
                    self.assertIn("2 " + verdict, output.getvalue())
                path.write_text(header + block + "," + ship + "}", encoding="ascii")
                with self.assertRaisesRegex(ValueError, "duplicate receipt field"):
                    main()

    def test_malformed_data_refused(self):
        doc,_ = receipt([["10"],["01"]])
        for change in ({"steps":[1,1]}, {"answers":[["00"],["B1"]]}, {"tasks":["s","s"]},
                       {"steps":[True,2]}, {"answers":[["1"],["11"]]}, {"truth":["ship"]}):
            with self.assertRaises(ValueError):
                deduce(dict(doc,**change))
        with self.assertRaises(ValueError):
            disclose(bytes([0,0,0]),1,0)


if __name__=="__main__":
    unittest.main()
