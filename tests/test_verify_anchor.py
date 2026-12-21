"""Small fixed-order examples and audit failures, independent of NumPy."""
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_decisions as v
import verify_anchor as check
from verify_least import Marked


def count(order):
    return tuple(sum(x//2==g for x in order[:4]) for g in range(3))


class Order(unittest.TestCase):
    def test_three_exchanges_and_one_promotion(self):
        start=[0,2,3,4,1,5]
        old=Marked(start,3,4)
        base=check.Anchored(start,3,4)
        adopted=check.Anchored(start,3,4)
        agenda=(0,1,2,0)
        first,previous,promoted=[],[],[]
        for t,new in enumerate(agenda):
            with patch("verify_least.index",return_value=new):
                first.append(base.offer(0,0,promoted=False))
                previous.append(old.offer(0,0))
                promoted.append(adopted.offer(0,0,promoted=t==2))
        self.assertEqual(list(map(count,first)),[(1,2,1),(2,1,1),(1,2,1),(1,2,1)])
        self.assertEqual(list(map(count,previous)),[(1,2,1),(2,1,1),(2,1,1),(1,1,2)])
        self.assertEqual(promoted[2],previous[2])
        self.assertEqual(promoted[-1],first[0])
        self.assertEqual([len(set().union(*(r[:4] for r in path))) for path in (first,previous)],[5,6])
        self.assertTrue(all(sorted(row)==list(range(6)) for row in first+previous+promoted))

    def test_anchor_resets_only_if_candidate_was_promoted(self):
        # The plan generator must query the current state, not a fixed path.
        identity=[0]
        draw=check.plans("tiny",0,5,lambda p:identity[0])
        with patch.object(v,"draw",return_value=[list(range(512))]), \
             patch("verify_least.index",side_effect=[0,0,1,1,2,2,3,3,4,4]):
            a,b=next(draw),next(draw)
            self.assertEqual(a["least"],a["anchor"])
            self.assertEqual(b["least"],b["anchor"])
            identity[0]=2
            c=next(draw)
            self.assertEqual(c["least"],c["anchor"])
            d=next(draw)
            self.assertNotEqual(d["least"],d["anchor"])
            identity[0]=4
            e=next(draw)
            q=check.Anchored(list(range(512)))
            with patch("verify_least.index",side_effect=[0,1,3,4]):
                q.offer(1,0,promoted=False)
                q.offer(1,0,promoted=False)
                q.offer(1,0,promoted=True)
                final=q.offer(1,0,promoted=True)
            self.assertEqual(e["anchor"][0],final)


class Costs(unittest.TestCase):
    def test_compare_training_runs_with_equal_weights(self):
        rows=[dict(run="a",policy="least",paid=50),
              dict(run="b",policy="anchor",paid=1010),
              dict(run="a",policy="anchor",paid=40),
              dict(run="b",policy="least",paid=1000)]
        self.assertAlmostEqual(check.primary(rows)["mean"],.095)
        self.assertEqual(check.primary(rows)["wins"],1)
        for bad in (rows[:3],rows+rows[:1],rows+[{**rows[0],"run":"c","paid":0}]):
            with self.assertRaisesRegex(ValueError,"paired total"):
                check.primary(bad)

    def test_maxima_are_per_model_and_task(self):
        rows=[
            ("0","1",2,5,14),
            ("1","2",4,2,9),
            ("1","3",3,3,7),
        ]
        # Model 0 pays 7, model 1 at least 4+5, models 2 and 3 each 6.
        with TemporaryDirectory() as folder,patch.object(v,"TASKS",{"x":10,"y":10}):
            out=Path(folder)/"anchor"
            out.mkdir()
            def fold(policy):
                with gzip.open(out/"offers.csv.gz","wt",encoding="utf8",newline="") as f:
                    writer=csv.writer(f)
                    writer.writerow("run rep policy ref step x y paid".split())
                    for key in ("x","y"):
                        writer.writerows((key,0,policy,*r) for r in rows)
                return check.decomposition(folder)
            self.assertEqual(fold("anchor")["anchor"],dict(floor=56,requested=76,paid=60,extra=4))
            with self.assertRaisesRegex(ValueError,"prefixes"):
                fold("shared")


if __name__=="__main__":
    unittest.main()
