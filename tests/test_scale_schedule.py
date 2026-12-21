"""Compare both decision engines on cases with different local pilot information."""

import unittest

import numpy as np

from scripts.scale_schedule import compare, replay
from scripts.scale import N, run_policy
from verify_scale import permutation


class Schedule(unittest.TestCase):
    def test_oracle_covers_each_routing_case_and_both_truths(self):
        outcomes, reasons = set(),set()
        for seed, flips in enumerate(((0,0), (7,8), (8,7), (9,13), (31,43), (7,7)), start=156007):
            orders = [permutation(seed,g) for g in range(2)]
            prior = np.arange(N) % 5 <= 2
            for kind in ("same", "poor", "strong", "boundary", "mixed"):
                rng = np.random.default_rng(seed)
                current = prior.copy()
                if kind in ("poor","strong"):
                    current[:] = kind == "strong"
                if kind == "boundary":
                    for g,ids in enumerate(orders):
                        on = [q for q in ids[64:] if current[q]]
                        current[rng.choice(on, size=(36,71)[g], replace=False)] = False
                if kind == "mixed":
                    current = rng.random(N) < .53
                for ids,k in zip(orders,flips,strict=True):
                    current[ids[:64]] = prior[ids[:64]]
                    current[ids[:k]] ^= True
                for method in ("routed","uniform"):
                    with self.subTest(seed=seed,mode=kind,method=method):
                        expected = run_policy(prior,method,seed,lambda idx: ~current[list(idx)])
                        observed = replay(orders,prior.tobytes(),current.tobytes(),method)
                        self.assertEqual(observed,expected)
                        outcomes.add(observed[0])
                        reasons.add(observed[1])
        self.assertEqual(outcomes,{"ship","block"})
        self.assertTrue({"profile","all_clear"}.issubset(reasons))

    def test_stale_but_affordable_bill_and_reordered_requests(self):
        row = dict(size="70m",rep=0,method="uniform",decision="ship",questions=2,choices=9,rounds=1)
        trace = ("ship","all_clear",[[1,0]])
        timed = dict(batches=trace[2],reason=trace[1])
        compare(row,timed,trace,(4,5,4))
        for change in (dict(decision="block"),dict(questions=3),dict(choices=8),dict(rounds=2)):
            with self.assertRaisesRegex(ValueError,"screen disagrees"):
                compare(row|change,None,trace,(4,5,4))
        for change in (dict(batches=[[0,1]]),dict(reason="count")):
            with self.assertRaisesRegex(ValueError,"trial disagrees"):
                compare(row,timed|change,trace,(4,5,4))


if __name__=="__main__":
    unittest.main()
