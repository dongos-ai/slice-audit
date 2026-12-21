"""Small deterministic tests of the same scored-reference interface used on CUDA."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.scale import N, TASKS, SIZES, measured, plan, rotate, run_policy, seed
from src import bounds, profile


class TestCompact(unittest.TestCase):
    def test_policy_caches_empty_at_first_clock_read_in_every_arm(self):
        class ClockStarted(Exception):
            pass

        caches = (profile.decide, profile.support, profile.mass, bounds.small_tail)
        # Stop at the timing boundary, before LiveChoices or any model call.
        with (
            patch.dict("sys.modules", torch=Mock()),
            patch("scripts.scale.perf_counter", side_effect=ClockStarted),
        ):
            for rep in range(3):
                for method in rotate(rep):
                    with self.subTest(rep=rep, method=method):
                        profile.decide((0, 0, 0), (20, 1, 0), 4, 2)
                        bounds.small_tail(20, 4, 1, 0, False, 200)
                        for fn in caches:
                            self.assertGreater(fn.cache_info().currsize, 0, fn.__name__)
                        with self.assertRaises(ClockStarted):
                            measured(None, None, None, None, "70m", rep, method)
                        for fn in caches:
                            self.assertEqual(fn.cache_info().currsize, 0, fn.__name__)

    def test_rotation_and_paired_draws(self):
        self.assertEqual({rotate(i)[0] for i in range(3)},{"census","uniform","routed"})
        self.assertEqual(len({seed(m,i) for m in SIZES for i in range(32)}),160)
        self.assertEqual(plan("uniform",np.ones(N,dtype=bool)).kwargs["den"],200)

    def test_known_replacements_and_charges(self):
        # Use reference hits on every other question. This exercises both
        # strata in each of the two tasks without running model inference.
        ref=np.arange(N)%2==0
        for method in ("uniform","routed","census"):
            for fail in (True,False):
                seen=[]
                def ask(ids):
                    seen.extend(map(int,ids))
                    return np.full(len(ids),fail,dtype=bool)
                verdict,_,batches=run_policy(ref,method,seed("70m",0),ask)
                self.assertEqual(verdict,"block" if fail else "ship")
                self.assertEqual([i for row in batches for i in row],seen)
                self.assertEqual(len(set(seen)),len(seen))
                if method=="census":
                    self.assertEqual(seen,list(range(N)))

    def test_census_rule_at_exact_boundary(self):
        ref=np.ones(N,dtype=bool)
        sizes=list(TASKS.values())
        for start,cap in [(0,35),(sizes[0],71)]:
            for delta in (0,1):
                wrong=np.zeros(N,dtype=bool)
                wrong[start:start+cap+delta]=True
                answer=run_policy(ref,"census",0,lambda ids:wrong[list(ids)])
                self.assertEqual(answer[0],"block" if delta else "ship")
