"""Compare scheduling against a literal set union and recheck every response."""

import unittest
from hashlib import sha256

import numpy as np

from scripts.arc_chain import (
    ARMS,
    Recorder,
    TEST_IDENTITY,
    agree,
    check_meta,
    execute,
    expected,
    verdict,
)


class LiveReplay(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(138000)
        self.sizes = [501, 721, 1207]
        n = sum(self.sizes)
        choices = rng.integers(2, 7, n, dtype=np.uint8)
        truth = np.zeros(n, dtype=np.uint8)
        self.frames = {}
        self.keys = ("0", "1", "2", "3", "4", "5")
        for k, p in enumerate((0.6, 0.61, 0.59, 0.38, 0.62, 0.62)):
            pred = (rng.random(n) > p).astype(np.uint8)
            self.frames[k] = dict(truth=truth, sizes=self.sizes, choices=choices, pred=pred)

    def test_paid_sets_with_fresh_and_shared_lookahead(self):
        for arm in ARMS:
            for rep in range(3):
                plan, raw = expected(arm, rep, self.frames, self.keys)
                reads = {
                    (int(x), int(y))
                    for x, y in zip(np.repeat(raw["step"], raw["width"]), raw["ids"], strict=True)
                }
                self.assertEqual(len(reads), plan["questions"])
                self.assertEqual(
                    sum(int(self.frames[k]["choices"][i]) for k, i in reads), plan["choices"]
                )
                self.assertEqual(plan["loads"], 1 + np.count_nonzero(np.diff(raw["step"])))
                if arm == "census":
                    self.assertEqual(plan["truth"], plan["decisions"])
                    self.assertEqual(plan["questions"], 6 * sum(self.sizes))
                else:

                    def run(window):
                        got = set()

                        def callback(key, ids):
                            self.assertFalse(ids.flags.writeable)
                            for i in ids:
                                self.assertNotIn((int(key), int(i)), got)
                                got.add((int(key), int(i)))
                            return self.frames[int(key)]["pred"][ids] == 0

                        outcomes, rows = execute(arm, rep, self.sizes, callback, window, self.keys)
                        return got, outcomes, rows

                    basic, decisions, base = run(1)
                    full, result, extra = run(8)
                    self.assertEqual(reads, full)
                    self.assertTrue(basic <= full)
                    self.assertEqual(decisions, result)
                    self.assertEqual([x.audit for x in base], [x.audit for x in extra])
                    self.assertEqual(len(full - basic), plan["unused"])
                    self.assertEqual(
                        sum(2 * r.audit.calls for r in base) - len(basic), plan["reused"]
                    )

    def test_exact_boundary_and_task_veto(self):
        ref = np.ones(200, dtype=bool)
        new = ref.copy()
        new[:3] = new[-3:] = False
        self.assertEqual(verdict([100, 100], ref, new), "ship")
        new[-4] = False
        self.assertEqual(verdict([100, 100], ref, new), "block")

    def test_reject_damage_to_any_returned_column(self):
        _, answers = expected("shared", 0, self.frames, self.keys)
        agree(dict(answers), answers)
        for k in answers:
            broken = {name: a.copy() for name, a in answers.items()}
            broken[k][-1] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                agree(broken, answers)
        with self.assertRaises(ValueError):
            agree(answers | {"extra": None}, answers)

    def test_timing_consistency_and_source_hash(self):
        data = b"ordered ids"
        plan = dict(rep=0, policy="fresh", loads=2, questions=2000)
        meta = plan | dict(
            identity=TEST_IDENTITY,
            started="2026-12-19T04:30:00+00:00",
            finished="2026-12-19T04:30:20+00:00",
            elapsed_s=20.001,
            peak_bytes=1000,
            host_peak_kib=600,
            load_s=[0.1, 0.2],
            transcript_sha256=sha256(data).hexdigest(),
        )
        check_meta(meta, plan, data)
        for mod in (
            dict(load_s=[0.2]),
            dict(load_s=[10, 11]),
            dict(load_s=[float("nan"), 2]),
            dict(elapsed_s=-1),
            dict(elapsed_s=23),
            dict(questions=100),
            dict(identity=""),
        ):
            with self.subTest(mod=mod), self.assertRaises(ValueError):
                check_meta(meta | mod, plan, data)
        with self.assertRaises(ValueError):
            check_meta(meta, plan, data + b".")

    def test_malformed_choice_never_becomes_a_bit(self):
        for bad in (np.array([-1]), np.array([5]), np.array([1.0]), np.array([], int)):
            r = Recorder(lambda k, i: bad, np.zeros(1), np.array([5]))
            with self.assertRaises(ValueError):
                r("0", np.array([0]))
            self.assertFalse(r.parts)
