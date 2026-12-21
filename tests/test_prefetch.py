"""Compare the window model with actual scorer traffic and an on-demand audit."""

from itertools import product
import unittest

import numpy as np

from scripts.prefetch import schedule
from src.chain import audit_chain


class ReferenceWindows(unittest.TestCase):
    def test_schedule_matches_callbacks_and_never_changes_the_test(self):
        sizes = [1, 6, 37, 95, 351]
        rng = np.random.default_rng(12085)
        hits = {
            key: rng.random(sum(sizes)) < p
            for key, p in zip("abcde", (0.95, 0.1, 0.91, 0.92, 0.8), strict=True)
        }
        windows = (1, 2, 3, 8, 512)
        for seed, batch in product((0, 901, 2**104 + 3), (1, 13, 64, 400)):
            baseline = None
            for width in windows:
                with self.subTest(seed=seed, batch=batch, width=width):
                    log = []

                    def score(key, ids):
                        self.assertFalse(ids.flags.writeable)
                        self.assertEqual(ids.dtype, np.int64)
                        self.assertGreater(len(ids), 0)
                        log.append((key, tuple(ids.tolist())))
                        return hits[key][ids]

                    rows = audit_chain(
                        sizes,
                        hits,
                        score,
                        seeds=[seed],
                        shared=True,
                        batch=batch,
                        lookahead_batches=width,
                    )
                    self.assertEqual(len(rows), len(hits) - 1)
                    trace = self.reconcile(rows, log, sizes, batch * width)
                    if baseline is None:
                        baseline = trace
                    # Same ordered candidate IDs in each round, including the last.
                    # Equality of PairResult checks verdict, group, reason and depths.
                    self.assertEqual(trace, baseline)

    def reconcile(self, rows, log, sizes, window):
        """Independently price every actual request, including work discarded at exit."""
        purchased = set()
        trace = []
        previous = resident = None
        cursor = 0
        for row in rows:
            depths = row.audit.depths
            missed, loads, waste = schedule(previous, depths, sizes, window)
            self.assertEqual(
                (row.reference_misses, row.model_loads, row.unused_reference),
                (missed, loads, waste),
            )
            calls = log[cursor : cursor + row.submissions]
            cursor += row.submissions
            reference = set()
            candidate = []
            switches = 0
            for key, ids in calls:
                self.assertIn(key, (row.previous, row.candidate))
                switches += key != resident
                resident = key
                for i in ids:
                    self.assertNotIn((key, i), purchased)
                    purchased.add((key, i))
                if key == row.candidate:
                    candidate.append(ids)
                    self.assertTrue(all((row.previous, i) in purchased for i in ids))
                else:
                    reference.update(ids)
            asked = {i for ids in candidate for i in ids}
            self.assertEqual(len(candidate), row.audit.rounds)
            self.assertEqual(len(asked), row.audit.calls)
            self.assertEqual(switches, loads)
            self.assertEqual(len(reference), missed)
            self.assertEqual(len(reference - asked), waste)
            self.assertEqual(len(asked - reference), row.reused)
            self.assertEqual(row.paid, len(reference) + len(asked))
            trace.append((row.audit, candidate))
            previous = depths
        self.assertEqual(cursor, len(log))
        self.assertEqual(len(purchased), sum(row.paid for row in rows))
        return trace

    def test_early_block_discards_only_unused_reference_answers(self):
        # Four losses force a block even if the remaining two answers improve.
        # The next audit sees two identical all-wrong models and needs all six.
        def score(key, ids):
            return np.full(len(ids), key == "A", dtype=bool)

        first, second = audit_chain(
            [6], "ABC", score, shared=True, seeds=[37], batch=1, lookahead_batches=8
        )
        self.assertEqual((first.audit.outcome, first.audit.calls), ("block", 4))
        self.assertEqual((first.paid, first.unused_reference, first.reused), (10, 2, 0))
        self.assertEqual((second.audit.outcome, second.audit.calls), ("ship", 6))
        self.assertEqual((second.paid, second.unused_reference, second.reused), (8, 0, 4))
        self.assertEqual((first.model_loads, second.model_loads), (2, 1))

    def test_bad_windows_and_seed_counts_abort_before_scoring(self):
        def unexpected(key, ids):
            self.fail(f"called {key} on {len(ids)} items after an invalid declaration")

        defaults = dict(shared=True, seeds=[14], lookahead_batches=2)
        changes = [
            dict(seeds=[14, 15]),
            dict(seeds=[]),
            dict(seeds=[-1]),
            dict(seeds=[True]),
        ]
        changes.extend(
            dict(lookahead_batches=x) for x in (False, True, np.bool_(True), 0, -2, 1.5, None)
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                audit_chain([10], "ABC", unexpected, **(defaults | change))

    def test_bad_future_reply_aborts_before_candidate_request(self):
        calls = []

        def score(key, ids):
            calls.append((key, len(ids)))
            result = np.ma.array(np.ones(len(ids), dtype=bool), mask=False)
            result.mask[-1] = True
            return result

        with self.assertRaisesRegex(ValueError, "aligned Boolean"):
            audit_chain([6], "AB", score, shared=True, seeds=[9], batch=1, lookahead_batches=8)
        self.assertEqual(calls, [("A", 6)])
