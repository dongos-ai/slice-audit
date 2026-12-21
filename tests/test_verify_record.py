"""Synthetic prefix minima, containment and archived bill checks. No model files."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_peaks as p
import verify_record as r


def hits(n, correct):
    return bytes([1]) * correct + bytes(n - correct)


class PrefixProof(unittest.TestCase):
    def test_all_inclusions_can_be_strict_together(self):
        # The last batch contains one question. Lazy can leave it unpaid
        # on B, but a one-visit policy must resolve B before asking C.
        data = [bytes(34), hits(34, 30), hits(34, 34)]
        rows = r.derive((34,), data, (0,), 3)
        rows["lazy"] = p.replay((34,), data, "lazy", (0,), 3)
        r._contained(rows)
        for method, expected in zip(
            r.METHODS, ([33, 33, 30], [33, 34, 30], [33, 34, 34], [34, 34, 34]), strict=True
        ):
            self.assertEqual(rows[method][-1]["depths"], [[x] for x in expected])
            self.assertEqual(sum(a["paid"] for a in rows[method]), sum(expected))
        # A pooled bill cannot establish containment of model-item sets.
        rows["terminal"][-1]["depths"] = [[32], [34], [31]]
        with self.assertRaisesRegex(ValueError, "not contained"):
            r._contained(rows)

    def test_zero_threshold_unread_promotion_and_no_switch(self):
        # A hit in the very last position cannot raise the zero threshold.
        low = bytes(33) + b"\1"
        data = [low, low, hits(34, 34)]
        rows = r.derive((34,), data, (0,), 1)
        first, last = rows["terminal"]
        self.assertEqual(
            (first["depths"], first["paid"], first["switches"]), ([[33], [33]], 66, 1)
        )
        self.assertEqual(
            (last["depths"], last["paid"], last["switches"]), ([[33], [33], [0]], 0, 0)
        )
        self.assertEqual(rows["record"][-1]["paid"], 34)
        self.assertEqual(rows["record"][-1]["switches"], 1)
        batched = r.derive((34,), data, (0,), 4)
        self.assertEqual(batched["terminal"][-1]["depths"], [[34], [34], [0]])

    def test_cleanup_requires_both_the_vote_and_next_threshold(self):
        # With a peak of three, two hits clear and 31 misses preclude
        # a rise. Either can be the binding condition on the prefix.
        data = [
            hits(34, 3), hits(34, 2), bytes(31) + bytes([1]) * 3, hits(34, 4), hits(34, 3)
        ]
        rows = r.derive((34,), data, (0,), 1)
        self.assertEqual(rows["record"][-1]["depths"], [[34], [33], [33], [34], [33]])
        self.assertEqual(rows["terminal"][:-1], rows["record"][:-1])
        self.assertEqual(rows["terminal"][-1]["paid"], 3)
        data[-1] = bytes(32) + b"\1\1"
        blocked = r.derive((34,), data, (0,), 1)
        self.assertEqual(blocked["terminal"], blocked["record"])
        self.assertEqual(blocked["record"][-1]["paid"], 32)
        self.assertEqual(blocked["record"][-1]["failed_task"], 0)

    def test_first_blocker_cancels_cleanup_and_prevents_peak_update(self):
        data = [
            hits(5, 3) + hits(3, 1),
            bytes(3) + hits(2, 2) + hits(3, 2),
            hits(5, 3) + hits(3, 1),
        ]
        late = r.derive((5, 3), data, (1, 0), 2)
        early = r.derive((5, 3), data, (0, 1), 2)
        self.assertEqual(late["record"][0]["depths"][-1], [4, 2])
        self.assertEqual(early["record"][0]["depths"][-1], [4, 0])
        self.assertEqual(late["record"][1]["decision"], "ship")
        self.assertEqual(late["record"][1]["depths"], [[5, 3], [4, 2], [5, 3]])
        self.assertEqual(late["terminal"][1]["depths"][-1], [4, 2])
        data[1] = bytes(8)
        for order in ((0, 1), (1, 0)):
            row = r.derive((5, 3), data, order, 2)["record"][0]
            self.assertEqual(row["failed_task"], order[0])
            self.assertEqual(row["depths"][-1][order[1]], 0)

    def test_every_three_model_two_task_history_on_three_items(self):
        models = [bytes(bits) for bits in product(range(2), repeat=3)]
        for data in product(models, repeat=3):
            for order in ((0, 1), (1, 0)):
                rows = r.derive((1, 2), data, order, 1)
                rows["lazy"] = p.replay((1, 2), data, "lazy", order, 1)
                self.assertEqual(rows["commit"], p.replay((1, 2), data, "commit", order, 1))
                r._contained(rows)

    def test_direct_minimum_against_all_possible_suffix_scores(self):
        # At each batch boundary ask whether *all* completions agree on
        # both the decision and, where required, the next passing count.
        def shortest(bits, peak, batch, cleanup):
            drop = 3 * len(bits) // 100
            for depth in [*range(0, len(bits), batch), len(bits)]:
                lo = sum(bits[:depth])
                outputs = set()
                for total in range(lo, lo + len(bits) - depth + 1):
                    passes = total + drop >= peak
                    future = max(0, peak - drop, total - drop) if passes and cleanup else None
                    outputs.add((passes, future))
                if len(outputs) == 1:
                    return depth
            self.fail("a completed task must be decisive")

        boundary = (0, 1, 2, 3, 17, 31, 32, 33, 34)
        for peak, score, batch in product(boundary, boundary, (1, 3, 16)):
            candidate = hits(34, score)
            for bits in (candidate, candidate[::-1]):
                data = [hits(34, peak), bits]
                rows = r.derive((34,), data, (0,), batch)
                for method in ("terminal", "record"):
                    observed = rows[method][0]["depths"][-1][0]
                    self.assertEqual(observed, shortest(bits, peak, batch, method == "record"))


def _zero_rows(k, final):
    return [
        dict(decision="ship", failed_task=None, paid=2 * k, switches=1, depths=[[k], [k]]),
        dict(
            decision="ship", failed_task=None, paid=final, switches=int(final > 0),
            depths=[[k], [k], [final]],
        ),
    ]


@contextmanager
def _panel():
    # All scores zero. The minimum free-order receipt shows 33 misses
    # on each of the first two models and needs no final challenger bits.
    data = [bytes(34)] * 3
    steps = [10, 20, 21]
    info = dict(missing=[30], extra=[21])
    trajectory = ("tiny", "mix", "750M", steps, data, info)
    configs = {"main": ((0,), 64), "reverse": ((0,), 64), "single": ((0,), 1)}
    old = dict(
        run="tiny", steps=steps, local=[0, 1, 2], audits={},
        receipt=dict(
            accepted=[0, 1, 2], paid=66, positive=[[0], [0], [0]], negative=[[33], [33], [0]],
            proof=[],
        ),
    )
    new = dict(run="tiny", steps=steps.copy(), audits={})
    for variant, (order, batch) in configs.items():
        old["audits"][variant] = {
            m: p.replay((34,), data, m, order, batch) for m in p.POLICIES
        }
        k = 33 if batch == 1 else 34
        new["audits"][variant] = dict(record=_zero_rows(k, k), terminal=_zero_rows(k, 0))
    with (
        patch.multiple(p, CONFIGS=configs, SIZES=(34,)),
        patch.multiple(p.v, OFFSETS=(0, 34), LIMIT=(2,)),
        patch.object(p, "panel_runs", return_value=[trajectory]) as loader,
    ):
        yield (trajectory[0], steps, data, info), old, new, loader


class RecordArchive(unittest.TestCase):
    def test_panel_loader_totals_cli_and_stray_trajectory(self):
        with _panel() as (_, old, new, loader), TemporaryDirectory() as temp:
            root = Path(temp)
            for folder, payload in (("peaks", old), ("record", new)):
                path = root / folder / "additional" / "tiny.json.gz"
                path.parent.mkdir(parents=True)
                path.write_bytes(gzip.compress(json.dumps(payload).encode()))
            output = StringIO()
            args = ["verify_record.py", temp, "--panel", "additional", "--json"]
            with patch.object(sys, "argv", args), redirect_stdout(output):
                r.main()
            loader.assert_called_once_with(root / "peak_inputs", p.NEW_MIXES)
            panel = json.loads(output.getvalue())["additional"]
            self.assertEqual(panel["counts"], dict(offers=2, peak=2, minimum=66))
            self.assertEqual(panel["runs"][0]["available"]["extra"], [21])
            single = panel["methods"]["single"]["totals"]
            self.assertEqual(
                single["record"],
                dict(paid=99, switches=2, partial=2, revisit_offers=0, reference_paid=0),
            )
            self.assertEqual(single["terminal"]["paid"], 66)
            self.assertEqual(single["terminal"]["switches"], 1)
            self.assertEqual(single["lazy"]["reference_paid"], 33)
            self.assertEqual(panel["methods"]["main"]["totals"]["record"]["paid"], 102)
            (root / "record/additional/excluded.json.gz").touch()
            with self.assertRaisesRegex(ValueError, "coverage"):
                r.verify(root, panels=("additional",))

    def test_records_cannot_be_replaced_with_cheaper_or_valid_but_wasteful_paths(self):
        with _panel() as (args, old, new, _):
            for variant in p.CONFIGS:
                for source, target in (("record", "terminal"), ("terminal", "record")):
                    altered = deepcopy(new)
                    methods = altered["audits"][variant]
                    methods[target] = methods[source]
                    with self.assertRaisesRegex(ValueError, target):
                        r.audit(*args, old, altered)
            for key, value in (
                ("paid", False), ("switches", 1), ("depths", [[34], [32], [0]]),
                ("failed_task", 0), ("unexpected", None),
            ):
                altered = deepcopy(new)
                altered["audits"]["single"]["terminal"][-1][key] = value
                with self.assertRaisesRegex(ValueError, "terminal"):
                    r.audit(*args, old, altered)
            new["steps"].reverse()
            with self.assertRaisesRegex(ValueError, "identities"):
                r.audit(*args, old, new)

    def test_prior_comparators_and_minimum_are_checked_again(self):
        with _panel() as (args, old, new, _):
            for policy in ("commit", "lazy"):
                altered = deepcopy(old)
                altered["audits"]["reverse"][policy][-1]["switches"] = 0
                with self.assertRaisesRegex(ValueError, policy):
                    r.audit(*args, altered, new)
            old["receipt"]["paid"] -= 1
            with self.assertRaisesRegex(ValueError, "receipt"):
                r.audit(*args, old, new)


if __name__ == "__main__":
    unittest.main()
