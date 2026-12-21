"""Hand-price tiny trajectories without reading or changing the transfer panels."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import ordering_view as view
from verify_censored import recover


def runs(prefix):
    # Deliberately return reverse alphabetical order. Each task has one item.
    return [
        (
            prefix + "z",
            "",
            "",
            (10, 20, 30),
            [bytes(x) for x in ((1, 1, 1), (1, 1, 0), (1, 1, 1))],
            None,
        ),
        (
            prefix + "a",
            "",
            "",
            (8, 16, 24),
            [bytes(x) for x in ((1, 1, 1), (0, 0, 1), (1, 0, 1))],
            None,
        ),
    ]


def report():
    # ABC, ACB, BAC, BCA, CAB, CBA cost 15, 15, 14, 13, 15 and 14.
    prices = dict(small=15, large=14, greedy=14, trained=13)
    distribution = dict(
        prices=prices,
        count=6,
        total=86,
        best=[1, 2, 0],
        best_paid=13,
        ties=1,
        cheaper=0,
        equal=1,
        worst=15,
    )
    return dict(
        orders=dict(small=[0, 1, 2], large=[2, 1, 0], greedy=[1, 0, 2], trained=[1, 2, 0]),
        fit=deepcopy(distribution),
        test=dict(distribution, separate=12, switches=4),
        primary=dict(paid=prices.copy()),
        ineligible=[],
        runs=[
            dict(
                run="a",
                offers=2,
                rejections=2,
                switches=2,
                best=[1, 0, 2],
                best_paid=5,
                paid=dict(small=6, large=7, greedy=5, trained=5),
                changed=dict(small=1, large=0, greedy=0, trained=0),
            ),
            dict(
                run="z",
                offers=2,
                rejections=1,
                switches=2,
                best=[2, 0, 1],
                best_paid=7,
                paid=dict(small=9, large=7, greedy=9, trained=8),
                changed=dict.fromkeys(prices, 0),
            ),
        ],
    )


def partial_log(path):
    logger, panel = path.name.split(".")[0].split("-")
    order = (2, 1, 0) if logger == "large" else (0, 1, 2)
    data = runs("train-" if panel == "fit" else "")
    return {"runs": [{"offers": recover(run[4], order, (1, 1, 1))} for run in data]}


def fixture(tamper=False):
    training = runs("train-")
    locked = dict(runs=view.study.manifest(training), plan=dict(offers=4))
    if tamper:
        training[0][4][0] = bytes((0, 1, 1))
    with (
        patch.object(view, "purchases", return_value={}),
        patch.object(view.study, "verify", return_value=report()),
        patch(
            "verify_censored.verify",
            return_value={name: {"orders": report()["orders"]} for name in ("small", "large")},
        ),
        patch("verify_peaks.read", side_effect=partial_log),
        patch.object(view.study, "sealed", return_value=locked),
        patch.object(view.study, "inputs", return_value=(runs(""), [])),
        patch.object(view.panels, "SIZES", (1, 1, 1)),
        patch.object(view.panels.v, "TASKS", {"A": 1, "B": 1, "C": 1}),
        patch.object(view.panels, "panel_runs", side_effect=([training[0]], [training[1]])),
    ):
        return view.build(Path("fixture"))


class OrderingView(unittest.TestCase):
    def test_prices_masks_initialization_and_flat_training(self):
        data = fixture()
        self.assertEqual(data["report"], report())
        for logger in ("large", "small"):
            for panel in ("fit", "test"):
                log = data["censored"][logger][panel]
                self.assertEqual(len(log["rows"]), 3)
                replay = log["fixed"] + sum(sum(costs) for _, costs, _ in log["rows"])
                self.assertEqual(replay, report()[panel]["prices"][logger])
                self.assertTrue(any(0 in costs for _, costs, _ in log["rows"]))
        self.assertEqual(data["tasks"], ["A", "B", "C"])
        self.assertEqual(data["sizes"], [1, 1, 1])
        a, z = data["runs"]
        self.assertEqual(
            a, dict(run="a", steps=[8, 16, 24], offers=[[3, 3, [1, 1, 1]], [0, 2, [1, 1, 1]]])
        )
        self.assertEqual(
            z, dict(run="z", steps=[10, 20, 30], offers=[[3, 4, [1, 1, 1]], [3, 0, [0, 0, 0]]])
        )
        self.assertEqual(data["training"], z["offers"] + a["offers"])

    def test_changed_training_input_rejected_on_second_read(self):
        with self.assertRaisesRegex(ValueError, "training archive"):
            fixture(tamper=True)

    def test_validate_reprices_all_methods_and_hindsight(self):
        original = fixture()
        for section in ("fit", "test"):
            for method in original["report"]["orders"]:
                data = deepcopy(original)
                data["report"][section]["prices"][method] += 1
                with self.subTest(section=section, method=method), self.assertRaises(ValueError):
                    view.validate(data)
            for key in ("count", "total", "best_paid", "ties", "worst", "equal", "cheaper"):
                data = deepcopy(original)
                data["report"][section][key] += 1
                with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                    view.validate(data)
        data = deepcopy(original)
        data["report"]["test"]["best"] = [2, 0, 1]
        with self.assertRaisesRegex(ValueError, "best"):
            view.validate(data)

    def test_reject_malformed_or_mispaired_offers(self):
        original = fixture()
        for triple in (
            [True, 3, [1, 1, 1]],
            [3, 8, [1, 1, 1]],
            [3, 3, [1, 1]],
            [3, 3, [1, 0, 1]],
            [3, 3, [1, 1, 2]],
            [3, 0, [1, 1, 1]],
            [3, 2, [1, 1, 1]],
        ):
            data = deepcopy(original)
            data["runs"][0]["offers"][0] = triple
            with self.subTest(triple=triple), self.assertRaises(ValueError):
                view.validate(data)
        for key in ("paid", "changed"):
            data = deepcopy(original)
            data["report"]["runs"][1][key]["large"] += 1
            with self.assertRaises(ValueError):
                view.validate(data)
        original["runs"].reverse()
        with self.assertRaisesRegex(ValueError, "run order"):
            view.validate(original)

    def test_reconcile_acquisition_bills_costs_and_partially_observed_controls(self):
        whole, batches, sweeps = ({"small": {}, "large": {}} for _ in range(3))
        for key, seen in (("small", 15), ("large", 14)):
            for panel in ("fit", "test"):
                extra = 18 - seen
                whole[key][panel] = dict(
                    seen=seen,
                    actual=extra,
                    cheapest=extra,
                    worst=extra,
                    census_extra=extra,
                    census=18,
                    retrieved=18,
                )
                mode = dict(
                    seen=seen, order=(1, 2, 0), total=13, calls=extra, extra=extra, cells=extra
                )
                sweeps[key][panel] = dict(mode, tied=1)
                batches[key][panel] = dict(
                    mode,
                    floor=1,
                    controls={
                        name: dict(mode)
                        for name in ("width-vote", "chronological-batch", "chronological-vote")
                    },
                )
        data = view.reconcile(report(), whole, batches, sweeps)
        self.assertEqual(data["large"]["fit"]["all"], 4)
        self.assertEqual(data["small"]["test"]["policies"]["width-batch"]["extra"], 3)
        self.assertEqual(len(data["small"]["test"]["policies"]), 5)
        for field, value in (
            ("total", 14),
            ("order", (1, 0, 2)),
            ("seen", 0),
            ("extra", 0),
            ("calls", 0),
            ("extra", 6),
        ):
            altered = deepcopy(batches)
            altered["small"]["test"]["controls"]["width-vote"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "method"):
                view.reconcile(report(), whole, altered, sweeps)
        whole["large"]["test"]["retrieved"] -= 1
        with self.assertRaisesRegex(ValueError, "account"):
            view.reconcile(report(), whole, batches, sweeps)

    def test_one_safe_json_payload(self):
        data = fixture()
        data["tasks"][0] = "</script><script>bad()</script>"
        template = '<script id="data" type="application/json">__ORDERING_DATA__</script>'
        with patch.object(Path, "read_text", return_value=template):
            html = view.render(data)
        self.assertEqual(html.count("</script>"), 1)
        self.assertEqual(json.loads(html.split(">", 1)[1].split("<", 1)[0]), data)
        for broken in ("", template + template):
            with (
                patch.object(Path, "read_text", return_value=broken),
                self.assertRaises(ValueError),
            ):
                view.render(data)
