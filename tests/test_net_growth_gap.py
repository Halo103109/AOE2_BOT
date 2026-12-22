"""Offline unit tests for tools.net_growth_gap."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import MappingProxyType
import unittest

from tools import net_colony, net_pace
from tools.net_growth_gap import (
    DIFF_CONVENTION,
    IDENTITY,
    MS_PER_MINUTE,
    NET_LOSS_DEFINITION,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_069B = ROOT / "experiments" / "teachers" / "ab-net-069b-colony.json"
SAMPLE_070 = ROOT / "experiments" / "teachers" / "ab-net-070-colony.json"


def _pt(
    world_ms: object,
    created: object,
    civilians: object,
    military: object,
    centers: object = 1,
    *,
    include_centers: bool = True,
) -> dict[str, object]:
    row: dict[str, object] = {
        "world_ms": world_ms,
        "created": created,
        "civilians": civilians,
        "military": military,
    }
    if include_centers:
        row["centers"] = centers
    return row


def _record(
    actual: object,
    arms: dict[str, object],
    *,
    active_slot: object = 2,
    include_slot: bool = True,
) -> dict[str, object]:
    rec: dict[str, object] = {
        "active_actual": actual,
        "arms": arms,
    }
    if include_slot:
        rec["active_slot"] = active_slot
    return rec


class NetGrowthGapTests(unittest.TestCase):
    def _assert_identities(self, out: dict[str, object]) -> None:
        self.assertEqual(out["diff_convention"], DIFF_CONVENTION)
        self.assertEqual(out["identity"], IDENTITY)
        self.assertEqual(out["net_loss_definition"], NET_LOSS_DEFINITION)
        note = out["net_loss_note"].lower()
        self.assertIn("combat", note)
        self.assertIn("net_loss", note)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        for arm_name, arm in out["arms"].items():
            points = arm["points"]
            intervals = arm["intervals"]
            self.assertEqual(len(points), out["checkpoint_count"])
            self.assertEqual(len(intervals), out["interval_count"])
            self.assertEqual(arm["final"], points[-1])
            self.assertIsNot(arm["final"], points[-1])

            for p in points:
                with self.subTest(arm=arm_name, world_ms=p["world_ms"]):
                    self.assertEqual(
                        p["actual_net_loss"],
                        p["actual_created"] - p["actual_civilians"],
                    )
                    self.assertEqual(
                        p["sim_net_loss"],
                        p["sim_created"] - p["sim_civilians"],
                    )
                    self.assertEqual(
                        p["civilians_gap"],
                        p["created_gap"] - p["net_loss_gap"],
                    )
                    self.assertEqual(
                        p["military_gap"],
                        p["sim_military"] - p["actual_military"],
                    )

            for iv in intervals:
                with self.subTest(arm=arm_name, start=iv["start_ms"], end=iv["end_ms"]):
                    self.assertEqual(
                        iv["civilians_gap_delta"],
                        iv["created_gap_delta"] - iv["net_loss_gap_delta"],
                    )
                    self.assertAlmostEqual(
                        iv["civilians_gap_per_min"],
                        iv["created_gap_per_min"] - iv["net_loss_gap_per_min"],
                        places=12,
                    )

            if len(points) >= 2:
                span = arm["span"]
                self.assertIsNotNone(span)
                self.assertEqual(span["start_ms"], points[0]["world_ms"])
                self.assertEqual(span["end_ms"], points[-1]["world_ms"])
                self.assertEqual(
                    span["civilians_gap_delta"],
                    span["created_gap_delta"] - span["net_loss_gap_delta"],
                )
                self.assertEqual(
                    sum(iv["civilians_gap_delta"] for iv in intervals),
                    points[-1]["civilians_gap"] - points[0]["civilians_gap"],
                )
                self.assertEqual(
                    sum(iv["created_gap_delta"] for iv in intervals),
                    points[-1]["created_gap"] - points[0]["created_gap"],
                )
                self.assertEqual(
                    sum(iv["net_loss_gap_delta"] for iv in intervals),
                    points[-1]["net_loss_gap"] - points[0]["net_loss_gap"],
                )
                self.assertEqual(
                    sum(iv["military_gap_delta"] for iv in intervals),
                    points[-1]["military_gap"] - points[0]["military_gap"],
                )
                self.assertEqual(
                    span["civilians_gap_delta"],
                    points[-1]["civilians_gap"] - points[0]["civilians_gap"],
                )
            else:
                self.assertIsNone(arm["span"])

    def test_published_exploration_record_069b(self) -> None:
        doc = json.loads(SAMPLE_069B.read_text(encoding="utf-8"))
        snapshot = deepcopy(doc)

        out = summarize(doc)
        self.assertEqual(doc, snapshot)
        self._assert_identities(out)

        self.assertEqual(out["active_slot"], 2)
        self.assertEqual(out["checkpoint_count"], 4)
        self.assertEqual(out["interval_count"], 3)
        self.assertEqual(list(out["arms"].keys()), list(doc["arms"].keys()))

        # Cross-check MAEs against published active_mae for every arm.
        for name, raw_arm in doc["arms"].items():
            mae = out["arms"][name]["mae"]
            for metric in ("created", "civilians", "military"):
                self.assertAlmostEqual(mae[metric], raw_arm["active_mae"][metric], places=12)

        # 'adjusted' omits town-center counts: centers must stay None everywhere.
        adj = out["arms"]["adjusted"]
        self.assertIsNone(adj["mae"]["centers"])
        self.assertEqual(adj["centers_compared"], 0)
        self.assertEqual(adj["centers_missing"], 4)
        for p in adj["points"]:
            self.assertIsNone(p["sim_centers"])
            self.assertIsNone(p["centers_gap"])
            self.assertIsNotNone(p["actual_centers"])
        for iv in adj["intervals"]:
            self.assertIsNone(iv["sim_centers_delta"])
            self.assertIsNone(iv["centers_gap_delta"])
        self.assertEqual(adj["final"]["created_gap"], -40)
        self.assertEqual(adj["final"]["net_loss_gap"], 7)
        self.assertEqual(adj["final"]["civilians_gap"], -47)
        self.assertEqual(adj["final"]["military_gap"], -4)
        self.assertIsNone(adj["final"]["centers_gap"])

        # 'stock' produces nearly as many villagers (-4) but suffers +51 net loss -> -55 civilians.
        stock = out["arms"]["stock"]
        self.assertEqual(stock["final"]["created_gap"], -4)
        self.assertEqual(stock["final"]["net_loss_gap"], 51)
        self.assertEqual(stock["final"]["civilians_gap"], -55)
        self.assertEqual(stock["final"]["military_gap"], -5)
        self.assertEqual(stock["final"]["actual_centers"], 4)
        self.assertEqual(stock["final"]["sim_centers"], 2)
        self.assertEqual(stock["final"]["centers_gap"], -2)
        self.assertEqual(stock["centers_compared"], 4)
        self.assertEqual(stock["centers_missing"], 0)

    def test_published_holdout_record_070_with_float_integer_counts(self) -> None:
        doc = json.loads(SAMPLE_070.read_text(encoding="utf-8"))
        result_record = doc["result"]
        snapshot = deepcopy(result_record)

        out = summarize(result_record)
        self.assertEqual(result_record, snapshot)
        self._assert_identities(out)

        self.assertEqual(out["active_slot"], 1)
        init = out["arms"]["initial"]
        # Float-encoded integers (e.g. 86.0) must normalize to exact ints.
        self.assertIs(type(init["final"]["actual_created"]), int)
        self.assertIs(type(init["final"]["actual_civilians"]), int)
        self.assertIs(type(init["final"]["actual_military"]), int)
        self.assertEqual(init["final"]["created_gap"], -20)
        self.assertEqual(init["final"]["net_loss_gap"], 11)
        self.assertEqual(init["final"]["civilians_gap"], -31)
        self.assertEqual(init["final"]["military_gap"], -18)
        self.assertEqual(init["final"]["centers_gap"], -1)
        for metric in ("created", "civilians", "military"):
            self.assertAlmostEqual(
                init["mae"][metric],
                result_record["arms"]["initial"]["active_mae"][metric],
                places=12,
            )

    def test_direct_net_colony_result_and_readonly_mapping(self) -> None:
        def _cp(world_ms: int, p1: tuple[int, int, int, int | None], p2: tuple[int, int, int, int | None], *, source: str | None = None) -> dict[str, object]:
            players = []
            for slot, (created, civ, mil, tc) in ((1, p1), (2, p2)):
                row: dict[str, object] = {
                    "slot": slot,
                    "villagers_created": created,
                    "civilian_population": civ,
                    "military_population": mil,
                    "food_total": 100 * created,
                    "wood_total": 50 * created,
                    "gold_total": 25 * mil,
                    "stone_total": 0,
                }
                if tc is not None:
                    row["buildings"] = {"town_center": tc}
                players.append(row)
            cp: dict[str, object] = {"world_ms": world_ms, "players": players}
            if source is not None:
                cp["source"] = source
            return cp

        real = [
            _cp(60_000, (10, 10, 1, 1), (12, 12, 1, 1)),
            _cp(120_000, (14, 14, 2, 1), (20, 19, 4, 2)),
        ]
        sim_no_tc = [
            _cp(60_000, (10, 10, 1, None), (12, 12, 1, None), source="sim"),
            _cp(120_000, (14, 13, 2, None), (18, 15, 2, None), source="sim"),
        ]
        sim_with_tc = [
            _cp(60_000, (10, 10, 1, 1), (12, 12, 1, 1), source="sim"),
            _cp(120_000, (14, 13, 2, 1), (22, 19, 3, 3), source="sim"),
        ]
        profiles = {
            "baseline": {
                "seed": 17,
                "hz": 2,
                "fingerprint": "synthetic",
                "checkpoints": sim_no_tc,
                "missing_after_end": 0,
                "mae": net_pace.compare(real, sim_no_tc)["mae"],
            },
            "expanded": {
                "seed": 17,
                "hz": 2,
                "fingerprint": "synthetic",
                "checkpoints": sim_with_tc,
                "missing_after_end": 0,
                "mae": net_pace.compare(real, sim_with_tc)["mae"],
            },
        }
        colony_result = net_colony.result(real, 2, profiles)

        # Wrap in read-only MappingProxyType + tuples to enforce non-mutation at runtime.
        frozen = MappingProxyType(
            {
                "active_slot": colony_result["active_slot"],
                "active_actual": tuple(MappingProxyType(p) for p in colony_result["active_actual"]),
                "arms": MappingProxyType(
                    {
                        name: MappingProxyType(
                            {
                                "missing": arm["missing"],
                                "active": tuple(MappingProxyType(p) for p in arm["active"]),
                            }
                        )
                        for name, arm in colony_result["arms"].items()
                    }
                ),
            }
        )
        out = summarize(frozen)
        self._assert_identities(out)
        self.assertEqual(out["active_slot"], 2)

        # baseline at 120_000: sim(18,15) vs actual(20,19) -> created_gap=-2, net_loss_gap=2, civ_gap=-4
        base = out["arms"]["baseline"]
        self.assertEqual(base["final"]["created_gap"], -2)
        self.assertEqual(base["final"]["net_loss_gap"], 2)
        self.assertEqual(base["final"]["civilians_gap"], -4)
        self.assertEqual(base["final"]["military_gap"], -2)
        self.assertIsNone(base["final"]["centers_gap"])

        # expanded at 120_000: sim(22,19) vs actual(20,19) -> created_gap=+2, net_loss_gap=+2, civ_gap=0
        exp = out["arms"]["expanded"]
        self.assertEqual(exp["final"]["created_gap"], 2)
        self.assertEqual(exp["final"]["net_loss_gap"], 2)
        self.assertEqual(exp["final"]["civilians_gap"], 0)
        self.assertEqual(exp["final"]["military_gap"], -1)
        self.assertEqual(exp["final"]["centers_gap"], 1)

    def test_synthetic_net_loss_cancellation_offset_and_negative_net_loss(self) -> None:
        actual = [
            _pt(0, 10.0, 10, 0, 1),
            _pt(60_000, 20.0, 22, 4, 1),     # negative actual net_loss (-2), e.g. trade/conversions
            _pt(180_000, 40.0, 38, 10, 2),   # actual net_loss = +2
        ]
        # 'exact_cancel': higher production (+12) exactly canceled by higher net loss (+12) -> 0 gap.
        exact_cancel = [
            _pt(0, 10, 10, 0, 1),
            _pt(60_000, 26, 22, 2, 2),       # created_gap=+6, sim_net_loss=4, actual=-2 -> net_loss_gap=+6, civ_gap=0
            _pt(180_000, 52, 38, 7, 3),      # created_gap=+12, sim_net_loss=14, actual=2 -> net_loss_gap=+12, civ_gap=0
        ]
        # 'over_loss': higher production (+10) overwhelmed by net loss (+15) -> negative civilians_gap (-5).
        over_loss = [
            _pt(0, 10, 10, 0, 1),
            _pt(60_000, 25, 20, 6, 1),       # created_gap=+5, net_loss_gap=+7 -> civ_gap=-2
            _pt(180_000, 50, 33, 5, 1),      # created_gap=+10, net_loss_gap=+15 -> civ_gap=-5 (and military drops 6->5)
        ]

        rec = _record(
            actual,
            {
                "exact_cancel": {"missing": 0, "active": exact_cancel},
                "over_loss": {"missing": 0, "active": over_loss},
            },
            active_slot=3,
        )
        snapshot = deepcopy(rec)
        out = summarize(rec)
        self.assertEqual(rec, snapshot)
        self._assert_identities(out)

        ec = out["arms"]["exact_cancel"]
        self.assertEqual([p["civilians_gap"] for p in ec["points"]], [0, 0, 0])
        self.assertEqual([p["created_gap"] for p in ec["points"]], [0, 6, 12])
        self.assertEqual([p["net_loss_gap"] for p in ec["points"]], [0, 6, 12])
        self.assertEqual(ec["points"][1]["actual_net_loss"], -2)
        self.assertEqual(ec["mae"]["civilians"], 0.0)
        self.assertEqual(ec["mae"]["created"], 6.0)
        self.assertEqual(ec["mae"]["net_loss"], 6.0)

        # Interval 0: 60_000 ms (1 min) -> created_gap_delta=+6, net_loss_gap_delta=+6, civ_gap_delta=0
        iv0 = ec["intervals"][0]
        self.assertEqual(iv0["duration_ms"], MS_PER_MINUTE)
        self.assertEqual(iv0["duration_min"], 1.0)
        self.assertEqual(iv0["created_gap_delta"], 6)
        self.assertEqual(iv0["net_loss_gap_delta"], 6)
        self.assertEqual(iv0["civilians_gap_delta"], 0)
        self.assertEqual(iv0["created_gap_per_min"], 6.0)
        self.assertEqual(iv0["net_loss_gap_per_min"], 6.0)
        self.assertEqual(iv0["civilians_gap_per_min"], 0.0)

        # Interval 1: 120_000 ms (2 min) -> created_gap_delta=+6 (3.0/min), net_loss_gap_delta=+6 (3.0/min)
        iv1 = ec["intervals"][1]
        self.assertEqual(iv1["duration_min"], 2.0)
        self.assertEqual(iv1["created_gap_per_min"], 3.0)
        self.assertEqual(iv1["net_loss_gap_per_min"], 3.0)
        self.assertEqual(iv1["civilians_gap_per_min"], 0.0)

        # Over-loss arm: positive production gap masked into negative surviving civilian gap.
        ol = out["arms"]["over_loss"]
        self.assertEqual(ol["final"]["created_gap"], 10)
        self.assertEqual(ol["final"]["net_loss_gap"], 15)
        self.assertEqual(ol["final"]["civilians_gap"], -5)
        self.assertEqual(ol["final"]["military_gap"], -5)
        self.assertEqual(ol["final"]["centers_gap"], -1)
        self.assertAlmostEqual(ol["span"]["created_gap_per_min"], 10 / 3, places=12)
        self.assertAlmostEqual(ol["span"]["net_loss_gap_per_min"], 5.0, places=12)
        self.assertAlmostEqual(ol["span"]["civilians_gap_per_min"], -5 / 3, places=12)

    def test_synthetic_single_checkpoint_and_tuple_inputs(self) -> None:
        rec = _record(
            (_pt(0, 3.0, 3, 1, 1.0),),
            {"single": {"active": (_pt(0, 4, 2, 0, 1),)}},
            include_slot=False,
        )
        out = summarize(rec)
        self._assert_identities(out)

        self.assertIsNone(out["active_slot"])
        self.assertEqual(out["checkpoint_count"], 1)
        self.assertEqual(out["interval_count"], 0)
        arm = out["arms"]["single"]
        self.assertEqual(arm["intervals"], [])
        self.assertIsNone(arm["span"])
        self.assertEqual(arm["final"]["created_gap"], 1)
        self.assertEqual(arm["final"]["net_loss_gap"], 2)
        self.assertEqual(arm["final"]["civilians_gap"], -1)
        self.assertEqual(arm["final"]["military_gap"], -1)
        self.assertEqual(arm["final"]["centers_gap"], 0)
        self.assertEqual(arm["mae"]["centers"], 0.0)

    def test_synthetic_missing_centers_preserved_without_imputation(self) -> None:
        actual = [
            _pt(10_000, 10, 10, 1, 1),
            _pt(40_000, 15, 14, 2, include_centers=False),  # omitted key on actual
            _pt(70_000, 20, 18, 3, 3),
        ]
        sim_partial = [
            _pt(10_000, 10, 10, 1, 1),
            _pt(40_000, 14, 13, 1, 2),
            _pt(70_000, 18, 16, 2, None),                   # explicit None on sim
        ]
        sim_none = [
            _pt(10_000, 10, 10, 1, None),
            _pt(40_000, 14, 13, 1, include_centers=False),
            _pt(70_000, 18, 16, 2, None),
        ]
        rec = _record(
            actual,
            {
                "partial": {"active": sim_partial},
                "none": {"active": sim_none},
            },
        )
        out = summarize(rec)
        self._assert_identities(out)

        partial = out["arms"]["partial"]
        self.assertEqual(partial["points"][0]["centers_gap"], 0)
        self.assertIsNone(partial["points"][1]["actual_centers"])
        self.assertEqual(partial["points"][1]["sim_centers"], 2)
        self.assertIsNone(partial["points"][1]["centers_gap"])
        self.assertEqual(partial["points"][2]["actual_centers"], 3)
        self.assertIsNone(partial["points"][2]["sim_centers"])
        self.assertIsNone(partial["points"][2]["centers_gap"])
        self.assertEqual(partial["centers_compared"], 1)
        self.assertEqual(partial["centers_missing"], 2)
        self.assertEqual(partial["mae"]["centers"], 0.0)
        # Interval 0: sim has 1->2 (delta +1), actual has 1->None -> actual/gap deltas are None.
        self.assertEqual(partial["intervals"][0]["sim_centers_delta"], 1)
        self.assertIsNone(partial["intervals"][0]["actual_centers_delta"])
        self.assertIsNone(partial["intervals"][0]["centers_gap_delta"])
        # Span: actual has 1->3 (delta +2), sim has 1->None -> sim/gap deltas are None.
        self.assertEqual(partial["span"]["actual_centers_delta"], 2)
        self.assertIsNone(partial["span"]["sim_centers_delta"])
        self.assertIsNone(partial["span"]["centers_gap_delta"])

        none_arm = out["arms"]["none"]
        self.assertIsNone(none_arm["mae"]["centers"])
        self.assertEqual(none_arm["centers_compared"], 0)
        self.assertEqual(none_arm["centers_missing"], 3)

    def test_validation_rejects_mismatched_lengths_and_missing_flag(self) -> None:
        actual = [_pt(10_000, 10, 10, 1, 1), _pt(20_000, 12, 12, 1, 1)]
        # Arm shorter than actual
        with self.assertRaises(ValueError):
            summarize(_record(actual, {"short": {"active": [_pt(10_000, 10, 10, 1, 1)]}}))
        # Arm longer than actual
        with self.assertRaises(ValueError):
            summarize(
                _record(
                    actual,
                    {
                        "long": {
                            "active": [
                                _pt(10_000, 10, 10, 1, 1),
                                _pt(20_000, 12, 12, 1, 1),
                                _pt(30_000, 14, 14, 1, 1),
                            ]
                        }
                    },
                )
            )
        # Non-zero missing metadata
        with self.assertRaises(ValueError):
            summarize(_record(actual, {"bad_missing": {"missing": 1, "active": deepcopy(actual)}}))

    def test_validation_rejects_clock_mismatch_and_non_increasing_clocks(self) -> None:
        actual = [_pt(10_000, 10, 10, 1, 1), _pt(20_000, 12, 12, 1, 1)]
        # Clock mismatch on one point
        with self.assertRaises(ValueError):
            summarize(
                _record(
                    actual,
                    {"drift": {"active": [_pt(10_000, 10, 10, 1, 1), _pt(20_001, 12, 12, 1, 1)]}},
                )
            )
        # Equal timestamps (not strictly increasing)
        dup_t = [_pt(10_000, 10, 10, 1, 1), _pt(10_000, 12, 12, 1, 1)]
        with self.assertRaises(ValueError):
            summarize(_record(dup_t, {"a": {"active": deepcopy(dup_t)}}))
        # Decreasing timestamps
        dec_t = [_pt(20_000, 10, 10, 1, 1), _pt(10_000, 12, 12, 1, 1)]
        with self.assertRaises(ValueError):
            summarize(_record(dec_t, {"a": {"active": deepcopy(dec_t)}}))

    def test_validation_rejects_empty_series_and_bad_containers(self) -> None:
        valid_pt = _pt(10_000, 10, 10, 1, 1)
        bad_records: list[object] = [
            None,
            [],
            "not-a-dict",
            {"arms": {"a": {"active": [valid_pt]}}},
            {"active_actual": [valid_pt]},
            _record([], {"a": {"active": []}}),
            _record([valid_pt], {}),
            _record([valid_pt], {"": {"active": [valid_pt]}}),
            _record([valid_pt], {"a": "not-a-mapping"}),
            _record([valid_pt], {"a": {}}),
            _record([valid_pt], {"a": {"active": []}}),
            _record([valid_pt], {"a": {"active": "bad"}}),
            _record([valid_pt], {"a": {"active": [valid_pt]}}, active_slot=0),
            _record([valid_pt], {"a": {"active": [valid_pt]}}, active_slot=9),
            _record([valid_pt], {"a": {"active": [valid_pt]}}, active_slot=True),
            _record([valid_pt], {"a": {"active": [valid_pt]}}, active_slot=2.0),
            _record([valid_pt], {"a": {"active": [valid_pt]}}, active_slot=None),
        ]
        for bad in bad_records:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    summarize(bad)

    def test_validation_rejects_non_monotonic_created_on_actual_or_arm(self) -> None:
        # Actual decreases
        bad_actual = [_pt(10_000, 20, 20, 1, 1), _pt(20_000, 19, 19, 1, 1)]
        good_sim = [_pt(10_000, 20, 20, 1, 1), _pt(20_000, 22, 20, 1, 1)]
        with self.assertRaises(ValueError):
            summarize(_record(bad_actual, {"a": {"active": good_sim}}))

        # Arm decreases
        good_actual = [_pt(10_000, 20, 20, 1, 1), _pt(20_000, 20, 18, 0, 0)]
        bad_sim = [_pt(10_000, 21, 20, 1, 1), _pt(20_000, 20, 20, 1, 1)]
        with self.assertRaises(ValueError):
            summarize(_record(good_actual, {"a": {"active": bad_sim}}))

        # Flat created with decreasing civilians, military, and centers is valid.
        flat_sim = [_pt(10_000, 20, 20, 5, 3), _pt(20_000, 20, 12, 1, 1)]
        out = summarize(_record(good_actual, {"flat": {"active": flat_sim}}))
        self._assert_identities(out)
        self.assertEqual(out["arms"]["flat"]["intervals"][0]["sim_created_delta"], 0)
        self.assertEqual(out["arms"]["flat"]["intervals"][0]["sim_civilians_delta"], -8)

    def test_validation_non_negative_integers_accepts_float_int_rejects_bool_and_invalid(self) -> None:
        # Integral floats including 0.0, -0.0, 1.0 are accepted and normalized to int.
        actual = [_pt(0.0, 1.0, -0.0, 0.0, 1.0), _pt(60_000.0, 2.0, 2.0, 1.0, 2.0)]
        sim = [_pt(0.0, 1.0, 1.0, 0.0, 1.0), _pt(60_000.0, 3.0, 2.0, 2.0, 1.0)]
        out = summarize(_record(actual, {"f": {"active": sim}}))
        self._assert_identities(out)
        self.assertIs(type(out["world_ms"][0]), int)
        self.assertEqual(out["arms"]["f"]["final"]["created_gap"], 1)
        self.assertEqual(out["arms"]["f"]["final"]["net_loss_gap"], 1)
        self.assertEqual(out["arms"]["f"]["final"]["civilians_gap"], 0)

        bad_values: list[object] = [
            True,
            False,
            -1,
            -1.0,
            1.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            "1",
            [1],
        ]
        for field in ("world_ms", "created", "civilians", "military", "centers"):
            for bad in bad_values:
                with self.subTest(field=field, bad=bad):
                    base_act = _pt(10_000, 5, 5, 1, 1)
                    base_sim = _pt(10_000, 5, 5, 1, 1)
                    base_sim[field] = bad
                    if field == "world_ms":
                        base_act[field] = bad
                    with self.assertRaises(ValueError):
                        summarize(_record([base_act], {"a": {"active": [base_sim]}}))

        # Required fields cannot be None or omitted.
        for field in ("world_ms", "created", "civilians", "military"):
            with self.subTest(missing_required=field):
                act_none = _pt(10_000, 5, 5, 1, 1)
                act_none[field] = None
                with self.assertRaises(ValueError):
                    summarize(_record([act_none], {"a": {"active": [_pt(10_000, 5, 5, 1, 1)]}}))

                sim_omitted = _pt(10_000, 5, 5, 1, 1)
                del sim_omitted[field]
                with self.assertRaises(ValueError):
                    summarize(_record([_pt(10_000, 5, 5, 1, 1)], {"a": {"active": [sim_omitted]}}))


if __name__ == "__main__":
    unittest.main()
