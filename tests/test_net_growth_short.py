"""Offline unit tests for tools.net_growth_short."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from types import MappingProxyType
import unittest

from tools import net_tempo
from tools.net_growth_short import (
    CUMULATIVE_FIELDS,
    IDLE_RATE_METHOD_INTERVAL,
    IDLE_RATE_METHOD_SPAN_PIECEWISE,
    MS_PER_MINUTE,
    MS_PER_SECOND,
    NOTES,
    SCHEMA,
    STOCK_FIELDS,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_070 = ROOT / "experiments" / "teachers" / "ab-net-070-arabia-01.json"
SAMPLE_071 = ROOT / "experiments" / "teachers" / "ab-net-071-arabia-01.json"


def _player(
    slot: object,
    *,
    age: object = 0,
    food_total: object = 0.0,
    wood_total: object = 0.0,
    gold_total: object = 0.0,
    stone_total: object = 0.0,
    villagers_created: object = 0,
    villager_idle_seconds: object = 0.0,
    civilian_population: object = 0,
    military_population: object = 0,
    omit: tuple[str, ...] = (),
    **extra: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "slot": slot,
        "age": age,
        "food_total": food_total,
        "wood_total": wood_total,
        "gold_total": gold_total,
        "stone_total": stone_total,
        "villagers_created": villagers_created,
        "villager_idle_seconds": villager_idle_seconds,
        "civilian_population": civilian_population,
        "military_population": military_population,
    }
    for key in omit:
        row.pop(key, None)
    row.update(extra)
    return row


def _cp(world_ms: object, players: object, **extra: object) -> dict[str, object]:
    out: dict[str, object] = {"world_ms": world_ms, "players": players}
    out.update(extra)
    return out


class PublishedMatchTests(unittest.TestCase):
    def _assert_matches_raw(self, checkpoints: list[dict[str, object]]) -> dict[str, object]:
        original = deepcopy(checkpoints)
        out = summarize(checkpoints)
        self.assertEqual(checkpoints, original)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        self.assertEqual(out["schema"], SCHEMA)
        self.assertEqual(out["checkpoint_count"], len(checkpoints))
        self.assertEqual(out["interval_count"], len(checkpoints) - 1)
        self.assertEqual(out["extrapolated_checkpoints"], 0)
        self.assertEqual(out["world_ms"], [cp["world_ms"] for cp in checkpoints])
        self.assertEqual(out["field_kinds"]["cumulative"], list(CUMULATIVE_FIELDS))
        self.assertEqual(out["field_kinds"]["stock"], list(STOCK_FIELDS))
        self.assertEqual(out["notes"], NOTES)

        tempo_out = net_tempo.tempo(checkpoints)
        self.assertEqual(out["slots"], tempo_out["slots"])

        for seat_idx, seat in enumerate(out["seats"]):
            slot = seat["slot"]
            self.assertEqual(slot, out["slots"][seat_idx])
            intervals = seat["intervals"]
            self.assertEqual(len(intervals), len(checkpoints) - 1)

            for iv_idx, iv in enumerate(intervals):
                cp0, cp1 = checkpoints[iv_idx], checkpoints[iv_idx + 1]
                p0 = next(p for p in cp0["players"] if p["slot"] == slot)
                p1 = next(p for p in cp1["players"] if p["slot"] == slot)
                dt_ms = cp1["world_ms"] - cp0["world_ms"]
                dt_s = dt_ms / MS_PER_SECOND
                dt_min = dt_ms / MS_PER_MINUTE

                self.assertEqual(iv["index"], iv_idx)
                self.assertEqual(iv["start_ms"], cp0["world_ms"])
                self.assertEqual(iv["end_ms"], cp1["world_ms"])
                self.assertEqual(iv["duration_ms"], dt_ms)
                self.assertAlmostEqual(iv["duration_s"], dt_s, places=12)
                self.assertAlmostEqual(iv["duration_min"], dt_min, places=12)

                created_d = p1["villagers_created"] - p0["villagers_created"]
                civ_d = p1["civilian_population"] - p0["civilian_population"]
                mil_d = p1["military_population"] - p0["military_population"]
                idle_d = p1["villager_idle_seconds"] - p0["villager_idle_seconds"]
                mean_civ = (p0["civilian_population"] + p1["civilian_population"]) / 2.0
                vil_sec = mean_civ * dt_s

                self.assertEqual(iv["villagers_created_delta"], created_d)
                self.assertAlmostEqual(
                    iv["villagers_created_per_min"], created_d / dt_min, places=9
                )
                for res in ("food", "wood", "gold", "stone"):
                    res_d = p1[f"{res}_total"] - p0[f"{res}_total"]
                    self.assertAlmostEqual(iv[f"{res}_delta"], res_d, places=9)
                    self.assertAlmostEqual(iv[f"{res}_per_min"], res_d / dt_min, places=9)

                self.assertEqual(iv["civilian_population_start"], p0["civilian_population"])
                self.assertEqual(iv["civilian_population_end"], p1["civilian_population"])
                self.assertEqual(iv["civilian_population_net_delta"], civ_d)
                self.assertAlmostEqual(
                    iv["civilian_population_net_per_min"], civ_d / dt_min, places=9
                )
                self.assertEqual(iv["military_population_start"], p0["military_population"])
                self.assertEqual(iv["military_population_end"], p1["military_population"])
                self.assertEqual(iv["military_population_net_delta"], mil_d)
                self.assertAlmostEqual(
                    iv["military_population_net_per_min"], mil_d / dt_min, places=9
                )

                self.assertEqual(iv["villager_loss_residual"], created_d - civ_d)
                self.assertEqual(iv["villager_loss_lower_bound"], max(0, created_d - civ_d))
                self.assertAlmostEqual(
                    iv["villager_loss_lower_bound_per_min"],
                    max(0, created_d - civ_d) / dt_min,
                    places=9,
                )

                self.assertAlmostEqual(iv["villager_idle_seconds_delta"], idle_d, places=9)
                self.assertAlmostEqual(iv["civilian_population_endpoint_mean"], mean_civ, places=12)
                self.assertAlmostEqual(iv["villager_seconds_est"], vil_sec, places=9)
                self.assertAlmostEqual(
                    iv["idle_seconds_per_100_villager_seconds_est"],
                    (idle_d * 100.0) / vil_sec,
                    places=9,
                )
                self.assertTrue(iv["idle_rate_is_estimate"])
                self.assertEqual(iv["idle_rate_method"], IDLE_RATE_METHOD_INTERVAL)
                self.assertIsNone(iv["idle_rate_missing_reason"])

                # Cross-check shared per-minute metrics against tools.net_tempo.
                tempo_row = next(
                    r for r in tempo_out["intervals"][iv_idx]["players"] if r["slot"] == slot
                )
                for key in (
                    "food_per_min",
                    "wood_per_min",
                    "gold_per_min",
                    "stone_per_min",
                    "villagers_created_per_min",
                    "military_population_net_per_min",
                ):
                    self.assertAlmostEqual(iv[key], tempo_row[key], places=12)

            span = seat["span"]
            self.assertEqual(span["start_ms"], checkpoints[0]["world_ms"])
            self.assertEqual(span["end_ms"], checkpoints[-1]["world_ms"])
            self.assertEqual(
                span["duration_ms"], sum(iv["duration_ms"] for iv in intervals)
            )
            self.assertEqual(
                span["villagers_created_delta"],
                sum(iv["villagers_created_delta"] for iv in intervals),
            )
            self.assertEqual(
                span["villager_loss_residual"],
                sum(iv["villager_loss_residual"] for iv in intervals),
            )
            self.assertAlmostEqual(
                span["villager_idle_seconds_delta"],
                sum(iv["villager_idle_seconds_delta"] for iv in intervals),
                places=9,
            )
            self.assertAlmostEqual(
                span["villager_seconds_est"],
                sum(iv["villager_seconds_est"] for iv in intervals),
                places=9,
            )
            self.assertTrue(span["idle_rate_is_estimate"])
            expected_method = (
                IDLE_RATE_METHOD_INTERVAL
                if len(intervals) == 1
                else IDLE_RATE_METHOD_SPAN_PIECEWISE
            )
            self.assertEqual(span["idle_rate_method"], expected_method)

        return out

    def test_ab_net_071_early_ending_three_checkpoints(self) -> None:
        doc = json.loads(SAMPLE_071.read_text(encoding="utf-8"))
        out = self._assert_matches_raw(doc["checkpoints"])

        # Early-ending match has exactly 3 observed checkpoints and 2 intervals; never 4.
        self.assertEqual(out["world_ms"], [484996, 975213, 1465438])
        self.assertEqual(out["checkpoint_count"], 3)
        self.assertEqual(out["interval_count"], 2)
        self.assertEqual(out["extrapolated_checkpoints"], 0)

        seat1, seat2 = out["seats"]
        self.assertEqual(seat1["slot"], 1)
        self.assertEqual(seat2["slot"], 2)

        # Spot-check real match villager loss lower bounds against published counters.
        self.assertEqual(seat1["intervals"][0]["villager_loss_lower_bound"], 1)
        self.assertEqual(seat1["intervals"][1]["villager_loss_lower_bound"], 8)
        self.assertEqual(seat1["span"]["villager_loss_lower_bound"], 9)
        self.assertEqual(seat2["intervals"][0]["villager_loss_lower_bound"], 2)
        self.assertEqual(seat2["intervals"][1]["villager_loss_lower_bound"], 0)
        self.assertEqual(seat2["span"]["villager_loss_lower_bound"], 2)

        # Spot-check age-up detection: seat 2 reaches Castle Age in interval 1, seat 1 stays Feudal.
        self.assertFalse(seat1["intervals"][1]["cross_age"])
        self.assertTrue(seat2["intervals"][1]["cross_age"])

    def test_ab_net_070_four_checkpoints_and_two_checkpoint_prefix(self) -> None:
        doc = json.loads(SAMPLE_070.read_text(encoding="utf-8"))
        out = self._assert_matches_raw(doc["checkpoints"])

        self.assertEqual(out["world_ms"], [487075, 977608, 1467615, 1957480])
        self.assertEqual(out["checkpoint_count"], 4)
        self.assertEqual(out["interval_count"], 3)

        seat1, seat2 = out["seats"]
        # Seat 1 boomed with 0 losses; military dipped by 1 in interval 2.
        self.assertEqual(seat1["span"]["villager_loss_lower_bound"], 0)
        self.assertEqual(seat1["intervals"][2]["civilian_population_net_delta"], 41)
        self.assertEqual(seat1["intervals"][2]["military_population_net_delta"], -1)
        # Seat 2 lost both civilians (-9) and military (-16) while still creating 19 villagers.
        self.assertEqual(seat2["intervals"][2]["villagers_created_delta"], 19)
        self.assertEqual(seat2["intervals"][2]["civilian_population_net_delta"], -9)
        self.assertEqual(seat2["intervals"][2]["military_population_net_delta"], -16)
        self.assertEqual(seat2["intervals"][2]["villager_loss_lower_bound"], 28)
        self.assertEqual(seat2["span"]["villager_loss_lower_bound"], 32)

        # Same interface works on the minimal 2-checkpoint prefix (1 interval).
        prefix = self._assert_matches_raw(doc["checkpoints"][:2])
        self.assertEqual(prefix["checkpoint_count"], 2)
        self.assertEqual(prefix["interval_count"], 1)
        for seat in prefix["seats"]:
            self.assertEqual(seat["span"]["idle_rate_method"], IDLE_RATE_METHOD_INTERVAL)
            iv_without_index = {k: v for k, v in seat["intervals"][0].items() if k != "index"}
            self.assertEqual(seat["span"], iv_without_index)


class SyntheticSemanticsTests(unittest.TestCase):
    def test_cumulative_vs_stock_and_exact_millisecond_rates(self) -> None:
        # Non-round duration: 123,456 ms.
        cps = [
            _cp(
                100_000,
                [
                    _player(
                        1,
                        age=1,
                        food_total=500.5,
                        wood_total=300.0,
                        gold_total=100.0,
                        stone_total=0.0,
                        villagers_created=20.0,  # integral float accepted
                        villager_idle_seconds=10.0,
                        civilian_population=20.0,
                        military_population=15.0,
                    )
                ],
            ),
            _cp(
                223_456,
                [
                    _player(
                        1,
                        age=1,
                        food_total=1100.5,
                        wood_total=600.0,
                        gold_total=250.0,
                        stone_total=50.0,
                        villagers_created=30,
                        villager_idle_seconds=22.3456,
                        civilian_population=15,  # stock drops by 5 while 10 created
                        military_population=5,  # stock drops by 10
                    )
                ],
            ),
        ]

        out = summarize(cps)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        iv = out["seats"][0]["intervals"][0]

        dt_ms = 123_456
        self.assertEqual(iv["duration_ms"], dt_ms)
        self.assertAlmostEqual(iv["duration_s"], dt_ms / 1000.0, places=12)
        self.assertAlmostEqual(iv["duration_min"], dt_ms / 60_000.0, places=12)

        # Cumulative villagers_created (+10) is distinct from stock civilian_population (-5).
        self.assertEqual(iv["villagers_created_delta"], 10)
        self.assertAlmostEqual(
            iv["villagers_created_per_min"], (10 * 60_000) / dt_ms, places=12
        )
        self.assertEqual(iv["civilian_population_net_delta"], -5)
        self.assertAlmostEqual(
            iv["civilian_population_net_per_min"], (-5 * 60_000) / dt_ms, places=12
        )
        self.assertEqual(iv["military_population_net_delta"], -10)
        self.assertAlmostEqual(
            iv["military_population_net_per_min"], (-10 * 60_000) / dt_ms, places=12
        )

        # Villager loss lower bound: 10 created - (-5 net civilian) = 15.
        self.assertEqual(iv["villager_loss_residual"], 15)
        self.assertEqual(iv["villager_loss_lower_bound"], 15)
        self.assertAlmostEqual(
            iv["villager_loss_lower_bound_per_min"], (15 * 60_000) / dt_ms, places=12
        )

        # Resources per minute and total.
        self.assertAlmostEqual(iv["food_per_min"], (600.0 * 60_000) / dt_ms, places=12)
        self.assertAlmostEqual(iv["wood_per_min"], (300.0 * 60_000) / dt_ms, places=12)
        self.assertAlmostEqual(iv["gold_per_min"], (150.0 * 60_000) / dt_ms, places=12)
        self.assertAlmostEqual(iv["stone_per_min"], (50.0 * 60_000) / dt_ms, places=12)
        self.assertAlmostEqual(iv["resources_total_delta"], 1100.0, places=12)
        self.assertAlmostEqual(
            iv["resources_total_per_min"], (1100.0 * 60_000) / dt_ms, places=12
        )

        # Idle estimate: endpoint mean = (20 + 15) / 2 = 17.5 civilians.
        self.assertAlmostEqual(iv["civilian_population_endpoint_mean"], 17.5, places=12)
        expected_vs = 17.5 * (dt_ms / 1000.0)
        self.assertAlmostEqual(iv["villager_seconds_est"], expected_vs, places=12)
        self.assertAlmostEqual(
            iv["idle_seconds_per_100_villager_seconds_est"],
            (12.3456 * 100.0) / expected_vs,
            places=12,
        )
        self.assertTrue(iv["idle_rate_is_estimate"])
        self.assertIsNone(iv["idle_rate_missing_reason"])

    def test_negative_villager_loss_residual_clamps_lower_bound_at_zero(self) -> None:
        # E.g. fishing ships / trade carts added or enemy villagers converted:
        # civilian_population grows by +8 while only +3 villagers were created.
        cps = [
            _cp(0, [_player(1, villagers_created=10, civilian_population=10)]),
            _cp(60_000, [_player(1, villagers_created=13, civilian_population=18)]),
        ]
        iv = summarize(cps)["seats"][0]["intervals"][0]
        self.assertEqual(iv["villager_loss_residual"], -5)
        self.assertEqual(iv["villager_loss_lower_bound"], 0)
        self.assertEqual(iv["villager_loss_lower_bound_per_min"], 0.0)

    def test_stock_can_drop_to_zero_and_recover(self) -> None:
        cps = [
            _cp(0, [_player(1, villagers_created=10, civilian_population=10, military_population=8)]),
            _cp(60_000, [_player(1, villagers_created=10, civilian_population=0, military_population=0)]),
            _cp(120_000, [_player(1, villagers_created=14, civilian_population=4, military_population=6)]),
        ]
        seat = summarize(cps)["seats"][0]
        self.assertEqual(seat["intervals"][0]["civilian_population_net_delta"], -10)
        self.assertEqual(seat["intervals"][0]["military_population_net_delta"], -8)
        self.assertEqual(seat["intervals"][0]["villager_loss_lower_bound"], 10)
        self.assertEqual(seat["intervals"][1]["civilian_population_net_delta"], 4)
        self.assertEqual(seat["intervals"][1]["military_population_net_delta"], 6)
        self.assertEqual(seat["intervals"][1]["villager_loss_lower_bound"], 0)

    def test_non_contiguous_interleaved_seats_and_seat_isolation(self) -> None:
        cps_a = [
            _cp(
                10_000,
                [
                    _player(7, food_total=100, villagers_created=5, civilian_population=5, villager_idle_seconds=1.0),
                    _player(2, food_total=200, villagers_created=10, civilian_population=10, villager_idle_seconds=2.0),
                    _player(5, food_total=300, villagers_created=15, civilian_population=15, villager_idle_seconds=3.0),
                ],
            ),
            _cp(
                70_000,
                [
                    _player(5, food_total=600, villagers_created=18, civilian_population=18, villager_idle_seconds=6.0),
                    _player(7, food_total=250, villagers_created=7, civilian_population=6, villager_idle_seconds=4.0),
                    _player(2, food_total=500, villagers_created=14, civilian_population=14, villager_idle_seconds=8.0),
                ],
            ),
            _cp(
                130_000,
                [
                    _player(2, food_total=900, villagers_created=20, civilian_population=19, villager_idle_seconds=11.0),
                    _player(5, food_total=900, villagers_created=20, civilian_population=20, villager_idle_seconds=9.0),
                    _player(7, food_total=450, villagers_created=10, civilian_population=8, villager_idle_seconds=7.0),
                ],
            ),
        ]

        out_a = summarize(cps_a)
        self.assertEqual(out_a["slots"], [2, 5, 7])
        self.assertEqual([s["slot"] for s in out_a["seats"]], [2, 5, 7])

        seat2, seat5, seat7 = out_a["seats"]
        self.assertAlmostEqual(seat2["intervals"][0]["food_per_min"], 300.0)
        self.assertEqual(seat2["intervals"][0]["villagers_created_delta"], 4)
        self.assertAlmostEqual(seat5["intervals"][0]["food_per_min"], 300.0)
        self.assertEqual(seat5["intervals"][0]["villagers_created_delta"], 3)
        self.assertAlmostEqual(seat7["intervals"][0]["food_per_min"], 150.0)
        self.assertEqual(seat7["intervals"][0]["villagers_created_delta"], 2)
        self.assertEqual(seat7["intervals"][0]["villager_loss_lower_bound"], 1)

        # Perturbing opponent seats (5 and 7) must not change seat 2's output at all.
        cps_b = deepcopy(cps_a)
        for cp in cps_b:
            for p in cp["players"]:
                if p["slot"] in (5, 7):
                    p["food_total"] += 9999.0
                    p["villager_idle_seconds"] += 50.0
        out_b = summarize(cps_b)
        self.assertEqual(out_b["seats"][0], out_a["seats"][0])

    def test_zero_denominator_idle_rate_explicitly_missing(self) -> None:
        # Both endpoints have 0 civilians; one seat has 0 idle delta, another has positive idle delta.
        cps = [
            _cp(
                0,
                [
                    _player(1, civilian_population=0, villager_idle_seconds=5.0),
                    _player(2, civilian_population=0, villager_idle_seconds=5.0),
                    _player(3, civilian_population=0, villager_idle_seconds=0.0),
                ],
            ),
            _cp(
                60_000,
                [
                    _player(1, civilian_population=0, villager_idle_seconds=5.0),
                    _player(2, civilian_population=0, villager_idle_seconds=12.5),
                    _player(3, civilian_population=10, villager_idle_seconds=15.0),
                ],
            ),
        ]
        out = summarize(cps)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        for seat_idx in (0, 1):
            iv = out["seats"][seat_idx]["intervals"][0]
            sp = out["seats"][seat_idx]["span"]
            for seg in (iv, sp):
                self.assertEqual(seg["civilian_population_endpoint_mean"], 0.0)
                self.assertEqual(seg["villager_seconds_est"], 0.0)
                self.assertIsNone(seg["idle_seconds_per_100_villager_seconds_est"])
                self.assertTrue(seg["idle_rate_is_estimate"])
                self.assertEqual(seg["idle_rate_missing_reason"], "zero_denominator")

        # Seat 3 goes 0 -> 10 civilians: mean = 5.0, denominator = 300.0 villager-seconds -> 5.0 per 100.
        iv3 = out["seats"][2]["intervals"][0]
        self.assertEqual(iv3["civilian_population_endpoint_mean"], 5.0)
        self.assertEqual(iv3["villager_seconds_est"], 300.0)
        self.assertAlmostEqual(iv3["idle_seconds_per_100_villager_seconds_est"], 5.0, places=12)
        self.assertIsNone(iv3["idle_rate_missing_reason"])

    def test_zero_denominator_in_one_interval_but_nonzero_span(self) -> None:
        cps = [
            _cp(0, [_player(1, civilian_population=0, villager_idle_seconds=0.0)]),
            _cp(60_000, [_player(1, civilian_population=0, villager_idle_seconds=0.0)]),
            _cp(120_000, [_player(1, civilian_population=20, villager_idle_seconds=30.0)]),
        ]
        seat = summarize(cps)["seats"][0]
        self.assertIsNone(seat["intervals"][0]["idle_seconds_per_100_villager_seconds_est"])
        self.assertEqual(seat["intervals"][0]["idle_rate_missing_reason"], "zero_denominator")
        # Interval 1: mean 10 * 60s = 600 vs -> 30 / 600 * 100 = 5.0.
        self.assertAlmostEqual(
            seat["intervals"][1]["idle_seconds_per_100_villager_seconds_est"], 5.0, places=12
        )
        # Span: piecewise sum = 0 + 600 = 600 vs -> 30 / 600 * 100 = 5.0.
        self.assertAlmostEqual(seat["span"]["villager_seconds_est"], 600.0, places=12)
        self.assertAlmostEqual(
            seat["span"]["idle_seconds_per_100_villager_seconds_est"], 5.0, places=12
        )
        self.assertIsNone(seat["span"]["idle_rate_missing_reason"])

    def test_missing_metric_fields_propagate_without_imputation(self) -> None:
        cps = [
            _cp(
                0,
                [
                    _player(
                        1,
                        food_total=100.0,
                        wood_total=50.0,
                        gold_total=0.0,
                        stone_total=0.0,
                        villagers_created=10,
                        civilian_population=10,
                        military_population=2,
                        omit=("villager_idle_seconds", "age"),
                    ),
                    _player(
                        2,
                        food_total=100.0,
                        wood_total=50.0,
                        gold_total=0.0,
                        stone_total=0.0,
                        villagers_created=10,
                        civilian_population=0,
                        military_population=0,
                        omit=("villager_idle_seconds",),
                    ),
                ],
            ),
            _cp(
                60_000,
                [
                    _player(
                        1,
                        food_total=400.0,
                        wood_total=200.0,
                        gold_total=60.0,
                        stone_total=None,
                        villagers_created=14,
                        villager_idle_seconds=25.0,
                        civilian_population=None,
                        military_population=5,
                        age=None,
                    ),
                    _player(
                        2,
                        food_total=250.0,
                        wood_total=100.0,
                        gold_total=0.0,
                        stone_total=0.0,
                        villagers_created=10,
                        civilian_population=0,
                        military_population=0,
                        omit=("villager_idle_seconds",),
                    ),
                ],
            ),
        ]
        out = summarize(cps)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        iv1 = out["seats"][0]["intervals"][0]
        # Available fields still computed accurately.
        self.assertAlmostEqual(iv1["food_per_min"], 300.0)
        self.assertAlmostEqual(iv1["wood_per_min"], 150.0)
        self.assertAlmostEqual(iv1["gold_per_min"], 60.0)
        self.assertEqual(iv1["villagers_created_delta"], 4)
        self.assertEqual(iv1["military_population_net_delta"], 3)
        # Missing fields produce None without imputation.
        self.assertIsNone(iv1["stone_delta"])
        self.assertIsNone(iv1["stone_per_min"])
        self.assertIsNone(iv1["resources_total_delta"])
        self.assertIsNone(iv1["resources_total_per_min"])
        self.assertIsNone(iv1["civilian_population_net_delta"])
        self.assertIsNone(iv1["villager_loss_residual"])
        self.assertIsNone(iv1["villager_loss_lower_bound"])
        self.assertIsNone(iv1["villager_idle_seconds_delta"])
        self.assertIsNone(iv1["idle_seconds_per_100_villager_seconds_est"])
        self.assertEqual(iv1["idle_rate_missing_reason"], "missing_input")
        self.assertIsNone(iv1["age_start"])
        self.assertIsNone(iv1["age_end"])
        self.assertIsNone(iv1["cross_age"])

        # Seat 2: both idle input missing AND zero denominator.
        iv2 = out["seats"][1]["intervals"][0]
        self.assertEqual(iv2["villager_seconds_est"], 0.0)
        self.assertIsNone(iv2["idle_seconds_per_100_villager_seconds_est"])
        self.assertEqual(
            iv2["idle_rate_missing_reason"], "missing_input_and_zero_denominator"
        )

    def test_readonly_tuple_and_mapping_proxy_and_negative_zero_normalization(self) -> None:
        cps = (
            MappingProxyType(
                {
                    "world_ms": 0,
                    "players": (
                        MappingProxyType(
                            _player(
                                1,
                                food_total=-0.0,
                                villager_idle_seconds=-0.0,
                                civilian_population=5,
                            )
                        ),
                    ),
                }
            ),
            MappingProxyType(
                {
                    "world_ms": 60_000,
                    "players": (
                        MappingProxyType(
                            _player(
                                1,
                                food_total=-0.0,
                                villager_idle_seconds=-0.0,
                                civilian_population=5,
                            )
                        ),
                    ),
                }
            ),
        )
        out = summarize(cps)
        iv = out["seats"][0]["intervals"][0]
        self.assertFalse(math.copysign(1.0, iv["food_delta"]) < 0)
        self.assertFalse(math.copysign(1.0, iv["villager_idle_seconds_delta"]) < 0)
        self.assertFalse(
            math.copysign(1.0, iv["idle_seconds_per_100_villager_seconds_est"]) < 0
        )


class ValidationTests(unittest.TestCase):
    def test_rejects_fewer_than_two_checkpoints_and_bad_containers(self) -> None:
        for bad in ([], [_cp(0, [_player(1)])], {}, "checkpoints", 123, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(bad)

    def test_rejects_zero_duration_out_of_order_and_invalid_world_ms(self) -> None:
        p = [_player(1)]
        cases = [
            ("zero_duration", [_cp(1000, p), _cp(1000, p)]),
            ("descending", [_cp(2000, p), _cp(1000, p)]),
            ("out_of_order_third", [_cp(1000, p), _cp(3000, p), _cp(2000, p)]),
            ("negative_ms", [_cp(-1, p), _cp(1000, p)]),
            ("float_ms", [_cp(0.0, p), _cp(1000, p)]),
            ("bool_ms", [_cp(False, p), _cp(True, p)]),
            ("missing_ms", [{"players": p}, _cp(1000, p)]),
            ("none_ms", [_cp(None, p), _cp(1000, p)]),
        ]
        for name, cps in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                summarize(cps)

    def test_rejects_slot_violations_and_missing_players(self) -> None:
        cases = [
            ("missing_players", [{"world_ms": 0}, _cp(1000, [_player(1)])]),
            ("empty_players", [_cp(0, []), _cp(1000, [])]),
            ("players_not_list", [_cp(0, {1: _player(1)}), _cp(1000, {1: _player(1)})]),
            ("missing_slot", [_cp(0, [_player(1, omit=("slot",))]), _cp(1000, [_player(1)])]),
            ("zero_slot", [_cp(0, [_player(0)]), _cp(1000, [_player(0)])]),
            ("negative_slot", [_cp(0, [_player(-1)]), _cp(1000, [_player(-1)])]),
            ("bool_slot", [_cp(0, [_player(True)]), _cp(1000, [_player(True)])]),
            ("float_slot", [_cp(0, [_player(1.0)]), _cp(1000, [_player(1.0)])]),
            ("duplicate_slot", [_cp(0, [_player(1), _player(1)]), _cp(1000, [_player(1), _player(2)])]),
            ("slot_set_mismatch", [_cp(0, [_player(1), _player(2)]), _cp(1000, [_player(1), _player(3)])]),
            ("slot_dropped", [_cp(0, [_player(1), _player(2)]), _cp(1000, [_player(1)])]),
        ]
        for name, cps in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                summarize(cps)

    def test_rejects_decreasing_cumulative_fields_including_across_gap(self) -> None:
        for field in (
            "food_total",
            "wood_total",
            "gold_total",
            "stone_total",
            "villagers_created",
            "villager_idle_seconds",
            "age",
        ):
            with self.subTest(field=field, kind="direct"):
                cps = [
                    _cp(0, [_player(1, **{field: 2})]),
                    _cp(60_000, [_player(1, **{field: 1})]),
                ]
                with self.assertRaises(ValueError):
                    summarize(cps)

            with self.subTest(field=field, kind="across_missing"):
                cps = [
                    _cp(0, [_player(1, **{field: 2})]),
                    _cp(60_000, [_player(1, **{field: None})]),
                    _cp(120_000, [_player(1, **{field: 1})]),
                ]
                with self.assertRaises(ValueError):
                    summarize(cps)

    def test_rejects_negative_non_finite_bool_and_non_integer_values(self) -> None:
        float_fields = (
            "food_total",
            "wood_total",
            "gold_total",
            "stone_total",
            "villager_idle_seconds",
        )
        for field in float_fields:
            for bad in (-0.1, math.nan, math.inf, -math.inf, True, "10"):
                with self.subTest(field=field, bad=bad):
                    cps = [
                        _cp(0, [_player(1, **{field: bad})]),
                        _cp(60_000, [_player(1)]),
                    ]
                    with self.assertRaises(ValueError):
                        summarize(cps)

        int_fields = ("villagers_created", "civilian_population", "military_population")
        for field in int_fields:
            for bad in (-1, 1.5, math.nan, math.inf, True, "5"):
                with self.subTest(field=field, bad=bad):
                    cps = [
                        _cp(0, [_player(1, **{field: bad})]),
                        _cp(60_000, [_player(1)]),
                    ]
                    with self.assertRaises(ValueError):
                        summarize(cps)

        # Invalid age values.
        for bad_age in (-1, 4, 1.5, True, "1"):
            with self.subTest(bad_age=bad_age):
                cps = [_cp(0, [_player(1, age=bad_age)]), _cp(60_000, [_player(1, age=1)])]
                with self.assertRaises(ValueError):
                    summarize(cps)

    def test_rejects_cross_match_or_seat_swap_metadata_and_replay(self) -> None:
        cases = [
            (
                "player_ai_changed",
                [
                    _cp(0, [_player(1, ai="AB-NetI")]),
                    _cp(60_000, [_player(1, ai="DE AI")]),
                ],
            ),
            (
                "player_civ_changed",
                [
                    _cp(0, [_player(1, civilization="Byzantines")]),
                    _cp(60_000, [_player(1, civilization="Franks")]),
                ],
            ),
            (
                "checkpoint_match_id_changed",
                [
                    _cp(0, [_player(1)], match_id="m1"),
                    _cp(60_000, [_player(1)], match_id="m2"),
                ],
            ),
            (
                "replay_used_true",
                [
                    _cp(0, [_player(1)], replay_used=True),
                    _cp(60_000, [_player(1)], replay_used=True),
                ],
            ),
            (
                "kind_replay",
                [
                    _cp(0, [_player(1)], kind="replay"),
                    _cp(60_000, [_player(1)], kind="replay"),
                ],
            ),
        ]
        for name, cps in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                summarize(cps)

    def test_rejects_overflow_to_infinity(self) -> None:
        cps = [
            _cp(0, [_player(1, food_total=0.0)]),
            _cp(1, [_player(1, food_total=1e305)]),
        ]
        with self.assertRaises(ValueError):
            summarize(cps)


if __name__ == "__main__":
    unittest.main()
