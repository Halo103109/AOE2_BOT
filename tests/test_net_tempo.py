"""Offline unit tests for tools/net_tempo.py."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from tools.net_tempo import MS_PER_MINUTE, RATE_METRICS, compare, tempo

ROOT = Path(__file__).resolve().parents[1]
ARABIA_SAMPLE = ROOT / "experiments" / "teachers" / "ab-core-060-arabia-01.json"
S0_SAMPLE = ROOT / "experiments" / "native-056" / "s0-checkpoints.json"


def make_player(
    slot,
    *,
    age=0,
    food_total=0.0,
    wood_total=0.0,
    gold_total=0.0,
    stone_total=0.0,
    villagers_created=0,
    civilian_population=None,
    military_population=0,
    kills_vs_players=0,
    lost_to_players=0,
    **extra,
):
    row = {
        "slot": slot,
        "age": age,
        "food_total": food_total,
        "wood_total": wood_total,
        "gold_total": gold_total,
        "stone_total": stone_total,
        "villagers_created": villagers_created,
        "military_population": military_population,
        "kills_vs_players": kills_vs_players,
        "lost_to_players": lost_to_players,
    }
    if civilian_population is not None:
        row["civilian_population"] = civilian_population
    row.update(extra)
    return row


def make_checkpoint(world_ms, players, **extra):
    cp = {"world_ms": world_ms, "players": list(players)}
    cp.update(extra)
    return cp


class PublishedSampleTests(unittest.TestCase):
    def setUp(self):
        self.arabia = json.loads(ARABIA_SAMPLE.read_text(encoding="utf-8"))
        self.checkpoints = self.arabia["checkpoints"]

    def test_arabia_060_tempo_intervals_rates_and_cross_age(self):
        original = deepcopy(self.checkpoints)
        result = tempo(self.checkpoints)
        self.assertEqual(self.checkpoints, original)

        # Must serialize cleanly without NaN/Inf.
        json.dumps(result, allow_nan=False)

        self.assertEqual(result["world_ms"], [469873, 960135, 1449856, 1939660, 2431469])
        self.assertEqual(result["slots"], [1, 2])
        self.assertEqual(result["metrics"], list(RATE_METRICS))
        self.assertEqual(len(result["intervals"]), 4)

        expected_cross_age = [
            (True, [1, 2], [(0, 1, True), (0, 1, True)]),
            (True, [1], [(1, 2, True), (1, 1, False)]),
            (True, [2], [(2, 2, False), (1, 2, True)]),
            (True, [1], [(2, 3, True), (2, 2, False)]),
        ]

        for idx, (interval, (any_cross, cross_slots, slot_ages)) in enumerate(
            zip(result["intervals"], expected_cross_age)
        ):
            cp0, cp1 = self.checkpoints[idx], self.checkpoints[idx + 1]
            dt_ms = cp1["world_ms"] - cp0["world_ms"]
            dt_min = dt_ms / MS_PER_MINUTE
            self.assertEqual(interval["start_ms"], cp0["world_ms"])
            self.assertEqual(interval["end_ms"], cp1["world_ms"])
            self.assertEqual(interval["duration_ms"], dt_ms)
            self.assertAlmostEqual(interval["duration_min"], dt_min, places=12)
            self.assertEqual(interval["cross_age"], any_cross)
            self.assertEqual(interval["cross_age_slots"], cross_slots)

            for p_idx, (p_out, (a0, a1, p_cross)) in enumerate(
                zip(interval["players"], slot_ages)
            ):
                p0, p1 = cp0["players"][p_idx], cp1["players"][p_idx]
                self.assertEqual(p_out["slot"], p0["slot"])
                self.assertEqual(p_out["age_start"], a0)
                self.assertEqual(p_out["age_end"], a1)
                self.assertEqual(p_out["cross_age"], p_cross)
                self.assertAlmostEqual(
                    p_out["food_per_min"],
                    (p1["food_total"] - p0["food_total"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["wood_per_min"],
                    (p1["wood_total"] - p0["wood_total"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["gold_per_min"],
                    (p1["gold_total"] - p0["gold_total"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["stone_per_min"],
                    (p1["stone_total"] - p0["stone_total"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["villagers_created_per_min"],
                    (p1["villagers_created"] - p0["villagers_created"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["military_population_net_per_min"],
                    (p1["military_population"] - p0["military_population"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["kills_per_min"],
                    (p1["kills_vs_players"] - p0["kills_vs_players"]) / dt_min,
                    places=9,
                )
                self.assertAlmostEqual(
                    p_out["losses_per_min"],
                    (p1["lost_to_players"] - p0["lost_to_players"]) / dt_min,
                    places=9,
                )

        # Military population net change is negative when army shrinks (not production).
        self.assertLess(result["intervals"][1]["players"][0]["military_population_net_per_min"], 0.0)
        self.assertLess(result["intervals"][2]["players"][0]["military_population_net_per_min"], 0.0)
        self.assertLess(result["intervals"][2]["players"][1]["military_population_net_per_min"], 0.0)

        # Slot 2 interval 2: villagers_created delta is +28, civilian_population delta is +19.
        dt_min_2 = (1939660 - 1449856) / MS_PER_MINUTE
        slot2_vil_rate = result["intervals"][2]["players"][1]["villagers_created_per_min"]
        self.assertAlmostEqual(slot2_vil_rate, 28 / dt_min_2, places=9)
        self.assertNotAlmostEqual(slot2_vil_rate, 19 / dt_min_2, places=3)

    def test_s0_snapshot_float_integers_supported(self):
        s0 = json.loads(S0_SAMPLE.read_text(encoding="utf-8"))
        result = tempo(s0)
        self.assertEqual(result["world_ms"], [2430664, 2920431])
        self.assertEqual(result["slots"], [1, 2])
        interval = result["intervals"][0]
        self.assertTrue(interval["cross_age"])
        self.assertEqual(interval["cross_age_slots"], [1, 2])
        self.assertEqual(interval["players"][0]["age_start"], 2)
        self.assertEqual(interval["players"][0]["age_end"], 3)
        self.assertLess(interval["players"][0]["military_population_net_per_min"], 0.0)
        self.assertEqual(interval["players"][1]["villagers_created_per_min"], 0.0)


class NoImputationAndSemanticsTests(unittest.TestCase):
    def test_missing_villagers_created_does_not_fall_back_to_civilian_population(self):
        p0 = make_player(1, civilian_population=20, food_total=100)
        p1 = make_player(1, civilian_population=35, food_total=400)
        del p0["villagers_created"]
        del p1["villagers_created"]
        res = tempo([make_checkpoint(0, [p0]), make_checkpoint(60_000, [p1])])
        row = res["intervals"][0]["players"][0]
        self.assertIsNone(row["villagers_created_per_min"])
        self.assertEqual(row["food_per_min"], 300.0)

    def test_missing_pvp_combat_does_not_fall_back_to_kills_or_killed_by_others(self):
        p0 = make_player(1, kills=5, killed_by_others=2)
        p1 = make_player(1, kills=20, killed_by_others=10)
        p0["kills_vs_players"] = None
        del p1["lost_to_players"]
        res = tempo([make_checkpoint(0, [p0]), make_checkpoint(60_000, [p1])])
        row = res["intervals"][0]["players"][0]
        self.assertIsNone(row["kills_per_min"])
        self.assertIsNone(row["losses_per_min"])

    def test_middle_missing_value_not_interpolated_across_neighbors(self):
        cps = [
            make_checkpoint(0, [make_player(1, gold_total=100, food_total=100)]),
            make_checkpoint(60_000, [make_player(1, gold_total=None, food_total=250)]),
            make_checkpoint(120_000, [make_player(1, gold_total=400, food_total=500)]),
        ]
        res = tempo(cps)
        self.assertIsNone(res["intervals"][0]["players"][0]["gold_per_min"])
        self.assertIsNone(res["intervals"][1]["players"][0]["gold_per_min"])
        self.assertEqual(res["intervals"][0]["players"][0]["food_per_min"], 150.0)
        self.assertEqual(res["intervals"][1]["players"][0]["food_per_min"], 250.0)

    def test_missing_age_propagates_unknown_cross_age(self):
        cps_unknown = [
            make_checkpoint(0, [make_player(1, age=0), make_player(2, age=None)]),
            make_checkpoint(60_000, [make_player(1, age=0), make_player(2, age=1)]),
        ]
        res_unknown = tempo(cps_unknown)
        self.assertFalse(res_unknown["intervals"][0]["players"][0]["cross_age"])
        self.assertIsNone(res_unknown["intervals"][0]["players"][1]["cross_age"])
        self.assertIsNone(res_unknown["intervals"][0]["cross_age"])
        self.assertEqual(res_unknown["intervals"][0]["cross_age_slots"], [])

        cps_known_other = [
            make_checkpoint(0, [make_player(1, age=0), make_player(2, age=None)]),
            make_checkpoint(60_000, [make_player(1, age=1), make_player(2, age=1)]),
        ]
        res_known = tempo(cps_known_other)
        self.assertTrue(res_known["intervals"][0]["cross_age"])
        self.assertEqual(res_known["intervals"][0]["cross_age_slots"], [1])


class CompareAndAlignmentTests(unittest.TestCase):
    def test_compare_exact_diff_mae_and_mae_by_slot(self):
        real = [
            make_checkpoint(
                0,
                [
                    make_player(1, age=0, food_total=100, wood_total=50, gold_total=0, stone_total=0,
                                villagers_created=10, military_population=2, kills_vs_players=0, lost_to_players=0),
                    make_player(2, age=0, food_total=100, wood_total=50, gold_total=0, stone_total=0,
                                villagers_created=10, military_population=2, kills_vs_players=0, lost_to_players=0),
                ],
                source="real",
            ),
            make_checkpoint(
                60_000,
                [
                    make_player(1, age=1, food_total=300, wood_total=200, gold_total=60, stone_total=10,
                                villagers_created=12, military_population=6, kills_vs_players=3, lost_to_players=1),
                    make_player(2, age=0, food_total=260, wood_total=170, gold_total=30, stone_total=0,
                                villagers_created=11, military_population=1, kills_vs_players=1, lost_to_players=3),
                ],
                source="real",
            ),
            make_checkpoint(
                180_000,
                [
                    make_player(1, age=1, food_total=900, wood_total=600, gold_total=260, stone_total=50,
                                villagers_created=18, military_population=4, kills_vs_players=7, lost_to_players=5),
                    make_player(2, age=1, food_total=760, wood_total=470, gold_total=130, stone_total=20,
                                villagers_created=15, military_population=5, kills_vs_players=5, lost_to_players=7),
                ],
                source="real",
            ),
        ]
        sim = [
            make_checkpoint(
                0,
                [
                    make_player(1, age=0, food_total=100, wood_total=50, gold_total=0, stone_total=0,
                                villagers_created=10, military_population=2, kills_vs_players=0, lost_to_players=0),
                    make_player(2, age=0, food_total=100, wood_total=50, gold_total=0, stone_total=0,
                                villagers_created=10, military_population=2, kills_vs_players=0, lost_to_players=0),
                ],
                source="sim",
            ),
            make_checkpoint(
                60_000,
                [
                    # Slot 1: +20 food/min, -10 wood/min, +0 gold/min, +5 stone/min,
                    # +1 vil/min, -2 mil/min, +1 kills/min, 0 losses/min
                    make_player(1, age=0, food_total=320, wood_total=190, gold_total=60, stone_total=15,
                                villagers_created=13, military_population=4, kills_vs_players=4, lost_to_players=1),
                    # Slot 2: -10 food/min, +20 wood/min, +10 gold/min, 0 stone/min,
                    # 0 vil/min, +1 mil/min, 0 kills/min, +2 losses/min
                    make_player(2, age=0, food_total=250, wood_total=190, gold_total=40, stone_total=0,
                                villagers_created=11, military_population=2, kills_vs_players=1, lost_to_players=5),
                ],
                source="sim",
            ),
            make_checkpoint(
                180_000,
                [
                    # Over 2 min: real food rate=300, sim delta=560 -> rate=280 -> diff=-20
                    make_player(1, age=1, food_total=880, wood_total=610, gold_total=260, stone_total=55,
                                villagers_created=19, military_population=6, kills_vs_players=8, lost_to_players=5),
                    # Over 2 min: real food rate=250, sim delta=520 -> rate=260 -> diff=+10
                    make_player(2, age=1, food_total=770, wood_total=450, gold_total=160, stone_total=20,
                                villagers_created=17, military_population=4, kills_vs_players=7, lost_to_players=9),
                ],
                source="sim",
            ),
        ]

        out = compare(real, sim)
        self.assertEqual(out["diff_convention"], "sim - real")
        self.assertEqual(out["world_ms"], [0, 60_000, 180_000])
        self.assertEqual(out["slots"], [1, 2])
        self.assertEqual(len(out["intervals"]), 2)

        # Interval 0 diffs
        i0_s1 = out["intervals"][0]["players"][0]
        i0_s2 = out["intervals"][0]["players"][1]
        self.assertTrue(i0_s1["real_cross_age"])
        self.assertFalse(i0_s1["sim_cross_age"])
        self.assertEqual(i0_s1["food_per_min"], 20.0)
        self.assertEqual(i0_s1["wood_per_min"], -10.0)
        self.assertEqual(i0_s1["villagers_created_per_min"], 1.0)
        self.assertEqual(i0_s1["military_population_net_per_min"], -2.0)
        self.assertEqual(i0_s2["food_per_min"], -10.0)
        self.assertEqual(i0_s2["wood_per_min"], 20.0)

        # Interval 1 diffs (2-minute interval)
        i1_s1 = out["intervals"][1]["players"][0]
        i1_s2 = out["intervals"][1]["players"][1]
        self.assertEqual(i1_s1["food_per_min"], -20.0)
        self.assertEqual(i1_s2["food_per_min"], 10.0)
        # Slot 1 military net: real=(4-6)/2=-1.0, sim=(6-4)/2=+1.0 -> diff=+2.0
        self.assertEqual(i1_s1["military_population_net_per_min"], 2.0)

        # MAE across 4 (interval, slot) pairs for food: (|20| + |-10| + |-20| + |10|) / 4 = 15.0
        self.assertEqual(out["mae"]["food_per_min"], 15.0)
        self.assertEqual(out["mae_by_slot"][1]["food_per_min"], 20.0)
        self.assertEqual(out["mae_by_slot"][2]["food_per_min"], 10.0)
        self.assertEqual(out["compared_counts"]["food_per_min"], 4)
        self.assertEqual(out["missing_counts"]["food_per_min"], 0)

    def test_compare_missing_metric_excluded_from_mae_not_imputed(self):
        real = [
            make_checkpoint(0, [make_player(1, food_total=100, stone_total=0)]),
            make_checkpoint(60_000, [make_player(1, food_total=300, stone_total=None)]),
            make_checkpoint(120_000, [make_player(1, food_total=500, stone_total=50)]),
        ]
        sim = [
            make_checkpoint(0, [make_player(1, food_total=100, stone_total=0)]),
            make_checkpoint(60_000, [make_player(1, food_total=330, stone_total=20)]),
            make_checkpoint(120_000, [make_player(1, food_total=540, stone_total=60)]),
        ]
        out = compare(real, sim)
        self.assertEqual(out["mae"]["food_per_min"], 20.0)
        self.assertIsNone(out["mae"]["stone_per_min"])
        self.assertIsNone(out["mae_by_slot"][1]["stone_per_min"])
        self.assertEqual(out["compared_counts"]["stone_per_min"], 0)
        self.assertEqual(out["missing_counts"]["stone_per_min"], 2)

    def test_seat_reordering_aligns_strictly_by_slot(self):
        arabia = json.loads(ARABIA_SAMPLE.read_text(encoding="utf-8"))["checkpoints"]
        reordered = deepcopy(arabia)
        for idx, cp in enumerate(reordered):
            if idx % 2 == 1:
                cp["players"].reverse()

        self.assertEqual(tempo(reordered), tempo(arabia))

        diff = compare(arabia, reordered)
        for metric in RATE_METRICS:
            self.assertEqual(diff["mae"][metric], 0.0)
            for interval in diff["intervals"]:
                for p in interval["players"]:
                    self.assertEqual(p[metric], 0.0)

    def test_supports_varied_player_counts(self):
        for slot_list in ([1], [1, 2, 3], [1, 2, 3, 4], list(range(1, 9)), [2, 5, 8]):
            real = [
                make_checkpoint(
                    0,
                    [make_player(s, food_total=100 * s, military_population=s) for s in slot_list],
                ),
                make_checkpoint(
                    120_000,
                    [
                        make_player(s, food_total=100 * s + 240 * s, military_population=s + 2)
                        for s in reversed(slot_list)
                    ],
                ),
            ]
            sim = [
                make_checkpoint(
                    0,
                    [make_player(s, food_total=100 * s, military_population=s) for s in reversed(slot_list)],
                ),
                make_checkpoint(
                    120_000,
                    [
                        make_player(s, food_total=100 * s + 260 * s, military_population=s + 2)
                        for s in slot_list
                    ],
                ),
            ]
            t = tempo(real)
            self.assertEqual(t["slots"], sorted(slot_list))
            self.assertEqual([p["slot"] for p in t["intervals"][0]["players"]], sorted(slot_list))

            c = compare(real, sim)
            self.assertEqual(c["slots"], sorted(slot_list))
            for p_row in c["intervals"][0]["players"]:
                self.assertAlmostEqual(p_row["food_per_min"], 10.0 * p_row["slot"], places=9)


class ValidationTests(unittest.TestCase):
    def _valid_pair(self):
        return [
            make_checkpoint(60_000, [make_player(1, age=0, food_total=100, villagers_created=5, military_population=2, kills_vs_players=1, lost_to_players=1)]),
            make_checkpoint(120_000, [make_player(1, age=1, food_total=400, villagers_created=8, military_population=1, kills_vs_players=2, lost_to_players=1)]),
        ]

    def test_type_errors(self):
        for bad in (None, {}, "checkpoints", b"bytes", 42, {1, 2}):
            with self.assertRaises(TypeError):
                tempo(bad)

        with self.assertRaises(TypeError):
            tempo([[], make_checkpoint(60_000, [make_player(1)])])

        for bad_ms in (60_000.0, "60000", True, False):
            cps = self._valid_pair()
            cps[0]["world_ms"] = bad_ms
            with self.assertRaises(TypeError):
                tempo(cps)

        for bad_players in ({}, "players", 123):
            cps = self._valid_pair()
            cps[0]["players"] = bad_players
            with self.assertRaises(TypeError):
                tempo(cps)

        cps = self._valid_pair()
        cps[0]["players"] = ["not-a-dict"]
        with self.assertRaises(TypeError):
            tempo(cps)

        for bad_slot in (1.0, "1", True, False):
            cps = self._valid_pair()
            cps[0]["players"][0]["slot"] = bad_slot
            with self.assertRaises(TypeError):
                tempo(cps)

        for field in (
            "age",
            "food_total",
            "wood_total",
            "gold_total",
            "stone_total",
            "villagers_created",
            "military_population",
            "kills_vs_players",
            "lost_to_players",
        ):
            for bad_val in (True, False, "10", [10], {"v": 10}):
                cps = self._valid_pair()
                cps[0]["players"][0][field] = bad_val
                with self.assertRaises(TypeError):
                    tempo(cps)

        cps = self._valid_pair()
        cps[0]["source"] = 123
        with self.assertRaises(TypeError):
            tempo(cps)

        cps = self._valid_pair()
        cps[0]["replay_used"] = 1
        with self.assertRaises(TypeError):
            tempo(cps)

    def test_missing_structural_fields(self):
        with self.assertRaises(ValueError):
            tempo([])
        with self.assertRaises(ValueError):
            tempo([make_checkpoint(0, [make_player(1)])])

        for key in ("world_ms", "players"):
            cps = self._valid_pair()
            del cps[0][key]
            with self.assertRaises(ValueError):
                tempo(cps)

            cps = self._valid_pair()
            cps[0][key] = None
            with self.assertRaises(ValueError):
                tempo(cps)

        cps = self._valid_pair()
        cps[0]["players"] = []
        with self.assertRaises(ValueError):
            tempo(cps)

        cps = self._valid_pair()
        del cps[0]["players"][0]["slot"]
        with self.assertRaises(ValueError):
            tempo(cps)

        cps = self._valid_pair()
        cps[0]["players"][0]["slot"] = None
        with self.assertRaises(ValueError):
            tempo(cps)

    def test_abnormal_clocks(self):
        # Negative world_ms
        cps = self._valid_pair()
        cps[0]["world_ms"] = -1
        with self.assertRaises(ValueError):
            tempo(cps)

        # Duplicate world_ms
        cps = self._valid_pair()
        cps[1]["world_ms"] = cps[0]["world_ms"]
        with self.assertRaises(ValueError):
            tempo(cps)

        # Reversed world_ms
        cps = self._valid_pair()
        cps[0]["world_ms"], cps[1]["world_ms"] = 120_000, 60_000
        with self.assertRaises(ValueError):
            tempo(cps)

        # Zero start clock is valid
        cps = self._valid_pair()
        cps[0]["world_ms"] = 0
        res = tempo(cps)
        self.assertEqual(res["intervals"][0]["duration_ms"], 120_000)

    def test_negative_nonfinite_and_invalid_numeric_values(self):
        for bad_slot in (0, -1):
            cps = self._valid_pair()
            cps[0]["players"][0]["slot"] = bad_slot
            cps[1]["players"][0]["slot"] = bad_slot
            with self.assertRaises(ValueError):
                tempo(cps)

        for field in (
            "food_total",
            "wood_total",
            "gold_total",
            "stone_total",
            "villagers_created",
            "military_population",
            "kills_vs_players",
            "lost_to_players",
        ):
            for bad_val in (-1, -0.001, float("nan"), float("inf"), float("-inf")):
                cps = self._valid_pair()
                cps[0]["players"][0][field] = bad_val
                with self.assertRaises(ValueError):
                    tempo(cps)

        for int_field in ("age", "villagers_created", "kills_vs_players", "lost_to_players"):
            cps = self._valid_pair()
            cps[0]["players"][0][int_field] = 1.5
            with self.assertRaises(ValueError):
                tempo(cps)

        for bad_age in (-1, 4, float("nan"), float("inf")):
            cps = self._valid_pair()
            cps[0]["players"][0]["age"] = bad_age
            with self.assertRaises(ValueError):
                tempo(cps)

    def test_cross_match_detection_cumulative_regression_and_metadata(self):
        # Every cumulative counter decreasing across checkpoints is rejected.
        for field in (
            "age",
            "food_total",
            "wood_total",
            "gold_total",
            "stone_total",
            "villagers_created",
            "kills_vs_players",
            "lost_to_players",
        ):
            cps = [
                make_checkpoint(
                    0,
                    [
                        make_player(
                            1,
                            age=2,
                            food_total=500,
                            wood_total=500,
                            gold_total=500,
                            stone_total=500,
                            villagers_created=20,
                            kills_vs_players=10,
                            lost_to_players=10,
                        )
                    ],
                ),
                make_checkpoint(
                    60_000,
                    [
                        make_player(
                            1,
                            age=2,
                            food_total=600,
                            wood_total=600,
                            gold_total=600,
                            stone_total=600,
                            villagers_created=25,
                            kills_vs_players=12,
                            lost_to_players=12,
                        )
                    ],
                ),
            ]
            cps[1]["players"][0][field] = cps[0]["players"][0][field] - 1
            with self.assertRaises(ValueError):
                tempo(cps)

        # Cumulative regression across a missing (None) middle checkpoint is still caught.
        cps_gap = [
            make_checkpoint(0, [make_player(1, food_total=500, age=2)]),
            make_checkpoint(60_000, [make_player(1, food_total=None, age=None)]),
            make_checkpoint(120_000, [make_player(1, food_total=450, age=2)]),
        ]
        with self.assertRaises(ValueError):
            tempo(cps_gap)

        cps_age_gap = [
            make_checkpoint(0, [make_player(1, age=2)]),
            make_checkpoint(60_000, [make_player(1, age=None)]),
            make_checkpoint(120_000, [make_player(1, age=1)]),
        ]
        with self.assertRaises(ValueError):
            tempo(cps_age_gap)

        # Checkpoint metadata mismatch (cross-match)
        for key, v0, v1 in (
            ("match_id", "m1", "m2"),
            ("build", 188329, 188330),
            ("seed", 101, 202),
            ("map", "Arabia", "Arena"),
            ("source", "real", "sim"),
        ):
            cps = self._valid_pair()
            cps[0][key] = v0
            cps[1][key] = v1
            with self.assertRaises(ValueError):
                tempo(cps)

            # Present in one checkpoint, absent in another
            cps_half = self._valid_pair()
            cps_half[0][key] = v0
            with self.assertRaises(ValueError):
                tempo(cps_half)

        # Player identity metadata mismatch (cross-match or swapped seats)
        for key, v0, v1 in (
            ("ai", "AB-Core 0.6.0", "DE AI"),
            ("civilization", "Byzantines", "Franks"),
            ("team", 1, 2),
        ):
            cps = self._valid_pair()
            cps[0]["players"][0][key] = v0
            cps[1]["players"][0][key] = v1
            with self.assertRaises(ValueError):
                tempo(cps)

        # Replay data explicitly rejected
        cps_replay = self._valid_pair()
        cps_replay[0]["replay_used"] = True
        with self.assertRaises(ValueError):
            tempo(cps_replay)

        cps_kind_replay = self._valid_pair()
        cps_kind_replay[0]["kind"] = "replay"
        cps_kind_replay[1]["kind"] = "replay"
        with self.assertRaises(ValueError):
            tempo(cps_kind_replay)

    def test_slot_mismatch_duplicate_and_compare_strict_checks(self):
        # Duplicate slot in same checkpoint
        dup = [
            make_checkpoint(0, [make_player(1), make_player(1)]),
            make_checkpoint(60_000, [make_player(1), make_player(2)]),
        ]
        with self.assertRaises(ValueError):
            tempo(dup)

        # Slot set changes across checkpoints
        changed = [
            make_checkpoint(0, [make_player(1), make_player(2)]),
            make_checkpoint(60_000, [make_player(1), make_player(3)]),
        ]
        with self.assertRaises(ValueError):
            tempo(changed)

        # Compare: clock mismatch (1 ms difference)
        real = self._valid_pair()
        sim = self._valid_pair()
        sim[1]["world_ms"] += 1
        with self.assertRaises(ValueError):
            compare(real, sim)

        # Compare: different number of checkpoints
        sim_extra = self._valid_pair() + [
            make_checkpoint(180_000, [make_player(1, age=1, food_total=800, villagers_created=12, kills_vs_players=3, lost_to_players=2)])
        ]
        with self.assertRaises(ValueError):
            compare(real, sim_extra)

        # Compare: slot mismatch
        sim_slot = [
            make_checkpoint(60_000, [make_player(2, age=0, food_total=100)]),
            make_checkpoint(120_000, [make_player(2, age=1, food_total=400)]),
        ]
        with self.assertRaises(ValueError):
            compare(real, sim_slot)

        # Compare: source separation enforcement
        real_tagged_sim = [dict(cp, source="sim") for cp in self._valid_pair()]
        sim_tagged_sim = [dict(cp, source="sim") for cp in self._valid_pair()]
        real_tagged_real = [dict(cp, source="real") for cp in self._valid_pair()]
        sim_tagged_native = [dict(cp, source="native") for cp in self._valid_pair()]

        with self.assertRaises(ValueError):
            compare(real_tagged_sim, sim_tagged_sim)
        with self.assertRaises(ValueError):
            compare(real_tagged_real, sim_tagged_native)
        with self.assertRaises(ValueError):
            compare(real_tagged_real, real_tagged_real)
        with self.assertRaises(ValueError):
            compare(real_tagged_sim, self._valid_pair())
        with self.assertRaises(ValueError):
            compare(self._valid_pair(), sim_tagged_native)


if __name__ == "__main__":
    unittest.main()
