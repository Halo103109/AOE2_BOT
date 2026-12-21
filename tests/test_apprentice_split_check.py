"""Offline synthetic tests for training.apprentice.split_check."""
from __future__ import annotations

from copy import deepcopy
from enum import IntEnum
import json
from pathlib import Path
import random
import unittest

import training.apprentice
from training.apprentice import split_check as sc


class _CustomInt(int):
    pass


class _EnumInt(IntEnum):
    ONE = 1


def _row(
    topic: str = "knight",
    group: str = "g1",
    x: dict | None = None,
    legal: list | None = None,
    label: str = "raid",
) -> dict:
    return {
        "topic": topic,
        "group": group,
        "x": {"riders": 4, "spears": 0, "tc_range": 600} if x is None else x,
        "legal": ["front", "raid", "withdraw"] if legal is None else legal,
        "label": label,
    }


def _panels(train=None, validation=None, final=None) -> dict:
    return {
        "train": [] if train is None else list(train),
        "validation": [] if validation is None else list(validation),
        "final": [] if final is None else list(final),
    }


def _assert_json_roundtrip(test: unittest.TestCase, report: dict) -> dict:
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    decoded = json.loads(encoded)
    test.assertEqual(decoded, report)
    return report


def _error_codes(report: dict) -> set[str]:
    return {e["code"] for e in report["errors"]}


def _warning_codes(report: dict) -> set[str]:
    return {w["code"] for w in report["warnings"]}


class NamespaceAndCleanTests(unittest.TestCase):
    def test_namespace_package_has_no_init(self):
        root = Path(__file__).resolve().parents[1] / "training" / "apprentice"
        self.assertFalse((root / "__init__.py").exists())
        self.assertIsNone(getattr(training.apprentice, "__file__", None))

    def test_clean_multi_topic_shared_match_groups(self):
        panels = _panels(
            train=[
                _row("knight", "m1", {"riders": 4, "spears": 0}, ["raid", "withdraw"], "raid"),
                _row("knight", "m1", {"riders": 4, "spears": 2}, ["raid", "withdraw"], "withdraw"),
                _row("worker", "m1", {"food": 120, "wood": 80, "villagers": 12}, ["food", "wood"], "wood"),
                _row("worker", "m2", {"food": 200, "wood": 50, "villagers": 14}, ["food", "wood"], "wood"),
            ],
            validation=[
                _row("knight", "m3", {"riders": 3, "spears": 1}, ["raid", "withdraw"], "withdraw"),
                _row("worker", "m3", {"food": 150, "wood": 90, "villagers": 13}, ["food", "wood"], "food"),
            ],
            final=[
                _row("knight", "m4", {"riders": 5, "spears": 0}, ["raid", "withdraw"], "raid"),
                _row("worker", "m4", {"food": 90, "wood": 140, "villagers": 11}, ["food", "wood"], "food"),
            ],
        )
        snapshot = deepcopy(panels)
        report = _assert_json_roundtrip(self, sc.audit(panels, strict=True))
        self.assertEqual(panels, snapshot)
        self.assertTrue(report["ok"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["empty_splits"], [])
        self.assertEqual(report["group_leaks"], [])
        self.assertEqual(report["duplicate_trajectories"], [])
        self.assertEqual(report["resampled_trajectories"], [])
        self.assertEqual(report["duplicate_groups"], {})
        self.assertEqual(report["totals"]["rows"], 8)
        self.assertEqual(report["totals"]["valid_rows"], 8)
        self.assertEqual(report["totals"]["groups"], 4)
        self.assertEqual(report["totals"]["topics"], 2)
        self.assertEqual(report["totals"]["shared_groups_across_topics"], 3)
        self.assertEqual(report["topics"]["knight"]["features"], ["riders", "spears"])
        self.assertEqual(report["topics"]["worker"]["features"], ["food", "villagers", "wood"])
        self.assertTrue(report["topics"]["knight"]["schema_consistent"])
        self.assertTrue(report["topics"]["worker"]["schema_consistent"])

    def test_legitimate_gameplay_feature_names_are_allowed(self):
        legit = {
            "food": 100, "wood": 200, "gold": 50, "stone": 0, "age": 2,
            "villagers": 24, "idle_villagers": 1, "riders": 6, "workers": 18,
            "spears": 3, "pikes": 0, "worker_range": 40, "worker_hp": 40,
            "spear_range": 64, "tc_range": 512, "mean_hp": 110, "recent_loss": 12,
            "game_time": 900, "elapsed_s": 900, "pop": 30, "pop_cap": 35,
            "houses": 5, "under_attack": 0, "enemy_visible": 1, "target_hp": 45,
            "target_range": 48, "unit_count": 6, "building_hp": 2400,
            "dx": -12, "dy": 8, "delta_x": -3, "rel_y": 4, "f1": 7, "x1": 9,
            "players": 2, "allies": 1, "enemies": 1, "train_queue": 2,
            "can_train": 1, "garrisoned": 0, "raid_count": 1,
        }
        panels = _panels(
            train=[_row("econ", "g1", legit, ["food", "wood"], "food")],
            validation=[_row("econ", "g2", dict(legit, food=110), ["food", "wood"], "wood")],
            final=[_row("econ", "g3", dict(legit, food=120), ["food", "wood"], "wood")],
        )
        snapshot = deepcopy(panels)
        report = _assert_json_roundtrip(self, sc.audit(panels, strict=True))
        self.assertEqual(panels, snapshot)
        self.assertTrue(report["ok"])
        self.assertEqual(report["errors"], [])


class GroupLeakTests(unittest.TestCase):
    def test_same_topic_group_leak_blocks(self):
        panels = _panels(
            train=[_row("knight", "m1", {"a": 1}, ["go", "stay"], "go")],
            validation=[_row("knight", "m1", {"a": 2}, ["go", "stay"], "stay")],
            final=[_row("knight", "m2", {"a": 3}, ["go", "stay"], "go")],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertFalse(report["ok"])
        self.assertEqual(_error_codes(report), {"group_leak"})
        self.assertEqual(len(report["group_leaks"]), 1)
        leak = report["group_leaks"][0]
        self.assertEqual(leak["group"], "m1")
        self.assertEqual(leak["splits"], ["train", "validation"])
        self.assertEqual(leak["topics_by_split"], {"train": ["knight"], "validation": ["knight"]})
        with self.assertRaisesRegex(ValueError, "group_leak"):
            sc.audit(panels, strict=True)

    def test_cross_topic_group_leak_across_splits_blocks(self):
        panels = _panels(
            train=[_row("worker", "shared_match", {"food": 100}, ["food", "wood"], "food")],
            validation=[_row("knight", "shared_match", {"riders": 4}, ["raid", "withdraw"], "raid")],
            final=[_row("worker", "shared_match", {"food": 200}, ["food", "wood"], "wood")],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertFalse(report["ok"])
        self.assertIn("group_leak", _error_codes(report))
        leak = report["group_leaks"][0]
        self.assertEqual(leak["splits"], ["train", "validation", "final"])
        self.assertEqual(
            leak["topics_by_split"],
            {"train": ["worker"], "validation": ["knight"], "final": ["worker"]},
        )

    def test_group_leak_not_hidden_by_malformed_feature(self):
        panels = _panels(
            train=[_row("knight", "m1", {"a": 1}, ["go"], "go")],
            validation=[_row("knight", "m1", {"a": True}, ["go"], "go")],
            final=[],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertFalse(report["ok"])
        self.assertEqual(_error_codes(report), {"feature_value", "group_leak"})


class ObservationOverlapTests(unittest.TestCase):
    def test_shared_short_observations_and_conflicts_do_not_block(self):
        x_shared = {"age": 1, "villagers": 6}
        x_conflict = {"age": 1, "villagers": 7}
        panels = _panels(
            train=[
                _row("worker", "t1", x_shared, ["food", "wood"], "food"),
                _row("worker", "t1", x_conflict, ["food", "wood"], "food"),
                _row("worker", "t2", {"villagers": 7, "age": 1}, ["wood", "food"], "food"),
                _row("worker", "t2", {"age": 2, "villagers": 18}, ["food", "wood"], "wood"),
            ],
            validation=[
                _row("worker", "v1", x_shared, ["food", "wood"], "food"),
                _row("worker", "v1", x_conflict, ["food", "wood"], "wood"),
                _row("worker", "v2", {"age": 2, "villagers": 22}, ["food", "wood"], "wood"),
            ],
            final=[
                _row("worker", "f1", x_conflict, ["food", "wood"], "food"),
                _row("worker", "f1", {"age": 3, "villagers": 30}, ["food", "wood"], "wood"),
            ],
        )
        snapshot = deepcopy(panels)
        report = _assert_json_roundtrip(self, sc.audit(panels, strict=True))
        self.assertEqual(panels, snapshot)
        self.assertTrue(report["ok"])
        self.assertEqual(report["errors"], [])

        ov = report["observation_overlap"]
        self.assertEqual(ov["cross_split_observations"], 2)
        self.assertEqual(ov["cross_split_rows"], 6)
        self.assertEqual(ov["conflicting_observations"], 1)
        self.assertEqual(ov["conflicting_rows"], 4)

        tv = ov["by_pair"]["train_vs_validation"]
        self.assertEqual(tv["shared_observations"], 2)
        self.assertEqual(tv["left_rows"], 3)
        self.assertEqual(tv["right_rows"], 2)
        self.assertEqual(tv["conflicting_observations"], 1)
        self.assertEqual(tv["left_conflicting_rows"], 2)
        self.assertEqual(tv["right_conflicting_rows"], 1)

        tf = ov["by_pair"]["train_vs_final"]
        self.assertEqual(tf["shared_observations"], 1)
        self.assertEqual(tf["conflicting_observations"], 0)

        vf = ov["by_pair"]["validation_vs_final"]
        self.assertEqual(vf["shared_observations"], 1)
        self.assertEqual(vf["conflicting_observations"], 1)

    def test_within_train_ambiguity_counts_as_cross_split_conflict_when_present_in_val(self):
        x = {"spears": 1, "riders": 4}
        panels = _panels(
            train=[
                _row("knight", "t1", x, ["raid", "withdraw"], "raid"),
                _row("knight", "t1", {"spears": 2, "riders": 4}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "t2", x, ["raid", "withdraw"], "withdraw"),
                _row("knight", "t2", {"spears": 3, "riders": 4}, ["raid", "withdraw"], "withdraw"),
            ],
            validation=[
                _row("knight", "v1", x, ["raid", "withdraw"], "raid"),
                _row("knight", "v1", {"spears": 4, "riders": 4}, ["raid", "withdraw"], "withdraw"),
            ],
            final=[],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertTrue(report["ok"])
        self.assertEqual(report["observation_overlap"]["conflicting_observations"], 1)
        self.assertEqual(report["topics"]["knight"]["within_split_conflicting_observations"], 1)

    def test_different_legal_sets_are_distinct_observations(self):
        panels = _panels(
            train=[_row("knight", "t1", {"riders": 4}, ["raid", "withdraw"], "raid")],
            validation=[_row("knight", "v1", {"riders": 4}, ["front", "withdraw"], "front")],
            final=[],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertTrue(report["ok"])
        self.assertEqual(report["observation_overlap"]["cross_split_observations"], 0)
        self.assertEqual(report["observation_overlap"]["conflicting_observations"], 0)


class TrajectoryDuplicationAndEdgeCaseTests(unittest.TestCase):
    def test_exact_duplicate_trajectory_and_row_ordering_and_interleaving(self):
        r1 = {"riders": 4, "spears": 0}
        r2 = {"riders": 4, "spears": 2}
        r3 = {"riders": 3, "spears": 2}
        panels = _panels(
            train=[
                # Interleaved groups g_a and g_other; g_a has order r1, r2, r3
                _row("knight", "g_a", r1, ["raid", "withdraw"], "raid"),
                _row("knight", "g_other", {"riders": 8, "spears": 0}, ["raid", "withdraw"], "raid"),
                _row("knight", "g_a", r2, ["raid", "withdraw"], "withdraw"),
                _row("knight", "g_other", {"riders": 7, "spears": 1}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "g_a", r3, ["raid", "withdraw"], "withdraw"),
            ],
            validation=[
                # Exact same trajectory under renamed group g_b, shuffled row order & key order!
                _row("knight", "g_b", {"spears": 2, "riders": 3}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "g_b", {"spears": 0, "riders": 4}, ["raid", "withdraw"], "raid"),
                _row("knight", "g_b", {"spears": 2, "riders": 4}, ["raid", "withdraw"], "withdraw"),
            ],
            final=[
                # Same exact order as g_a under g_c
                _row("knight", "g_c", r1, ["raid", "withdraw"], "raid"),
                _row("knight", "g_c", r2, ["raid", "withdraw"], "withdraw"),
                _row("knight", "g_c", r3, ["raid", "withdraw"], "withdraw"),
            ],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertTrue(report["ok"])
        self.assertIn("cross_split_duplicate_trajectory", _warning_codes(report))
        self.assertEqual(len(report["duplicate_trajectories"]), 1)
        dup = report["duplicate_trajectories"][0]
        self.assertEqual(dup["topic"], "knight")
        self.assertEqual(dup["row_count"], 3)
        self.assertEqual(dup["distinct_rows"], 3)
        self.assertEqual(dup["distinct_observations"], 3)
        self.assertFalse(dup["singleton"])
        self.assertTrue(dup["cross_split"])
        self.assertFalse(dup["order_identical"])
        self.assertEqual(
            dup["groups"],
            [
                {"split": "train", "group": "g_a"},
                {"split": "validation", "group": "g_b"},
                {"split": "final", "group": "g_c"},
            ],
        )
        # Reverse lookup by group name
        self.assertEqual(set(report["duplicate_groups"]), {"g_a", "g_b", "g_c"})
        self.assertEqual(
            report["duplicate_groups"]["g_b"][0]["peers"],
            [{"split": "train", "group": "g_a"}, {"split": "final", "group": "g_c"}],
        )
        self.assertEqual(report["resampled_trajectories"], [])

    def test_order_identical_flag_true_when_same_sequence(self):
        panels = _panels(
            train=[
                _row("knight", "g1", {"a": 1}, ["go", "stay"], "go"),
                _row("knight", "g1", {"a": 2}, ["go", "stay"], "stay"),
                _row("knight", "g2", {"a": 1}, ["go", "stay"], "go"),
                _row("knight", "g2", {"a": 2}, ["go", "stay"], "stay"),
            ],
            validation=[],
            final=[],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertTrue(report["ok"])
        self.assertIn("within_split_duplicate_trajectory", _warning_codes(report))
        dup = report["duplicate_trajectories"][0]
        self.assertFalse(dup["cross_split"])
        self.assertTrue(dup["order_identical"])

    def test_cross_topic_identical_rows_are_not_merged(self):
        panels = _panels(
            train=[
                _row("topic_a", "g1", {"v": 1}, ["go", "stay"], "go"),
                _row("topic_a", "g1", {"v": 2}, ["go", "stay"], "stay"),
            ],
            validation=[
                _row("topic_b", "g2", {"v": 1}, ["go", "stay"], "go"),
                _row("topic_b", "g2", {"v": 2}, ["go", "stay"], "stay"),
            ],
            final=[],
        )
        report = _assert_json_roundtrip(self, sc.audit(panels))
        self.assertTrue(report["ok"])
        self.assertEqual(report["duplicate_trajectories"], [])
        self.assertEqual(report["observation_overlap"]["cross_split_observations"], 0)

    def test_within_group_resampling_unique_and_cross_split_resampled_copy(self):
        # Part 1: resampling inside a single unique group is completely clean.
        clean = _panels(
            train=[
                _row("knight", "g1", {"a": 1}, ["go", "stay"], "go"),
                _row("knight", "g1", {"a": 1}, ["go", "stay"], "go"),
                _row("knight", "g1", {"a": 2}, ["go", "stay"], "stay"),
            ],
            validation=[
                _row("knight", "g2", {"a": 5}, ["go", "stay"], "stay"),
                _row("knight", "g2", {"a": 6}, ["go", "stay"], "go"),
            ],
            final=[],
        )
        rep_clean = _assert_json_roundtrip(self, sc.audit(clean))
        self.assertTrue(rep_clean["ok"])
        self.assertEqual(rep_clean["totals"]["within_group_duplicate_rows"], 1)
        self.assertEqual(rep_clean["duplicate_trajectories"], [])
        self.assertEqual(rep_clean["resampled_trajectories"], [])

        # Part 2: resampled copy across splits caught in resampled_trajectories + reverse lookup.
        resampled = _panels(
            train=[
                _row("knight", "g1", {"a": 1}, ["go", "stay"], "go"),
                _row("knight", "g1", {"a": 1}, ["go", "stay"], "go"),
                _row("knight", "g1", {"a": 2}, ["go", "stay"], "stay"),
            ],
            validation=[
                _row("knight", "g2", {"a": 2}, ["go", "stay"], "stay"),
                _row("knight", "g2", {"a": 1}, ["go", "stay"], "go"),
            ],
            final=[],
        )
        rep = _assert_json_roundtrip(self, sc.audit(resampled))
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["duplicate_trajectories"], [])
        self.assertEqual(len(rep["resampled_trajectories"]), 1)
        item = rep["resampled_trajectories"][0]
        self.assertTrue(item["cross_split"])
        self.assertEqual(item["distinct_rows"], 2)
        self.assertEqual(
            item["groups"],
            [
                {"split": "train", "group": "g1", "row_count": 3},
                {"split": "validation", "group": "g2", "row_count": 2},
            ],
        )
        self.assertIn("resampled_duplicate_trajectory", _warning_codes(rep))
        self.assertEqual(rep["duplicate_groups"]["g2"][0]["kind"], "resampled")
        self.assertEqual(
            rep["duplicate_groups"]["g2"][0]["peers"],
            [{"split": "train", "group": "g1"}],
        )

    def test_singletons_and_repeated_single_observation(self):
        # Single-row groups across splits with identical short observation
        panels = _panels(
            train=[_row("open", "g1", {"villagers": 6}, ["food"], "food")],
            validation=[_row("open", "g2", {"villagers": 6}, ["food"], "food")],
            final=[],
        )
        snapshot = deepcopy(panels)
        report = _assert_json_roundtrip(self, sc.audit(panels, strict=True))
        self.assertEqual(panels, snapshot)
        self.assertTrue(report["ok"])
        self.assertIn("singleton_duplicate_trajectory", _warning_codes(report))
        self.assertNotIn("cross_split_duplicate_trajectory", _warning_codes(report))
        dup = report["duplicate_trajectories"][0]
        self.assertTrue(dup["singleton"])
        self.assertTrue(dup["cross_split"])
        self.assertEqual(dup["row_count"], 1)
        self.assertEqual(dup["distinct_observations"], 1)
        self.assertIn("g1", report["duplicate_groups"])
        self.assertIn("g2", report["duplicate_groups"])

        # Repeated single observation ([r1, r1] vs [r1, r1]) is also flagged singleton
        rep_two = _assert_json_roundtrip(self, sc.audit(_panels(
            train=[
                _row("open", "g1", {"villagers": 6}, ["food", "wood"], "food"),
                _row("open", "g1", {"villagers": 6}, ["food", "wood"], "food"),
            ],
            validation=[
                _row("open", "g2", {"villagers": 6}, ["food", "wood"], "food"),
                _row("open", "g2", {"villagers": 6}, ["food", "wood"], "food"),
            ],
            final=[],
        )))
        self.assertTrue(rep_two["ok"])
        self.assertTrue(rep_two["duplicate_trajectories"][0]["singleton"])
        self.assertEqual(rep_two["duplicate_trajectories"][0]["row_count"], 2)
        self.assertEqual(rep_two["duplicate_trajectories"][0]["distinct_observations"], 1)

    def test_empty_splits(self):
        all_empty = _assert_json_roundtrip(self, sc.audit(_panels(), strict=True))
        self.assertTrue(all_empty["ok"])
        self.assertEqual(all_empty["empty_splits"], ["train", "validation", "final"])
        self.assertEqual(all_empty["totals"]["rows"], 0)
        self.assertEqual(all_empty["totals"]["groups"], 0)
        self.assertEqual(len(all_empty["warnings"]), 3)

        only_val = _assert_json_roundtrip(self, sc.audit(_panels(
            validation=[_row("knight", "v1", {"a": 1}, ["go"], "go")]
        ), strict=True))
        self.assertTrue(only_val["ok"])
        self.assertEqual(only_val["empty_splits"], ["train", "final"])
        self.assertEqual(only_val["splits"]["validation"]["valid_rows"], 1)


class SchemaAndMaliciousFieldTests(unittest.TestCase):
    def test_panel_structure_errors(self):
        for bad in (
            None,
            [],
            {"train": [], "validation": []},
            {"train": [], "validation": [], "final": [], "test": []},
            {"train": [], "validation": [], "final": [], 1: []},
            {"train": (), "validation": [], "final": []},
            {"train": [], "validation": None, "final": []},
        ):
            with self.subTest(bad=bad):
                report = _assert_json_roundtrip(self, sc.audit(bad))
                self.assertFalse(report["ok"])
                self.assertIn("panel_structure", _error_codes(report))
                with self.assertRaises(ValueError):
                    sc.audit(bad, strict=True)

    def test_row_schema_and_legal_label_errors(self):
        bad_rows = [
            "not-a-dict",
            {"topic": "t", "group": "g", "x": {"a": 1}, "legal": ["go"]},
            dict(_row(), extra=1),
            dict(_row(), topic=""),
            dict(_row(), topic="  "),
            dict(_row(), topic="knight "),
            dict(_row(), topic="knight\n"),
            dict(_row(), group=""),
            dict(_row(), group=" g1"),
            dict(_row(), group="g1\x00"),
            dict(_row(), x={}),
            dict(_row(), x="bad"),
            dict(_row(), x={123: 1}),
            dict(_row(), x={" ": 1}),
            dict(_row(), legal=[]),
            dict(_row(), legal=("raid",)),
            dict(_row(), legal=["raid", "raid"]),
            dict(_row(), legal=["raid", ""]),
            dict(_row(), legal=["raid", ["nested"]]),
            dict(_row(), legal=["front", "withdraw"], label="raid"),
            dict(_row(), label=""),
            dict(_row(), label=["raid"]),
        ]
        for bad in bad_rows:
            with self.subTest(bad=bad):
                report = _assert_json_roundtrip(self, sc.audit(_panels(train=[bad])))
                self.assertFalse(report["ok"])
                self.assertIn("row_schema", _error_codes(report))

    def test_non_plain_int_feature_values_blocked_and_json_safe(self):
        bad_values = [
            True, False, 1.0, 1.5, float("nan"), float("inf"), float("-inf"),
            "1", None, [1], {"nested": 1}, _CustomInt(2), _EnumInt.ONE, object(),
        ]
        for value in bad_values:
            with self.subTest(value=repr(value)):
                report = _assert_json_roundtrip(
                    self,
                    sc.audit(_panels(train=[_row("knight", "g1", {"riders": value})])),
                )
                self.assertFalse(report["ok"])
                self.assertIn("feature_value", _error_codes(report))

    def test_topic_feature_schema_consistency(self):
        # Reordered keys in same topic: OK
        ok_rep = _assert_json_roundtrip(self, sc.audit(_panels(
            train=[_row("knight", "g1", {"riders": 4, "spears": 1})],
            validation=[_row("knight", "g2", {"spears": 2, "riders": 3})],
            final=[],
        ), strict=True))
        self.assertTrue(ok_rep["ok"])

        # Missing or extra feature column in same topic across splits: BLOCKED
        bad_rep = _assert_json_roundtrip(self, sc.audit(_panels(
            train=[_row("knight", "g1", {"riders": 4, "spears": 1})],
            validation=[_row("knight", "g2", {"riders": 3, "pikes": 1})],
            final=[],
        )))
        self.assertFalse(bad_rep["ok"])
        self.assertIn("feature_schema", _error_codes(bad_rep))
        self.assertFalse(bad_rep["topics"]["knight"]["schema_consistent"])

    def test_forbidden_malicious_feature_names(self):
        malicious = [
            # identity / group / split
            ("group", "identity"), ("group_id", "identity"), ("groupId", "identity"),
            ("match_id", "identity"), ("game_id", "identity"), ("game", "identity"),
            ("replay_id", "identity"), ("split", "identity"), ("panel", "identity"),
            ("fold", "identity"), ("topic", "identity"), ("sha256", "identity"),
            ("is_train", "identity"), ("holdout", "identity"), ("row_index", "identity"),
            ("组号", "identity"),
            # map
            ("map", "map"), ("map_id", "map"), ("map_name", "map"),
            ("layout", "map"), ("scenario", "map"), ("地图", "map"),
            # seed
            ("seed", "seed"), ("map_seed", "seed"), ("rng_seed", "seed"),
            ("random_seed", "seed"), ("rng", "seed"), ("种子", "seed"),
            # seat / slot / player
            ("seat", "seat"), ("seat_no", "seat"), ("seat1", "seat"),
            ("slot", "seat"), ("slot_id", "seat"), ("player_id", "seat"),
            ("player_color", "seat"), ("team_id", "seat"), ("spawn", "seat"),
            ("席位", "seat"),
            # position / raw coordinates
            ("pos_x", "position"), ("posY", "position"), ("position", "position"),
            ("coord_x", "position"), ("tile_y", "position"), ("tc_x", "position"),
            ("raw_x", "position"), ("abs_y", "position"), ("x", "position"),
            ("location", "position"), ("坐标", "position"), ("位置", "position"),
            # object / entity IDs
            ("id", "object_id"), ("uid", "object_id"), ("object_id", "object_id"),
            ("object", "object_id"), ("entity", "object_id"),
            ("unit_id", "object_id"), ("unitId", "object_id"), ("entity_id", "object_id"),
            ("worker_id", "object_id"), ("building_id", "object_id"),
            ("object_no", "object_id"), ("unit_index", "object_id"),
            ("handle", "object_id"), ("对象编号", "object_id"),
            # label / action proxies
            ("label", "label_proxy"), ("label1", "label_proxy"), ("action", "label_proxy"),
            ("action_id", "label_proxy"), ("legal", "label_proxy"), ("y", "label_proxy"),
            ("y_true", "label_proxy"), ("target", "label_proxy"), ("target_y", "label_proxy"),
            ("class", "label_proxy"), ("class_idx", "label_proxy"), ("decision", "label_proxy"),
            ("choice", "label_proxy"), ("teacher_action", "label_proxy"), ("demo", "label_proxy"),
            ("command", "label_proxy"), ("order", "label_proxy"), ("intent", "label_proxy"),
            ("policy", "label_proxy"), ("ground_truth", "label_proxy"),
            ("标签", "label_proxy"), ("动作", "label_proxy"),
        ]
        for feat, expected_cat in malicious:
            with self.subTest(feature=feat):
                row = _row("knight", "g1", {"riders": 4, feat: 1})
                report = _assert_json_roundtrip(self, sc.audit(_panels(train=[row])))
                self.assertFalse(report["ok"])
                found = [e for e in report["errors"] if e["code"] == "forbidden_feature"]
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0]["feature"], feat)
                self.assertEqual(found[0]["category"], expected_cat)
                self.assertEqual(report["splits"]["train"]["valid_rows"], 0)


class RandomizedInvarianceAndMirrorTests(unittest.TestCase):
    def test_multi_seed_row_and_key_shuffle_invariance(self):
        base = _panels(
            train=[
                _row("knight", "t1", {"riders": 4, "spears": 0, "tc_range": 600}, ["raid", "withdraw"], "raid"),
                _row("knight", "t1", {"riders": 4, "spears": 2, "tc_range": 480}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "t2", {"riders": 3, "spears": 1, "tc_range": 500}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "t2", {"riders": 3, "spears": 1, "tc_range": 500}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "t2", {"riders": 3, "spears": 0, "tc_range": 700}, ["raid", "withdraw"], "raid"),
                _row("worker", "t1", {"food": 100, "wood": 80}, ["food", "wood"], "food"),
            ],
            validation=[
                # Exact duplicate of t1 in knight
                _row("knight", "v1", {"riders": 4, "spears": 0, "tc_range": 600}, ["raid", "withdraw"], "raid"),
                _row("knight", "v1", {"riders": 4, "spears": 2, "tc_range": 480}, ["raid", "withdraw"], "withdraw"),
                # Resampled copy of t2 in knight
                _row("knight", "v2", {"riders": 3, "spears": 1, "tc_range": 500}, ["raid", "withdraw"], "withdraw"),
                _row("knight", "v2", {"riders": 3, "spears": 0, "tc_range": 700}, ["raid", "withdraw"], "raid"),
                # Conflicting observation with worker t1
                _row("worker", "v1", {"food": 100, "wood": 80}, ["food", "wood"], "wood"),
            ],
            final=[
                _row("knight", "f1", {"riders": 5, "spears": 0, "tc_range": 800}, ["raid", "withdraw"], "raid"),
                _row("worker", "f1", {"food": 200, "wood": 150}, ["food", "wood"], "wood"),
            ],
        )
        ref = _assert_json_roundtrip(self, sc.audit(base))
        self.assertTrue(ref["ok"])

        for seed in range(10):
            rng = random.Random(20261221 + seed)
            shuffled = {}
            for split, rows in base.items():
                copied = []
                for r in rows:
                    keys = list(r["x"])
                    rng.shuffle(keys)
                    copied.append({
                        "topic": r["topic"],
                        "group": r["group"],
                        "x": {k: r["x"][k] for k in keys},
                        "legal": list(r["legal"]),
                        "label": r["label"],
                    })
                rng.shuffle(copied)
                shuffled[split] = copied
            got = _assert_json_roundtrip(self, sc.audit(shuffled))
            self.assertEqual(got["ok"], ref["ok"])
            self.assertEqual(got["totals"], ref["totals"])
            self.assertEqual(got["observation_overlap"], ref["observation_overlap"])
            self.assertEqual(
                [d["digest"] for d in got["duplicate_trajectories"]],
                [d["digest"] for d in ref["duplicate_trajectories"]],
            )
            self.assertEqual(
                [r["set_digest"] for r in got["resampled_trajectories"]],
                [r["set_digest"] for r in ref["resampled_trajectories"]],
            )
            self.assertEqual(set(got["duplicate_groups"]), set(ref["duplicate_groups"]))

    def test_split_swap_mirror_symmetry(self):
        train_rows = [
            _row("knight", "g_a", {"riders": 4, "spears": 0}, ["raid", "withdraw"], "raid"),
            _row("knight", "g_a", {"riders": 4, "spears": 0}, ["raid", "withdraw"], "raid"),
            _row("knight", "g_a", {"riders": 4, "spears": 2}, ["raid", "withdraw"], "withdraw"),
        ]
        val_rows = [
            _row("knight", "g_b", {"riders": 4, "spears": 0}, ["raid", "withdraw"], "withdraw"),
            _row("knight", "g_b", {"riders": 5, "spears": 0}, ["raid", "withdraw"], "raid"),
        ]
        fwd = _assert_json_roundtrip(self, sc.audit(_panels(train=train_rows, validation=val_rows)))
        rev = _assert_json_roundtrip(self, sc.audit(_panels(train=val_rows, validation=train_rows)))
        self.assertEqual(
            fwd["observation_overlap"]["cross_split_observations"],
            rev["observation_overlap"]["cross_split_observations"],
        )
        self.assertEqual(
            fwd["observation_overlap"]["conflicting_observations"],
            rev["observation_overlap"]["conflicting_observations"],
        )
        p_fwd = fwd["observation_overlap"]["by_pair"]["train_vs_validation"]
        p_rev = rev["observation_overlap"]["by_pair"]["train_vs_validation"]
        self.assertEqual(p_fwd["left_rows"], p_rev["right_rows"])
        self.assertEqual(p_fwd["right_rows"], p_rev["left_rows"])
        self.assertEqual(p_fwd["left_conflicting_rows"], p_rev["right_conflicting_rows"])
        self.assertEqual(p_fwd["right_conflicting_rows"], p_rev["left_conflicting_rows"])


if __name__ == "__main__":
    unittest.main()
