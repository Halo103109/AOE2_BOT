from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

from tools.learned_actor import load_actor
from tools.learned_facts import FEATURES
from tools.learned_scores import MODE_GOAL, MODES, SLOTS, UNUSED_SCORE
import tools.xs_basis as xs_basis

FEATURE_BASE = 12100
RECEIPT_GOAL = 12027


def _load_reference_actors():
    return {mode: load_actor(mode) for mode in ("general", "crowd", "lines")}


def _active_feature_indices(actors) -> tuple[int, ...]:
    active = []
    for idx, feat in enumerate(FEATURES):
        used = False
        for actor in actors.values():
            if feat in actor.features[1:]:
                row_idx = actor.features.index(feat)
                if any(w != 0 for w in actor.weights[row_idx]):
                    used = True
                    break
        if used:
            active.append(idx)
    return tuple(active)


def make_fake_run(
    *,
    clear_zero_feature: bool = False,
    invalid_mode_clears_receipt: bool = False,
    perturb_weight: tuple[str, int, int, int] | None = None,
    shift_after_zero: bool = False,
    leak_lines_feature_in: str | None = None,
    wrong_unused_score: int | None = None,
    accumulate_on_existing_scores: bool = False,
    overwrite_last_feature: bool = False,
    reset_skip_goal: int | None = None,
    reset_receipt: int = 1,
    score_receipt: int = 2,
    ignore_receipt_guard: bool = False,
    accept_stale_receipt_2: bool = False,
    score_on_invalid_mode: int | None = None,
    invalid_mode_sets_receipt_2_only: bool = False,
    invalid_mode_touches_score_only: bool = False,
    zero_feature_affects_score: bool = False,
    corrupt_on_reset: tuple[int, int] | None = None,
    corrupt_on_score: tuple[int, int] | None = None,
):
    """Build a fake XS ``run(entry, goals)`` from ``tools.learned_actor`` with optional faults."""
    actors = _load_reference_actors()
    mode_by_id = {mode_id: mode for mode, mode_id in MODES.items()}
    active_indices = _active_feature_indices(actors)
    zero_indices = tuple(i for i in range(len(FEATURES)) if i not in active_indices)
    zero_idx = zero_indices[0]

    def run(entry: str, goals: dict[int, int]) -> dict[int, int]:
        out = dict(goals)
        if entry == "abPpoReset":
            indices = range(len(FEATURES)) if clear_zero_feature else active_indices
            for idx in indices:
                goal = FEATURE_BASE + idx
                if goal == reset_skip_goal:
                    continue
                out[goal] = 0
            out[RECEIPT_GOAL] = reset_receipt
            if corrupt_on_reset is not None:
                out[corrupt_on_reset[0]] = corrupt_on_reset[1]
            return out

        if entry == "abPpoScore":
            receipt = out.get(RECEIPT_GOAL)
            valid_receipt = (
                ignore_receipt_guard
                or receipt == 1
                or (accept_stale_receipt_2 and receipt == 2)
            )
            if not valid_receipt:
                return out
            mode_id = out.get(MODE_GOAL)
            if mode_id not in mode_by_id:
                if score_on_invalid_mode is not None and mode_id == score_on_invalid_mode:
                    mode_id = 1
                else:
                    if invalid_mode_sets_receipt_2_only:
                        out[RECEIPT_GOAL] = 2
                    elif invalid_mode_touches_score_only:
                        out[SLOTS["wait"]] = 0
                    elif invalid_mode_clears_receipt:
                        out[RECEIPT_GOAL] = 0
                    return out

            mode = mode_by_id[mode_id]
            actor = actors[mode]
            action_col = {name: col for col, name in enumerate(actor.actions)}
            unused = UNUSED_SCORE if wrong_unused_score is None else wrong_unused_score

            totals: dict[int, int] = {}
            for action, slot in SLOTS.items():
                col = action_col.get(action)
                if col is None:
                    totals[slot] = unused
                else:
                    bias_val = actor.weights[0][col]
                    if perturb_weight is not None and perturb_weight[:3] == (mode, 0, col):
                        bias_val += perturb_weight[3]
                    if accumulate_on_existing_scores:
                        totals[slot] = out.get(slot, 0) + bias_val
                    else:
                        totals[slot] = bias_val

            for row_idx, feat in enumerate(actor.features[1:], start=1):
                feat_idx = row_idx - 1
                read_idx = feat_idx - 1 if (shift_after_zero and feat_idx > zero_idx) else feat_idx
                if out.get(FEATURE_BASE + read_idx, 0) == 0:
                    continue
                row = actor.weights[row_idx]
                for action, slot in SLOTS.items():
                    col = action_col.get(action)
                    if col is None:
                        continue
                    delta = row[col]
                    if perturb_weight is not None and perturb_weight[:3] == (mode, row_idx, col):
                        delta += perturb_weight[3]
                    if overwrite_last_feature:
                        totals[slot] = actor.weights[0][col] + delta
                    else:
                        totals[slot] += delta

            if leak_lines_feature_in == mode and out.get(FEATURE_BASE + 50, 0) != 0:
                totals[SLOTS["knight"]] += 1
            if zero_feature_affects_score and out.get(FEATURE_BASE + zero_idx, 0) != 0:
                totals[SLOTS["wait"]] += 1

            for slot, val in totals.items():
                out[slot] = val
            out[RECEIPT_GOAL] = score_receipt
            if corrupt_on_score is not None:
                out[corrupt_on_score[0]] = corrupt_on_score[1]
            return out

        raise ValueError(f"unknown XS entry: {entry!r}")

    return run


class XsBasisTests(unittest.TestCase):
    def test_clean_fake_passes_and_returns_json_summary(self) -> None:
        result = xs_basis.audit(make_fake_run())
        roundtrip = json.loads(json.dumps(result))
        self.assertEqual(roundtrip, result)

        self.assertEqual(result["features"], 74)
        self.assertEqual(result["active_features"], 73)
        self.assertEqual(result["skipped_features"], ["foundation_archery-range>=1"])
        self.assertEqual(result["skipped_goals"], [12165])
        self.assertEqual(result["verified_weights"], 220 + 220 + 600)
        self.assertEqual(result["cases"], sum(result["checks"].values()))
        self.assertEqual(result["scores"], result["cases"])
        self.assertEqual(result["resets"], sum(m["cases"] for m in result["modes"].values()))

        self.assertEqual(result["checks"]["zero_input"], 3)
        self.assertEqual(result["checks"]["single_feature"], 3 * 74)
        self.assertEqual(result["checks"]["all_features"], 3)
        self.assertEqual(result["checks"]["complementary"], 6)
        self.assertEqual(result["checks"]["dirty_switch"], 10)
        self.assertEqual(result["checks"]["invalid_mode"], len(xs_basis.INVALID_MODES))
        self.assertEqual(result["checks"]["missing_receipt"], 12)

        for mode, expected_feats, expected_actions, expected_weights in (
            ("general", 43, 5, 220),
            ("crowd", 43, 5, 220),
            ("lines", 74, 8, 600),
        ):
            info = result["modes"][mode]
            self.assertEqual(info["mode_id"], MODES[mode])
            self.assertEqual(info["features"], expected_feats)
            self.assertEqual(info["actions"], expected_actions)
            self.assertEqual(info["verified_weights"], expected_weights)
            self.assertEqual(info["sha256"], load_actor(mode).sha256)

    def test_accepts_optional_zero_feature_clear_and_invalid_mode_receipt_clear(self) -> None:
        for kwargs in (
            {"clear_zero_feature": True},
            {"clear_zero_feature": False},
            {"invalid_mode_clears_receipt": True},
        ):
            with self.subTest(**kwargs):
                res = xs_basis.audit(make_fake_run(**kwargs))
                self.assertEqual(res["verified_weights"], 1040)

    def test_module_independence_and_contract_alignment(self) -> None:
        source_path = Path(xs_basis.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module)
                for alias in node.names:
                    imported.add(alias.name)

        for forbidden in ("tools.learned_actor", "learned_actor", "tools.learned_scores", "learned_scores", "numpy"):
            self.assertNotIn(forbidden, imported)
        for mod in imported:
            self.assertFalse(mod.startswith("tools.xs_"), f"unexpected sibling import: {mod}")

        self.assertEqual(xs_basis.MODE_GOAL, MODE_GOAL)
        self.assertEqual(xs_basis.UNUSED_SCORE, UNUSED_SCORE)
        self.assertEqual(dict(xs_basis.ACTION_SLOTS), SLOTS)
        canonical, _, active, zeros = xs_basis._load_policies()
        self.assertEqual(canonical, FEATURES)
        self.assertEqual(zeros, (65,))
        self.assertEqual(len(active), 73)

    def test_catches_single_bias_and_feature_weight_perturbations(self) -> None:
        cases = [
            ("general", 0, 0, 1),     # bias
            ("crowd", 0, 4, -1),      # wait bias
            ("lines", 0, 7, 1),       # wait bias
            ("general", 1, 2, 1),     # first feature
            ("general", 43, 3, -1),   # last general feature
            ("crowd", 21, 1, 1),      # middle crowd feature
            ("lines", 1, 0, -1),      # first lines feature
            ("lines", 65, 5, 1),      # feature index 64 (before skipped 65)
            ("lines", 66, 0, 1),      # feature index 65 (all-zero foundation_archery-range>=1)
            ("lines", 67, 6, -1),     # feature index 66 (after skipped 65)
            ("lines", 74, 7, 1),      # last feature index 73
        ]
        for mode, row_idx, col_idx, delta in cases:
            with self.subTest(mode=mode, row=row_idx, col=col_idx, delta=delta):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(perturb_weight=(mode, row_idx, col_idx, delta)))

    def test_catches_index_shift_and_cross_mode_feature_leak(self) -> None:
        with self.assertRaises(ValueError):
            xs_basis.audit(make_fake_run(shift_after_zero=True))
        for mode in ("general", "crowd"):
            with self.subTest(leak=mode):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(leak_lines_feature_in=mode))

    def test_catches_unused_slot_and_accumulation_bugs(self) -> None:
        for kwargs in (
            {"wrong_unused_score": 0},
            {"wrong_unused_score": -1},
            {"accumulate_on_existing_scores": True},
            {"overwrite_last_feature": True},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(**kwargs))

    def test_catches_reset_omissions_and_receipt_violations(self) -> None:
        for goal in (12100, 12164, 12166, 12173):
            with self.subTest(reset_skip_goal=goal):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(reset_skip_goal=goal))

        for kwargs in (
            {"reset_receipt": 0},
            {"reset_receipt": 2},
            {"score_receipt": 1},
            {"score_receipt": 0},
            {"ignore_receipt_guard": True},
            {"accept_stale_receipt_2": True},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(**kwargs))

    def test_catches_invalid_mode_false_trigger(self) -> None:
        for bad_mode in (0, -1, 4):
            with self.subTest(bad_mode=bad_mode):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(score_on_invalid_mode=bad_mode))
        for kwargs in (
            {"invalid_mode_sets_receipt_2_only": True},
            {"invalid_mode_touches_score_only": True},
            {"zero_feature_affects_score": True},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(**kwargs))

    def test_catches_external_goal_and_protocol_boundary_corruption(self) -> None:
        for kwargs in (
            {"corrupt_on_reset": (12099, 0)},
            {"corrupt_on_reset": (12000, 3)},
            {"corrupt_on_reset": (12010, 0)},
            {"corrupt_on_reset": (12055, 1)},   # unexpected new goal key
            {"corrupt_on_reset": (12165, 999)}, # arbitrary garbage in all-zero bit
            {"corrupt_on_score": (12174, 0)},
            {"corrupt_on_score": (12018, 9)},
            {"corrupt_on_score": (12000, 2)},
            {"corrupt_on_score": (12100, 9)},
            {"corrupt_on_score": (12055, 1)},   # unexpected new goal key
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    xs_basis.audit(make_fake_run(**kwargs))

    def test_rejects_bad_callback_and_malformed_outputs(self) -> None:
        with self.assertRaises(TypeError):
            xs_basis.audit("not callable")  # type: ignore[arg-type]

        for bad_run in (
            lambda entry, goals: None,  # type: ignore[return-value]
            lambda entry, goals: {},
            lambda entry, goals: {**goals, RECEIPT_GOAL: True},
        ):
            with self.assertRaises(ValueError):
                xs_basis.audit(bad_run)


if __name__ == "__main__":
    unittest.main()
