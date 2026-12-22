"""Offline unit tests for tools.net_map_exposure.rank."""

from __future__ import annotations

import copy
import json
from types import MappingProxyType
import unittest

from tools.net_map_exposure import (
    MAX_PRIOR,
    MIN_PRIOR,
    OBSERVATION_WEIGHT,
    PRIOR_DENOMINATOR,
    RECORD_FIELDS,
    VALID_MODES,
    rank,
)


def _rec(
    match_id: str,
    map_name: str,
    *,
    mode: str = "1v1",
    objective: str = "feudal_raid",
    observed: bool = True,
    opportunities: int | None = 1,
) -> dict[str, object]:
    return {
        "match_id": match_id,
        "map": map_name,
        "mode": mode,
        "objective": objective,
        "observed": observed,
        "opportunities": opportunities,
    }


def _priority(prior: int, covered: int, games: int) -> float:
    return (prior + OBSERVATION_WEIGHT * covered) / (
        PRIOR_DENOMINATOR + OBSERVATION_WEIGHT * games
    )


class NetMapExposureTests(unittest.TestCase):
    def test_untried_ordering_and_output_schema(self) -> None:
        priors = {
            "MegaRandom": {"feudal_raid": 2},
            "Arabia": {"feudal_raid": 4},
            "Runestones": {"feudal_raid": 4},
            "Arena": {"feudal_raid": 1},
            "Four Lakes": {"feudal_raid": 3},
            "Islands": {"naval_dock": 4},
            "Black Forest": {},
        }
        got = rank(priors, [], objective="feudal_raid", mode="1v1")

        self.assertEqual(
            [row["map"] for row in got],
            ["Arabia", "Runestones", "Four Lakes", "MegaRandom", "Arena"],
        )
        expected_rows = [
            ("Arabia", 4),
            ("Runestones", 4),
            ("Four Lakes", 3),
            ("MegaRandom", 2),
            ("Arena", 1),
        ]
        for row, (map_name, prior) in zip(got, expected_rows, strict=True):
            self.assertEqual(
                set(row),
                {"map", "prior", "games", "covered", "missing", "untried", "priority"},
            )
            self.assertEqual(row["map"], map_name)
            self.assertIs(type(row["prior"]), int)
            self.assertEqual(row["prior"], prior)
            self.assertEqual(row["games"], 0)
            self.assertEqual(row["covered"], 0)
            self.assertEqual(row["missing"], 0)
            self.assertIs(row["untried"], True)
            self.assertIs(type(row["priority"]), float)
            self.assertEqual(row["priority"], _priority(prior, 0, 0))

        # Determinism independent of priors insertion order and JSON-serializable.
        reversed_priors = dict(reversed(list(priors.items())))
        self.assertEqual(
            rank(reversed_priors, [], objective="feudal_raid", mode="1v1"),
            got,
        )
        self.assertTrue(json.dumps(got, allow_nan=False))

    def test_empty_and_unsupported_objective(self) -> None:
        self.assertEqual(rank({}, [], objective="feudal_raid", mode="1v1"), [])
        priors = {
            "Arabia": {"feudal_raid": 4},
            "Islands": {"naval_dock": 4},
        }
        self.assertEqual(
            rank(priors, [], objective="castle_drop", mode="2v2"),
            [],
        )

    def test_specified_priority_ranking_progression(self) -> None:
        priors = {
            "Arabia": {"feudal_raid": 4},
            "Runestones": {"feudal_raid": 4},
            "Valley": {"feudal_raid": 4},
            "Four Lakes": {"feudal_raid": 3},
            "Gold Rush": {"feudal_raid": 3},
            "Arena": {"feudal_raid": 2},
        }
        history = [
            # Arabia: 1 covered match -> (4+2)/(5+2) = 6/7 (~0.8571)
            _rec("m1", "Arabia", opportunities=3),
            # Runestones: untried -> 4/5 (0.8000)
            # Four Lakes: 1 covered match -> (3+2)/(5+2) = 5/7 (~0.7143)
            _rec("m2", "Four Lakes", opportunities=1),
            # Gold Rush: untried -> 3/5 (0.6000)
            # Valley: 1 observed zero -> 4/7 (~0.5714)
            _rec("m3", "Valley", opportunities=0),
            # Arena: 1 covered match -> (2+2)/(5+2) = 4/7 (~0.5714), ties Valley,
            # both tried so Arena comes before Valley by map name.
            _rec("m4", "Arena", opportunities=2),
        ]
        got = rank(priors, history, objective="feudal_raid", mode="1v1")
        self.assertEqual(
            [row["map"] for row in got],
            ["Arabia", "Runestones", "Four Lakes", "Gold Rush", "Arena", "Valley"],
        )
        expected = {
            "Arabia": (4, 1, 1, 0, False, _priority(4, 1, 1)),
            "Runestones": (4, 0, 0, 0, True, _priority(4, 0, 0)),
            "Four Lakes": (3, 1, 1, 0, False, _priority(3, 1, 1)),
            "Gold Rush": (3, 0, 0, 0, True, _priority(3, 0, 0)),
            "Arena": (2, 1, 1, 0, False, _priority(2, 1, 1)),
            "Valley": (4, 1, 0, 0, False, _priority(4, 0, 1)),
        }
        for row in got:
            self.assertEqual(
                (
                    row["prior"],
                    row["games"],
                    row["covered"],
                    row["missing"],
                    row["untried"],
                    row["priority"],
                ),
                expected[row["map"]],
            )

    def test_exact_tie_prefers_untried_then_map_name(self) -> None:
        # Exact rational ties with games=5 vs untried games=0:
        # prior=4, g=0, c=0 -> 4/5 == prior=4, g=5, c=4 -> 12/15 == prior=2, g=5, c=5 -> 12/15
        priors = {
            "Alpha": {"obj": 4},
            "Beta": {"obj": 2},
            "Zeta": {"obj": 4},
            "Omega": {"obj": 4},
        }
        history = [
            # Alpha: 5 observed games, 4 covered -> 12/15 = 4/5
            _rec("a1", "Alpha", objective="obj", opportunities=1),
            _rec("a2", "Alpha", objective="obj", opportunities=2),
            _rec("a3", "Alpha", objective="obj", opportunities=3),
            _rec("a4", "Alpha", objective="obj", opportunities=4),
            _rec("a5", "Alpha", objective="obj", opportunities=0),
            # Beta: 5 observed games, 5 covered -> 12/15 = 4/5
            _rec("b1", "Beta", objective="obj", opportunities=1),
            _rec("b2", "Beta", objective="obj", opportunities=1),
            _rec("b3", "Beta", objective="obj", opportunities=1),
            _rec("b4", "Beta", objective="obj", opportunities=1),
            _rec("b5", "Beta", objective="obj", opportunities=1),
            # Omega: untried (only missing telemetry) -> 4/5
            _rec("o1", "Omega", objective="obj", observed=False, opportunities=None),
        ]
        got = rank(priors, history, objective="obj", mode="1v1")
        # Untried maps (Omega, Zeta) must precede tried maps (Alpha, Beta)
        # even though Alpha/Beta are alphabetically earlier.
        self.assertEqual(
            [row["map"] for row in got],
            ["Omega", "Zeta", "Alpha", "Beta"],
        )
        self.assertEqual([row["untried"] for row in got], [True, True, False, False])
        for row in got:
            self.assertEqual(row["priority"], 0.8)

        # Also check prior=1, 2, 3 exact ties (g=0 vs g=5).
        for p_untried, p_tried, covered_tried in (
            (1, 1, 1),  # 1/5 == 3/15
            (1, 3, 0),  # 1/5 == 3/15
            (2, 2, 2),  # 2/5 == 6/15
            (2, 4, 1),  # 2/5 == 6/15
            (3, 1, 4),  # 3/5 == 9/15
            (3, 3, 3),  # 3/5 == 9/15
        ):
            with self.subTest(
                p_untried=p_untried, p_tried=p_tried, covered_tried=covered_tried
            ):
                p_map = {"ATried": {"obj": p_tried}, "ZUntried": {"obj": p_untried}}
                h = [
                    _rec(
                        f"m{i}",
                        "ATried",
                        objective="obj",
                        opportunities=1 if i < covered_tried else 0,
                    )
                    for i in range(5)
                ]
                res = rank(p_map, h, objective="obj", mode="1v1")
                self.assertEqual([r["map"] for r in res], ["ZUntried", "ATried"])
                self.assertEqual(res[0]["priority"], res[1]["priority"])

    def test_unobserved_not_counted_as_zero(self) -> None:
        priors = {
            "UnobservedMap": {"feudal_raid": 3},
            "ZeroMap": {"feudal_raid": 3},
            "CleanMap": {"feudal_raid": 3},
        }
        history = [
            _rec("m1", "UnobservedMap", observed=False, opportunities=None),
            _rec("m2", "UnobservedMap", observed=False, opportunities=None),
            _rec("m3", "ZeroMap", observed=True, opportunities=0),
        ]
        got = rank(priors, history, objective="feudal_raid", mode="1v1")
        self.assertEqual(
            [row["map"] for row in got],
            ["CleanMap", "UnobservedMap", "ZeroMap"],
        )
        by_map = {row["map"]: row for row in got}
        self.assertEqual(
            by_map["UnobservedMap"],
            {
                "map": "UnobservedMap",
                "prior": 3,
                "games": 0,
                "covered": 0,
                "missing": 2,
                "untried": True,
                "priority": _priority(3, 0, 0),
            },
        )
        self.assertEqual(
            by_map["ZeroMap"],
            {
                "map": "ZeroMap",
                "prior": 3,
                "games": 1,
                "covered": 0,
                "missing": 0,
                "untried": False,
                "priority": _priority(3, 0, 1),
            },
        )
        self.assertGreater(
            by_map["UnobservedMap"]["priority"], by_map["ZeroMap"]["priority"]
        )

    def test_single_match_many_opportunities_counts_as_one_game(self) -> None:
        priors = {
            "ManyOpp": {"feudal_raid": 3},
            "OneOpp": {"feudal_raid": 3},
        }
        history = [
            _rec("m1", "ManyOpp", opportunities=99),
            _rec("m2", "OneOpp", opportunities=1),
        ]
        got = rank(priors, history, objective="feudal_raid", mode="1v1")
        self.assertEqual([row["map"] for row in got], ["ManyOpp", "OneOpp"])
        self.assertEqual(got[0]["games"], 1)
        self.assertEqual(got[0]["covered"], 1)
        self.assertEqual(got[1]["games"], 1)
        self.assertEqual(got[1]["covered"], 1)
        self.assertEqual(got[0]["priority"], got[1]["priority"])

    def test_other_objectives_and_modes_ignored_in_mixed_history(self) -> None:
        priors = {
            "Arabia": {"feudal_raid": 4, "castle_push": 3},
            "Arena": {"feudal_raid": 2, "castle_push": 4},
            "Four Lakes": {"feudal_raid": 3},
            "Islands": {"naval_dock": 4},
        }
        history = [
            # Target: (feudal_raid, 1v1)
            _rec("m1", "Arabia", mode="1v1", objective="feudal_raid", opportunities=0),
            _rec("m2", "Arabia", mode="1v1", objective="feudal_raid", observed=False, opportunities=None),
            _rec("m3", "Arena", mode="1v1", objective="feudal_raid", opportunities=4),
            _rec("m4", "Arena", mode="1v1", objective="feudal_raid", opportunities=0),
            _rec("m5", "Four Lakes", mode="1v1", objective="feudal_raid", opportunities=7),
            # Other mode (2v2) for same objective -> ignored in 1v1
            _rec("m6", "Arabia", mode="2v2", objective="feudal_raid", opportunities=5),
            _rec("m7", "Four Lakes", mode="2v2", objective="feudal_raid", opportunities=0),
            # Other objectives (including one not listed in priors at all) -> ignored
            _rec("m8", "Arabia", mode="1v1", objective="castle_push", opportunities=10),
            _rec("m9", "Arena", mode="1v1", objective="legacy_probe", opportunities=3),
            _rec("m10", "Islands", mode="1v1", objective="naval_dock", opportunities=2),
            # Known map incompatible with feudal_raid -> not emitted in feudal_raid output
            _rec("m11", "Islands", mode="1v1", objective="feudal_raid", opportunities=0),
        ]

        res_1v1 = rank(priors, history, objective="feudal_raid", mode="1v1")
        # Four Lakes: (3+2)/(5+2) = 5/7 (~0.7143)
        # Arabia: (4+0)/(5+2) = 4/7 (~0.5714), missing=1
        # Arena: (2+2)/(5+4) = 4/9 (~0.4444)
        self.assertEqual(
            res_1v1,
            [
                {
                    "map": "Four Lakes",
                    "prior": 3,
                    "games": 1,
                    "covered": 1,
                    "missing": 0,
                    "untried": False,
                    "priority": _priority(3, 1, 1),
                },
                {
                    "map": "Arabia",
                    "prior": 4,
                    "games": 1,
                    "covered": 0,
                    "missing": 1,
                    "untried": False,
                    "priority": _priority(4, 0, 1),
                },
                {
                    "map": "Arena",
                    "prior": 2,
                    "games": 2,
                    "covered": 1,
                    "missing": 0,
                    "untried": False,
                    "priority": _priority(2, 1, 2),
                },
            ],
        )

        # History order invariance.
        self.assertEqual(
            rank(priors, list(reversed(history)), objective="feudal_raid", mode="1v1"),
            res_1v1,
        )

        # Same history queried for 2v2:
        # Arabia: (4+2)/(5+2) = 6/7 (~0.8571)
        # Four Lakes: (3+0)/(5+2) = 3/7 (~0.4286)
        # Arena: untried -> 2/5 (0.4000)
        res_2v2 = rank(priors, history, objective="feudal_raid", mode="2v2")
        self.assertEqual(
            res_2v2,
            [
                {
                    "map": "Arabia",
                    "prior": 4,
                    "games": 1,
                    "covered": 1,
                    "missing": 0,
                    "untried": False,
                    "priority": _priority(4, 1, 1),
                },
                {
                    "map": "Four Lakes",
                    "prior": 3,
                    "games": 1,
                    "covered": 0,
                    "missing": 0,
                    "untried": False,
                    "priority": _priority(3, 0, 1),
                },
                {
                    "map": "Arena",
                    "prior": 2,
                    "games": 0,
                    "covered": 0,
                    "missing": 0,
                    "untried": True,
                    "priority": _priority(2, 0, 0),
                },
            ],
        )

        # Same history queried for castle_push in 1v1:
        # Arena: untried 4/5 = 0.8; Arabia: (3+2)/(5+2) = 5/7 (~0.7143)
        res_castle = rank(priors, history, objective="castle_push", mode="1v1")
        self.assertEqual([r["map"] for r in res_castle], ["Arena", "Arabia"])
        self.assertEqual(res_castle[0]["games"], 0)
        self.assertEqual(res_castle[1]["games"], 1)
        self.assertEqual(res_castle[1]["covered"], 1)

    def test_input_immutability_and_readonly_containers(self) -> None:
        priors = {
            "Arabia": {"feudal_raid": 4, "castle_push": 3},
            "Arena": {"feudal_raid": 2},
        }
        history = [
            _rec("m1", "Arabia", opportunities=2),
            _rec("m2", "Arena", observed=False, opportunities=None),
        ]
        priors_snap = copy.deepcopy(priors)
        history_snap = copy.deepcopy(history)

        out1 = rank(priors, history, objective="feudal_raid", mode="1v1")
        self.assertEqual(priors, priors_snap)
        self.assertEqual(history, history_snap)

        # Mutating returned rows must not affect subsequent calls or inputs.
        out1[0]["games"] = 999
        out1.append({"map": "Injected"})
        out2 = rank(priors, history, objective="feudal_raid", mode="1v1")
        self.assertEqual(len(out2), 2)
        self.assertEqual(out2[0]["games"], 1)
        self.assertEqual(priors, priors_snap)
        self.assertEqual(history, history_snap)

        # Read-only MappingProxyType and tuple inputs must work directly.
        ro_priors = MappingProxyType(
            {k: MappingProxyType(v) for k, v in priors.items()}
        )
        ro_history = tuple(MappingProxyType(r) for r in history)
        self.assertEqual(
            rank(ro_priors, ro_history, objective="feudal_raid", mode="1v1"),
            out2,
        )

    def test_signature_and_container_type_errors(self) -> None:
        priors = {"Arabia": {"feudal_raid": 4}}
        history = [_rec("m1", "Arabia", opportunities=1)]

        # objective and mode are keyword-only; no win/score/win_rate kwargs accepted.
        with self.assertRaises(TypeError):
            rank(priors, history, "feudal_raid", "1v1")  # type: ignore[misc]
        with self.assertRaises(TypeError):
            rank(priors, history, objective="feudal_raid")  # type: ignore[call-arg]
        for forbidden_kw in ("wins", "losses", "win_rate", "score", "scores"):
            with self.subTest(kw=forbidden_kw), self.assertRaises(TypeError):
                rank(
                    priors,
                    history,
                    objective="feudal_raid",
                    mode="1v1",
                    **{forbidden_kw: 1},  # type: ignore[arg-type]
                )

        # Top-level container and argument type errors.
        for bad_priors in (None, [], "Arabia", 42):
            with self.subTest(bad_priors=bad_priors), self.assertRaises(TypeError):
                rank(bad_priors, [], objective="feudal_raid", mode="1v1")  # type: ignore[arg-type]

        for bad_inner in (None, [4], 4, "feudal_raid"):
            with self.subTest(bad_inner=bad_inner), self.assertRaises(TypeError):
                rank({"Arabia": bad_inner}, [], objective="feudal_raid", mode="1v1")  # type: ignore[dict-item]

        for bad_history in (None, {}, set(), "bad", b"bad", 42, (r for r in history)):
            with self.subTest(bad_history=bad_history), self.assertRaises(TypeError):
                rank(priors, bad_history, objective="feudal_raid", mode="1v1")  # type: ignore[arg-type]

        for bad_item in (None, [], "not-a-dict", 123):
            with self.subTest(bad_item=bad_item), self.assertRaises(TypeError):
                rank(priors, [bad_item], objective="feudal_raid", mode="1v1")  # type: ignore[list-item]

        for bad_obj in (None, 1, ["feudal_raid"]):
            with self.subTest(bad_obj=bad_obj), self.assertRaises(TypeError):
                rank(priors, [], objective=bad_obj, mode="1v1")  # type: ignore[arg-type]

        for bad_mode in (None, 1, ["1v1"]):
            with self.subTest(bad_mode=bad_mode), self.assertRaises(TypeError):
                rank(priors, [], objective="feudal_raid", mode=bad_mode)  # type: ignore[arg-type]

    def test_invalid_priors_and_arguments_rejected(self) -> None:
        valid_priors = {"Arabia": {"feudal_raid": 4}}

        for bad_obj in ("", "   ", "\t\n"):
            with self.subTest(bad_obj=bad_obj), self.assertRaises(ValueError):
                rank(valid_priors, [], objective=bad_obj, mode="1v1")

        for bad_mode in ("", "3v3", "4v4", "1V1", "1v1 ", "ffa"):
            with self.subTest(bad_mode=bad_mode), self.assertRaises(ValueError):
                rank(valid_priors, [], objective="feudal_raid", mode=bad_mode)

        bad_priors_cases: list[tuple[str, dict[object, object]]] = [
            ("empty_map_name", {"": {"feudal_raid": 4}}),
            ("blank_map_name", {"   ": {"feudal_raid": 4}}),
            ("non_str_map_name", {123: {"feudal_raid": 4}}),
            ("empty_obj_name", {"Arabia": {"": 4}}),
            ("blank_obj_name", {"Arabia": {"  ": 4}}),
            ("non_str_obj_name", {"Arabia": {1: 4}}),
            ("prior_zero", {"Arabia": {"feudal_raid": 0}}),
            ("prior_negative", {"Arabia": {"feudal_raid": -1}}),
            ("prior_too_large", {"Arabia": {"feudal_raid": 5}}),
            ("prior_bool_true", {"Arabia": {"feudal_raid": True}}),
            ("prior_bool_false", {"Arabia": {"feudal_raid": False}}),
            ("prior_float", {"Arabia": {"feudal_raid": 3.0}}),
            ("prior_str", {"Arabia": {"feudal_raid": "3"}}),
            ("prior_none", {"Arabia": {"feudal_raid": None}}),
            # Invalid prior on an unrelated objective must still be rejected.
            ("invalid_other_obj_prior", {"Arabia": {"feudal_raid": 4, "other": 5}}),
        ]
        for label, bad_p in bad_priors_cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                rank(bad_p, [], objective="feudal_raid", mode="1v1")  # type: ignore[arg-type]

    def test_invalid_unknown_and_duplicate_history_rejected(self) -> None:
        priors = {
            "Arabia": {"feudal_raid": 4, "castle_push": 3},
            "Arena": {"feudal_raid": 2},
        }

        def with_override(**changes: object) -> dict[str, object]:
            row = _rec("m1", "Arabia", opportunities=1)
            row.update(changes)
            return row

        bad_history_cases: list[tuple[str, list[dict[str, object]]]] = [
            # Unknown maps (both matching and non-matching objective/mode)
            ("unknown_map_target", [_rec("m1", "Black Forest", opportunities=1)]),
            (
                "unknown_map_other_objective",
                [_rec("m1", "Black Forest", objective="other", mode="2v2", opportunities=1)],
            ),
            ("unknown_map_trailing_space", [_rec("m1", "Arabia ", opportunities=1)]),
            # Missing / extra fields (including win/loss/score/win_rate)
            (
                "missing_opportunities",
                [{k: v for k, v in _rec("m1", "Arabia").items() if k != "opportunities"}],
            ),
            (
                "missing_match_id",
                [{k: v for k, v in _rec("m1", "Arabia").items() if k != "match_id"}],
            ),
            ("extra_win_field", [with_override(win=True)]),
            ("extra_loss_field", [with_override(loss=False)]),
            ("extra_score_field", [with_override(score=1250)]),
            ("extra_win_rate_field", [with_override(win_rate=0.75)]),
            ("extra_result_field", [with_override(result="win")]),
            ("extra_unknown_field", [with_override(notes="test")]),
            # Invalid match_id / map / mode / objective
            ("empty_match_id", [with_override(match_id="")]),
            ("blank_match_id", [with_override(match_id="   ")]),
            ("int_match_id", [with_override(match_id=1)]),
            ("empty_map", [with_override(map="")]),
            ("int_map", [with_override(map=1)]),
            ("invalid_mode_3v3", [with_override(mode="3v3")]),
            ("invalid_mode_other_obj", [with_override(objective="other", mode="4v4")]),
            ("int_mode", [with_override(mode=1)]),
            ("empty_objective", [with_override(objective="")]),
            ("blank_objective", [with_override(objective=" \t ")]),
            ("int_objective", [with_override(objective=2)]),
            # Strict bool for observed
            ("observed_int_1", [with_override(observed=1, opportunities=1)]),
            ("observed_int_0", [with_override(observed=0, opportunities=None)]),
            ("observed_none", [with_override(observed=None, opportunities=None)]),
            ("observed_str", [with_override(observed="true", opportunities=1)]),
            # observed=False requires opportunities is None
            ("unobserved_opp_zero", [with_override(observed=False, opportunities=0)]),
            ("unobserved_opp_pos", [with_override(observed=False, opportunities=2)]),
            ("unobserved_opp_false", [with_override(observed=False, opportunities=False)]),
            ("unobserved_opp_str", [with_override(observed=False, opportunities="")]),
            # observed=True requires non-negative strict int
            ("observed_opp_none", [with_override(observed=True, opportunities=None)]),
            ("observed_opp_neg", [with_override(observed=True, opportunities=-1)]),
            ("observed_opp_bool_true", [with_override(observed=True, opportunities=True)]),
            ("observed_opp_bool_false", [with_override(observed=True, opportunities=False)]),
            ("observed_opp_float_zero", [with_override(observed=True, opportunities=0.0)]),
            ("observed_opp_float_pos", [with_override(observed=True, opportunities=2.0)]),
            ("observed_opp_str", [with_override(observed=True, opportunities="1")]),
            # Duplicate match_id (same slice, different map, different objective, different mode)
            (
                "duplicate_exact",
                [
                    _rec("dup", "Arabia", opportunities=1),
                    _rec("dup", "Arabia", opportunities=1),
                ],
            ),
            (
                "duplicate_diff_map",
                [
                    _rec("dup", "Arabia", opportunities=1),
                    _rec("dup", "Arena", opportunities=0),
                ],
            ),
            (
                "duplicate_diff_objective",
                [
                    _rec("dup", "Arabia", objective="feudal_raid", opportunities=1),
                    _rec("dup", "Arabia", objective="castle_push", opportunities=1),
                ],
            ),
            (
                "duplicate_diff_mode",
                [
                    _rec("dup", "Arabia", mode="1v1", opportunities=1),
                    _rec("dup", "Arabia", mode="2v2", opportunities=1),
                ],
            ),
        ]

        for label, bad_history in bad_history_cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                rank(priors, bad_history, objective="feudal_raid", mode="1v1")

    def test_constants_match_contract(self) -> None:
        self.assertEqual(VALID_MODES, ("1v1", "2v2"))
        self.assertEqual((MIN_PRIOR, MAX_PRIOR), (1, 4))
        self.assertEqual((PRIOR_DENOMINATOR, OBSERVATION_WEIGHT), (5, 2))
        self.assertEqual(
            RECORD_FIELDS,
            frozenset(
                {"match_id", "map", "mode", "objective", "observed", "opportunities"}
            ),
        )


if __name__ == "__main__":
    unittest.main()
