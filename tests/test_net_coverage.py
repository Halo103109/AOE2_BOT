"""Unit tests for tools.net_coverage (pure stdlib, synthetic observations only)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

from tools import net_coverage as cov

SOURCE = Path(cov.__file__)


def obs(
    own: tuple[int, int, int, int] = (0, 0, 0, 0),
    enemy: tuple[int, int, int, int] = (0, 0, 0, 0),
    upgrades: tuple[int, int, int] = (0, 0, 0),
    castle: int = 0,
) -> tuple[int, ...]:
    return (*own, *enemy, *upgrades, castle)


class NetCoverageMetricsTests(unittest.TestCase):
    def test_identical_sets_have_zero_tvd_full_overlap_and_zero_uncovered(self) -> None:
        rows = [
            obs((0, 2, 0, 0), (0, 0, 0, 0), (0, 0, 0), 0),
            obs((4, 0, 6, 0), (0, 3, 0, 0), (8, 0, 0), 8),
            obs((15, 0, 0, 2), (5, 0, 15, 0), (8, 8, 8), 8),
        ]
        report = cov.summarize(rows, [list(r) for r in reversed(rows)])

        self.assertEqual(report["schema"], cov.SCHEMA)
        self.assertEqual(report["dimensions"], list(cov.FEATURE_NAMES))
        self.assertEqual(report["reference"], report["field"])
        self.assertEqual(report["reference"]["samples"], 3)
        self.assertEqual(report["reference"]["distinct_rows"], 3)

        self.assertEqual(report["reference"]["age"]["feudal_count"], 1)
        self.assertEqual(report["reference"]["age"]["castle_count"], 2)
        self.assertAlmostEqual(report["reference"]["age"]["feudal_rate"], 1 / 3)
        self.assertAlmostEqual(report["reference"]["age"]["castle_rate"], 2 / 3)

        self.assertEqual(report["reference"]["enemy_lines"]["empty_count"], 1)
        self.assertEqual(report["reference"]["enemy_lines"]["single_line_count"], 1)
        self.assertEqual(report["reference"]["enemy_lines"]["multi_line_count"], 1)
        self.assertAlmostEqual(report["reference"]["enemy_lines"]["empty_rate"], 1 / 3)
        self.assertAlmostEqual(report["reference"]["enemy_lines"]["single_line_rate"], 1 / 3)
        self.assertAlmostEqual(report["reference"]["enemy_lines"]["multi_line_rate"], 1 / 3)

        self.assertEqual(report["reference"]["troop_cap"]["any_count"], 1)
        self.assertEqual(report["reference"]["troop_cap"]["own_count"], 1)
        self.assertEqual(report["reference"]["troop_cap"]["enemy_count"], 1)
        self.assertAlmostEqual(report["reference"]["troop_cap"]["any_rate"], 1 / 3)

        for name in cov.FEATURE_NAMES:
            self.assertEqual(report["per_dimension_tvd"][name], 0.0)
        self.assertEqual(report["tvd_summary"]["mean"], 0.0)
        self.assertEqual(report["tvd_summary"]["max"], 0.0)
        self.assertEqual(report["tvd_summary"]["max_dimensions"], list(cov.FEATURE_NAMES))

        self.assertEqual(report["exact_overlap"]["matched_field_rows"], 3)
        self.assertEqual(report["exact_overlap"]["field_row_rate"], 1.0)
        self.assertEqual(report["exact_overlap"]["matched_distinct_combinations"], 3)
        self.assertEqual(report["exact_overlap"]["distinct_combination_rate"], 1.0)

        self.assertEqual(report["coarse_buckets"]["uncovered_field_rows"], 0)
        self.assertEqual(report["coarse_buckets"]["uncovered_row_rate"], 0.0)
        self.assertEqual(report["coarse_buckets"]["uncovered_distinct_buckets"], 0)
        self.assertEqual(report["coarse_buckets"]["uncovered_distinct_bucket_rate"], 0.0)
        self.assertEqual(report["coarse_buckets"]["top_uncovered"], [])

    def test_exact_calculations_for_known_shift_and_gaps(self) -> None:
        # Reference: 4 Castle-Age rows, never empty enemy, never capped at 15.
        r1 = obs((2, 0, 0, 0), (0, 3, 0, 0), (0, 0, 0), 8)
        r2 = obs((8, 0, 0, 0), (0, 0, 7, 0), (0, 8, 0), 8)
        r3 = obs((0, 4, 4, 0), (2, 0, 2, 0), (8, 0, 0), 8)
        r4 = obs((2, 0, 0, 0), (0, 3, 0, 0), (0, 0, 0), 8)  # duplicate of r1
        reference = (r1, r2, r3, r4)

        # Field: 5 rows mixing exact hit, same coarse bucket (non-exact), and 3 uncovered regimes.
        f_exact = r1  # exact hit + covered bucket
        f_near = obs((4, 0, 0, 0), (0, 5, 0, 0), (0, 0, 0), 8)  # same coarse bucket as r1
        f_feudal = obs((0, 2, 0, 0), (0, 0, 0, 0), (0, 0, 0), 0)  # feudal + enemy empty (uncovered)
        f_cap_1 = obs((15, 0, 0, 0), (0, 0, 7, 0), (0, 8, 0), 8)  # own capped (uncovered)
        f_cap_2 = obs((15, 0, 0, 0), (0, 0, 8, 0), (0, 8, 0), 8)  # same uncovered bucket as f_cap_1
        field = [f_exact, f_near, f_feudal, f_cap_1, f_cap_2]

        report = cov.summarize(reference, field)

        # Sample counts & distinct rows
        self.assertEqual(report["reference"]["samples"], 4)
        self.assertEqual(report["reference"]["distinct_rows"], 3)
        self.assertEqual(report["field"]["samples"], 5)
        self.assertEqual(report["field"]["distinct_rows"], 5)

        # Age shares
        self.assertEqual(report["reference"]["age"]["feudal_rate"], 0.0)
        self.assertEqual(report["reference"]["age"]["castle_rate"], 1.0)
        self.assertAlmostEqual(report["field"]["age"]["feudal_rate"], 1 / 5)
        self.assertAlmostEqual(report["field"]["age"]["castle_rate"], 4 / 5)

        # Enemy line visibility partition
        self.assertEqual(report["reference"]["enemy_lines"]["empty_count"], 0)
        self.assertEqual(report["reference"]["enemy_lines"]["single_line_count"], 3)
        self.assertEqual(report["reference"]["enemy_lines"]["multi_line_count"], 1)
        self.assertEqual(report["field"]["enemy_lines"]["empty_count"], 1)
        self.assertEqual(report["field"]["enemy_lines"]["single_line_count"], 4)
        self.assertEqual(report["field"]["enemy_lines"]["multi_line_count"], 0)

        # Troop cap rates (own capped in 2 field rows, enemy never capped)
        self.assertEqual(report["reference"]["troop_cap"]["any_count"], 0)
        self.assertEqual(report["field"]["troop_cap"]["any_count"], 2)
        self.assertEqual(report["field"]["troop_cap"]["own_count"], 2)
        self.assertEqual(report["field"]["troop_cap"]["enemy_count"], 0)
        self.assertAlmostEqual(report["field"]["troop_cap"]["own_rate"], 2 / 5)
        self.assertEqual(report["field"]["troop_cap"]["enemy_rate"], 0.0)

        # Hand-verified TVDs:
        # castle_age: ref={8: 1.0}, field={0: 0.2, 8: 0.8} -> TVD = 0.2
        self.assertAlmostEqual(report["per_dimension_tvd"]["castle_age"], 0.2)
        # skirm_upgrade: both all 0 -> TVD = 0.0
        self.assertEqual(report["per_dimension_tvd"]["skirm_upgrade"], 0.0)
        # archer_upgrade: ref={0: 3/4, 8: 1/4}, field={0: 3/5, 8: 2/5} -> TVD = |1/4 - 2/5| = 0.15
        self.assertAlmostEqual(report["per_dimension_tvd"]["archer_upgrade"], 0.15)
        # own_knight: ref={0:1/4, 2:2/4, 8:1/4}, field={0:1/5, 2:1/5, 4:1/5, 15:2/5}
        # TVD = 0.5*(|1/4-1/5| + |2/4-1/5| + |0-1/5| + |1/4-0| + |0-2/5|) = 0.5*(0.05+0.30+0.20+0.25+0.40) = 0.60
        self.assertAlmostEqual(report["per_dimension_tvd"]["own_knight"], 0.6)

        # Exact 12-tuple overlap: only f_exact matches reference
        self.assertEqual(report["exact_overlap"]["reference_distinct"], 3)
        self.assertEqual(report["exact_overlap"]["field_distinct"], 5)
        self.assertEqual(report["exact_overlap"]["matched_field_rows"], 1)
        self.assertAlmostEqual(report["exact_overlap"]["field_row_rate"], 1 / 5)
        self.assertEqual(report["exact_overlap"]["matched_distinct_combinations"], 1)
        self.assertAlmostEqual(report["exact_overlap"]["distinct_combination_rate"], 1 / 5)

        # Coarse buckets:
        # f_exact and f_near share r1's bucket -> 2 covered rows (1 covered bucket)
        # f_feudal -> 1 uncovered row (1 uncovered bucket)
        # f_cap_1 and f_cap_2 share 1 uncovered bucket -> 2 uncovered rows (1 uncovered bucket)
        buckets = report["coarse_buckets"]
        self.assertEqual(buckets["reference_distinct"], 3)
        self.assertEqual(buckets["field_distinct"], 3)
        self.assertEqual(buckets["covered_field_rows"], 2)
        self.assertAlmostEqual(buckets["covered_row_rate"], 2 / 5)
        self.assertEqual(buckets["uncovered_field_rows"], 3)
        self.assertAlmostEqual(buckets["uncovered_row_rate"], 3 / 5)
        self.assertEqual(buckets["uncovered_distinct_buckets"], 2)
        self.assertAlmostEqual(buckets["uncovered_distinct_bucket_rate"], 2 / 3)

        # Top uncovered sorted by descending field_count
        self.assertEqual(len(buckets["top_uncovered"]), 2)
        first, second = buckets["top_uncovered"]
        self.assertEqual(first["field_count"], 2)
        self.assertAlmostEqual(first["field_rate"], 2 / 5)
        self.assertEqual(first["bucket"]["own_peak"], "15")
        self.assertEqual(first["bucket"]["enemy_peak"], "6-14")
        self.assertEqual(second["field_count"], 1)
        self.assertEqual(second["bucket"]["age"], "feudal")
        self.assertEqual(second["bucket"]["enemy_lines"], "none")

        # Exact overlap cannot exceed coarse bucket coverage
        self.assertLessEqual(
            report["exact_overlap"]["field_row_rate"],
            buckets["covered_row_rate"],
        )

    def test_disjoint_supports_yield_unit_tvd(self) -> None:
        ref = [obs((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0), 0)]
        fld = [obs((15, 15, 15, 15), (15, 15, 15, 15), (8, 8, 8), 8)]
        report = cov.summarize(ref, fld)
        for name in cov.FEATURE_NAMES:
            self.assertEqual(report["per_dimension_tvd"][name], 1.0)
        self.assertEqual(report["tvd_summary"]["mean"], 1.0)
        self.assertEqual(report["tvd_summary"]["max"], 1.0)
        self.assertEqual(report["exact_overlap"]["field_row_rate"], 0.0)
        self.assertEqual(report["coarse_buckets"]["uncovered_row_rate"], 1.0)

    def test_accepts_single_pass_iterators_and_does_not_mutate_inputs(self) -> None:
        ref_list = [
            [1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 8],
            [0, 3, 0, 0, 1, 0, 1, 0, 8, 0, 0, 8],
        ]
        fld_list = [
            [2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 8],
            [0, 0, 0, 15, 0, 0, 0, 15, 0, 0, 8, 8],
        ]
        ref_before = [list(r) for r in ref_list]
        fld_before = [list(r) for r in fld_list]

        from_lists = cov.summarize(ref_list, fld_list)
        from_iters = cov.summarize((r for r in ref_list), (r for r in fld_list))

        self.assertEqual(from_lists, from_iters)
        self.assertEqual(ref_list, ref_before)
        self.assertEqual(fld_list, fld_before)

    def test_order_invariance_and_top_uncovered_limit(self) -> None:
        ref = [obs((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0), 0)]
        # Generate 15 distinct uncovered buckets in field (all castle age with distinct own line masks)
        fld = [
            obs(
                (1 if (mask & 1) else 0, 1 if (mask & 2) else 0,
                 1 if (mask & 4) else 0, 1 if (mask & 8) else 0),
                (0, 0, 0, 0),
                (0, 0, 0),
                8,
            )
            for mask in range(1, 16)
        ]
        forward = cov.summarize(ref, fld)
        backward = cov.summarize(ref, list(reversed(fld)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward["coarse_buckets"]["uncovered_distinct_buckets"], 15)
        self.assertEqual(len(forward["coarse_buckets"]["top_uncovered"]), cov.TOP_UNCOVERED_LIMIT)
        keys = [item["key"] for item in forward["coarse_buckets"]["top_uncovered"]]
        self.assertEqual(keys, sorted(keys))

    def test_peak_band_boundaries_and_coarse_bucket_helper(self) -> None:
        self.assertEqual(cov.coarse_bucket(obs((0, 0, 0, 0)))["own_peak"], "0")
        self.assertEqual(cov.coarse_bucket(obs((1, 0, 0, 0)))["own_peak"], "1-5")
        self.assertEqual(cov.coarse_bucket(obs((5, 0, 0, 0)))["own_peak"], "1-5")
        self.assertEqual(cov.coarse_bucket(obs((6, 0, 0, 0)))["own_peak"], "6-14")
        self.assertEqual(cov.coarse_bucket(obs((14, 0, 0, 0)))["own_peak"], "6-14")
        self.assertEqual(cov.coarse_bucket(obs((15, 0, 0, 0)))["own_peak"], "15")

        bucket = cov.coarse_bucket(obs((2, 0, 7, 0), (0, 15, 0, 1), (8, 0, 8), 8))
        self.assertEqual(
            bucket,
            {
                "age": "castle",
                "upgrades": "spear+skirm",
                "own_lines": "knight+archer",
                "own_peak": "6-14",
                "enemy_lines": "spear+skirm",
                "enemy_peak": "15",
            },
        )

    def test_row_weighted_vs_distinct_rates_and_enemy_arities(self) -> None:
        ref = [
            obs((3, 0, 0, 0), (0, 2, 0, 0), (0, 0, 0), 8),
            obs((0, 0, 4, 0), (1, 1, 1, 0), (0, 8, 0), 8),  # 3 active enemy lines -> multi
        ]
        # Field repeats an exact match twice, repeats an uncovered enemy-capped 4-line state 3 times
        exact_row = ref[0]
        uncovered_enemy_cap = obs((0, 0, 0, 2), (1, 2, 3, 15), (0, 0, 8), 8)  # 4 active enemy lines, enemy capped only
        fld = [exact_row, exact_row, uncovered_enemy_cap, uncovered_enemy_cap, uncovered_enemy_cap]

        report = cov.summarize(ref, fld)
        swapped = cov.summarize(fld, ref)

        # TVD is strictly symmetric
        self.assertEqual(report["per_dimension_tvd"], swapped["per_dimension_tvd"])
        self.assertEqual(report["tvd_summary"], swapped["tvd_summary"])

        # Enemy multi-line covers 2, 3, and 4 active lines
        self.assertEqual(report["reference"]["enemy_lines"]["single_line_count"], 1)
        self.assertEqual(report["reference"]["enemy_lines"]["multi_line_count"], 1)
        self.assertEqual(report["field"]["enemy_lines"]["single_line_count"], 2)
        self.assertEqual(report["field"]["enemy_lines"]["multi_line_count"], 3)

        # Enemy-only troop cap does not trigger own_capped
        self.assertEqual(report["field"]["troop_cap"]["own_count"], 0)
        self.assertEqual(report["field"]["troop_cap"]["enemy_count"], 3)
        self.assertEqual(report["field"]["troop_cap"]["any_count"], 3)
        self.assertAlmostEqual(report["field"]["troop_cap"]["enemy_rate"], 3 / 5)

        # Row-weighted vs distinct rates diverge cleanly under repetition
        self.assertEqual(report["exact_overlap"]["matched_field_rows"], 2)
        self.assertAlmostEqual(report["exact_overlap"]["field_row_rate"], 2 / 5)
        self.assertEqual(report["exact_overlap"]["matched_distinct_combinations"], 1)
        self.assertAlmostEqual(report["exact_overlap"]["distinct_combination_rate"], 1 / 2)

        self.assertEqual(report["coarse_buckets"]["uncovered_field_rows"], 3)
        self.assertAlmostEqual(report["coarse_buckets"]["uncovered_row_rate"], 3 / 5)
        self.assertEqual(report["coarse_buckets"]["uncovered_distinct_buckets"], 1)
        self.assertAlmostEqual(report["coarse_buckets"]["uncovered_distinct_bucket_rate"], 1 / 2)

    def test_output_is_strictly_json_serializable_with_scheme_metadata(self) -> None:
        ref = [obs((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0), 0)]
        fld = [obs((0, 15, 0, 0), (0, 0, 6, 6), (8, 8, 0), 8)]
        report = cov.summarize(ref, fld)
        encoded = json.dumps(report, allow_nan=False, sort_keys=True)
        self.assertEqual(json.loads(encoded), report)

        scheme = report["coarse_buckets"]["scheme"]
        self.assertEqual(scheme["version"], cov.BUCKET_SCHEME_VERSION)
        self.assertEqual(scheme["peak_bands"], {"0": [0, 0], "1-5": [1, 5], "6-14": [6, 14], "15": [15, 15]})
        self.assertEqual(scheme["max_buckets"], 33856)


class NetCoverageValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.valid = [obs((1, 2, 3, 4), (5, 6, 7, 8), (0, 8, 0), 8)]

    def test_rejects_empty_and_invalid_outer_containers(self) -> None:
        bad_containers = [
            [],
            (),
            (x for x in ()),
            None,
            42,
            "000000000000",
            b"000000000000",
            {"rows": self.valid},
            set(self.valid),
            frozenset(self.valid),
        ]
        for bad in bad_containers:
            with self.subTest(side="reference", bad=type(bad).__name__):
                with self.assertRaises(ValueError):
                    cov.summarize(bad, self.valid)
            with self.subTest(side="field", bad=type(bad).__name__):
                with self.assertRaises(ValueError):
                    cov.summarize(self.valid, bad)

    def test_rejects_bad_row_type_or_length(self) -> None:
        bad_rows = [
            None,
            123,
            "000000000000",
            {i: 0 for i in range(12)},
            {0},
            (0 for _ in range(12)),
            [0] * 11,
            [0] * 13,
            [],
        ]
        for bad_row in bad_rows:
            with self.subTest(bad_row=repr(bad_row)):
                with self.assertRaises(ValueError):
                    cov.summarize([bad_row], self.valid)
                with self.assertRaises(ValueError):
                    cov.summarize(self.valid, [bad_row])

    def test_rejects_non_plain_int_values(self) -> None:
        class MyInt(int):
            pass

        bad_values = [True, False, 0.0, 8.0, "0", None, MyInt(0)]
        for idx in (0, 4, 8, 11):
            for bad_val in bad_values:
                row = list(self.valid[0])
                row[idx] = bad_val
                with self.subTest(idx=idx, bad_val=repr(bad_val)):
                    with self.assertRaises(ValueError):
                        cov.summarize([row], self.valid)
                    with self.assertRaises(ValueError):
                        cov.summarize(self.valid, [row])

    def test_rejects_out_of_range_troop_and_flag_values(self) -> None:
        # Troop indices 0..7 must be in 0..15
        for idx in range(8):
            for bad_val in (-1, 16, 100):
                row = list(self.valid[0])
                row[idx] = bad_val
                with self.subTest(idx=idx, bad_val=bad_val):
                    with self.assertRaises(ValueError):
                        cov.summarize([row], self.valid)
                    with self.assertRaises(ValueError):
                        cov.summarize(self.valid, [row])

        # Flag indices 8..11 must be strictly 0 or 8
        for idx in range(8, 12):
            for bad_val in (-8, -1, 1, 4, 7, 9, 15, 16):
                row = list(self.valid[0])
                row[idx] = bad_val
                with self.subTest(idx=idx, bad_val=bad_val):
                    with self.assertRaises(ValueError):
                        cov.summarize([row], self.valid)
                    with self.assertRaises(ValueError):
                        cov.summarize(self.valid, [row])

    def test_coarse_bucket_rejects_invalid_row(self) -> None:
        with self.assertRaises(ValueError):
            cov.coarse_bucket([0] * 11)
        with self.assertRaises(ValueError):
            cov.coarse_bucket([0] * 11 + [1])


class NetCoverageBoundaryTests(unittest.TestCase):
    def test_pure_stdlib_no_io_or_sim_imports(self) -> None:
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        modules = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        modules |= {
            (node.module or "").split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        self.assertTrue(
            modules <= {"__future__", "collections", "fractions"},
            f"unexpected imports: {sorted(modules)}",
        )


if __name__ == "__main__":
    unittest.main()
