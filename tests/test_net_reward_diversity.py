"""Unit tests for tools.net_reward_diversity (synthetic rows only)."""

from __future__ import annotations

import copy
import unittest

from tools.net_reward_diversity import summarize


_DEFAULT = object()


def _row(
    family: str = "open",
    production: str = "skirm",
    first: str = "hold",
    second: str = "kite",
    reference: object = 10.0,
    controls: object = _DEFAULT,
    **extra: object,
) -> dict[str, object]:
    return {
        "family": family,
        "production": production,
        "first": first,
        "second": second,
        "reference": reference,
        "controls": {"rule": 8.0, "always": 6.0} if controls is _DEFAULT else controls,
        **extra,
    }


class NetRewardDiversityTests(unittest.TestCase):
    def test_family_vs_pooled_preserves_unweighted_rows_and_unpadded_actions(self):
        rows = [
            _row("open", "skirm", "hold", "kite", 12, {"rule": 10, "always": 8}),
            _row("open", "skirm", "hold", "push", 14, {"rule": 10, "always": 14}),
            _row("open", "archer", "raid", "kite", 10, {"rule": 4, "always": 11}),
            _row("walled", "knight", "boom", "defend", 2, {"rule": 6, "always": 5}),
        ]
        result = summarize(rows)
        self.assertEqual(set(result), {"all", "families"})
        self.assertEqual(set(result["families"]), {"open", "walled"})

        # Pooled averages weight openings equally (4 rows), not family means.
        self.assertEqual(result["all"], {
            "rows": 4,
            "production": {"archer": 1, "knight": 1, "skirm": 2},
            "first": {"boom": 1, "hold": 2, "raid": 1},
            "second": {"defend": 1, "kite": 2, "push": 1},
            "paths": 4,
            "reference": 9.5,
            "controls": {
                "always": {"mean": 9.5, "delta": 0.0, "better": 1, "same": 1, "worse": 2},
                "rule": {"mean": 7.5, "delta": 2.0, "better": 3, "same": 0, "worse": 1},
            },
        })

        # Per-family summaries only contain actions observed in that family.
        self.assertEqual(result["families"]["open"], {
            "rows": 3,
            "production": {"archer": 1, "skirm": 2},
            "first": {"hold": 2, "raid": 1},
            "second": {"kite": 2, "push": 1},
            "paths": 3,
            "reference": 12.0,
            "controls": {
                "always": {"mean": 11.0, "delta": 1.0, "better": 1, "same": 1, "worse": 1},
                "rule": {"mean": 8.0, "delta": 4.0, "better": 3, "same": 0, "worse": 0},
            },
        })
        self.assertEqual(result["families"]["walled"], {
            "rows": 1,
            "production": {"knight": 1},
            "first": {"boom": 1},
            "second": {"defend": 1},
            "paths": 1,
            "reference": 2.0,
            "controls": {
                "always": {"mean": 5.0, "delta": -3.0, "better": 0, "same": 0, "worse": 1},
                "rule": {"mean": 6.0, "delta": -4.0, "better": 0, "same": 0, "worse": 1},
            },
        })

    def test_action_collapse_detected_within_family_and_paths_count_distinct_triples(self):
        rows = [
            _row("collapsed", "skirm", "hold", "kite", 20, {"rule": 15, "always": 10}),
            _row("collapsed", "skirm", "hold", "kite", 10, {"rule": 15, "always": 10}),
            _row("varied", "skirm", "hold", "kite", 8, {"rule": 8, "always": 6}),
            _row("varied", "skirm", "kite", "hold", 4, {"rule": 8, "always": 6}),
            _row("varied", "skirm", "hold", "kite", 6, {"rule": 8, "always": 6}),
        ]
        result = summarize(rows)

        collapsed = result["families"]["collapsed"]
        self.assertEqual(collapsed["rows"], 2)
        self.assertEqual(collapsed["paths"], 1)
        self.assertEqual(collapsed["production"], {"skirm": 2})
        self.assertEqual(collapsed["first"], {"hold": 2})
        self.assertEqual(collapsed["second"], {"kite": 2})
        self.assertEqual(collapsed["reference"], 15.0)
        self.assertEqual(collapsed["controls"]["rule"]["delta"], 0.0)
        self.assertEqual(collapsed["controls"]["always"]["delta"], 5.0)

        varied = result["families"]["varied"]
        self.assertEqual(varied["rows"], 3)
        self.assertEqual(varied["paths"], 2)
        self.assertEqual(varied["production"], {"skirm": 3})
        self.assertEqual(varied["first"], {"hold": 2, "kite": 1})
        self.assertEqual(varied["second"], {"hold": 1, "kite": 2})

        self.assertEqual(result["all"]["paths"], 2)

    def test_ties_including_int_float_and_signed_zero(self):
        rows = [
            _row("tie", reference=5, controls={"rule": 5.0, "always": 5}),
            _row("tie", reference=-0.0, controls={"rule": 0.0, "always": 0}),
            _row("tie", reference=-2.5, controls={"rule": -2.5, "always": -2.5}),
        ]
        result = summarize(rows)
        for scope in (result["all"], result["families"]["tie"]):
            for name in ("rule", "always"):
                ctrl = scope["controls"][name]
                self.assertEqual((ctrl["better"], ctrl["same"], ctrl["worse"]), (0, 3, 0))
                self.assertEqual(ctrl["delta"], 0.0)

    def test_extra_keys_ignored_and_input_not_mutated(self):
        rows = [
            _row("open", seed=1, note=None),
            _row("walled", "archer", "raid", "push", 6.0, {"rule": 5.0, "always": 7.0}, tag="x"),
        ]
        before = copy.deepcopy(rows)
        with_extra = summarize(rows)
        self.assertEqual(rows, before)
        without_extra = summarize([
            _row("open"),
            _row("walled", "archer", "raid", "push", 6.0, {"rule": 5.0, "always": 7.0}),
        ])
        self.assertEqual(with_extra, without_extra)

    def test_rejects_missing_or_mismatched_controls(self):
        missing_controls = _row()
        del missing_controls["controls"]
        bad_cases = [
            [missing_controls],
            [_row(controls=None)],
            [_row(controls=[])],
            [_row(controls={})],
            [_row(controls={"rule": 1.0})],
            [_row(controls={"rule": 1.0, "always": 2.0}), _row(controls={"rule": 1.0})],
            [
                _row(controls={"rule": 1.0, "always": 2.0, "fixed": 3.0}),
                _row(controls={"rule": 1.0, "always": 2.0}),
            ],
            [
                _row(controls={"rule": 1.0, "always": 2.0}),
                _row(controls={"rule": 1.0, "always": 2.0, "extra": 3.0}),
            ],
            [
                _row(controls={"rule": 1.0, "always": 2.0}),
                _row(controls={"rule": 1.0, "other": 2.0}),
            ],
            [_row(controls={"": 1.0, "always": 2.0})],
            [_row(controls={"   ": 1.0, "always": 2.0})],
            [_row(controls={1: 1.0, "always": 2.0})],
        ]
        for bad in bad_cases:
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)

    def test_rejects_nonfinite_and_bool_values(self):
        bad_numbers = (
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            10**400,
            "1.0",
            None,
        )
        for bad in bad_numbers:
            with self.subTest(field="reference", value=bad), self.assertRaises(ValueError):
                summarize([_row(reference=bad)])
            with self.subTest(field="controls", value=bad), self.assertRaises(ValueError):
                summarize([_row(controls={"rule": bad, "always": 1.0})])

    def test_rejects_bad_containers_and_string_fields(self):
        for bad in (None, [], (), {}, "x", (_row(),), iter([_row()]), [None], [[]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)

        for field in ("family", "production", "first", "second"):
            missing = _row()
            del missing[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                summarize([missing])
            for bad in ("", "   ", None, 1, True):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    summarize([_row(**{field: bad})])

        missing_ref = _row()
        del missing_ref["reference"]
        with self.assertRaises(ValueError):
            summarize([missing_ref])


if __name__ == "__main__":
    unittest.main()
