"""tools.net_pressure_gates 的合成单测。"""

from __future__ import annotations

import copy
import unittest

from tools.net_pressure_gates import summarize

# 按 first 的判定顺序排列：条件名 -> 触发该条件的字段取值。
LIMITS = {
    "site": {"ready": False},
    "permission": {"allowed": False},
    "cooldown": {"cooling": True},
    "food": {"food_ok": False},
    "wood": {"wood_ok": False},
    "inactive": {"active": False},
}


def _row(*limits: str, **fields: object) -> dict[str, object]:
    """默认是未改令且没有任何受限条件的请求。"""
    row: dict[str, object] = {
        "switched": False, "ready": True, "allowed": True, "escrow": False,
        "cooling": False, "food_ok": True, "wood_ok": True, "active": True,
    }
    for name in limits:
        row.update(LIMITS[name])
    return {**row, **fields}


def _counts(*names: str, other: int | None = None) -> dict[str, int]:
    counts = {name: int(name in names) for name in LIMITS}
    return counts if other is None else {**counts, "other": other}


class SummarizeTest(unittest.TestCase):
    def test_each_single_limit(self) -> None:
        for name in LIMITS:
            with self.subTest(name=name):
                result = summarize([_row(name)])
                self.assertEqual(result["overlap"], _counts(name))
                self.assertEqual(result["first"], _counts(name, other=0))

    def test_first_follows_listed_order_while_overlap_stacks(self) -> None:
        names = list(LIMITS)
        for start, name in enumerate(names):
            with self.subTest(name=name):
                result = summarize([_row(*names[start:])])
                self.assertEqual(result["overlap"], _counts(*names[start:]))
                self.assertEqual(result["first"], _counts(name, other=0))

    def test_no_limit_is_other_and_zero_keys_remain(self) -> None:
        self.assertEqual(summarize([_row()]), {
            "requests": 1, "switched": 0, "kept": 1,
            "overlap": _counts(), "first": _counts(other=1),
            "escrow_only": 0, "escrow_without_other_gates": 0, "escrow_active": 0,
        })

    def test_switched_rows_are_not_explained(self) -> None:
        rows = [_row(switched=True, cooling=True),
                _row(*LIMITS, switched=True, escrow=True)]
        self.assertEqual(summarize(rows), {
            "requests": 2, "switched": 2, "kept": 0,
            "overlap": _counts(), "first": _counts(other=0),
            "escrow_only": 0, "escrow_without_other_gates": 0, "escrow_active": 0,
        })

    def test_escrow_counts_narrow_step_by_step(self) -> None:
        cases = [
            (_row("permission"), (0, 0, 0)),
            (_row(escrow=True), (0, 0, 0)),
            (_row("permission", escrow=True), (1, 1, 1)),
            (_row("permission", "inactive", escrow=True), (1, 1, 0)),
            *((_row("permission", name, escrow=True), (1, 0, 0))
              for name in ("site", "cooldown", "food", "wood")),
        ]
        keys = ("escrow_only", "escrow_without_other_gates", "escrow_active")
        for row, expected in cases:
            with self.subTest(row=row):
                result = summarize([row])
                self.assertEqual(tuple(result[key] for key in keys), expected)

        total = summarize([row for row, _ in cases])
        self.assertEqual(tuple(total[key] for key in keys), (6, 2, 1))
        # 备用许可不会抵消普通许可未满足。
        self.assertEqual(total["overlap"]["permission"], 7)

    def test_mixed_match_totals(self) -> None:
        rows = [
            _row(switched=True, cooling=True),
            _row("cooldown", "wood"),
            _row("permission", "cooldown", escrow=True),
            _row("wood"),
            _row(),
        ]
        result = summarize(rows)
        self.assertEqual((result["requests"], result["switched"], result["kept"]), (5, 1, 4))
        self.assertEqual(result["overlap"], {
            "site": 0, "permission": 1, "cooldown": 2, "food": 0, "wood": 2, "inactive": 0,
        })
        self.assertEqual(result["first"], {
            "site": 0, "permission": 1, "cooldown": 1, "food": 0, "wood": 1,
            "inactive": 0, "other": 1,
        })
        self.assertEqual(sum(result["first"].values()), result["kept"])

    def test_extra_keys_allowed_and_input_unchanged(self) -> None:
        rows = [_row("food", seconds=900, note="x")]
        before = copy.deepcopy(rows)
        self.assertEqual(summarize(rows), summarize([_row("food")]))
        self.assertEqual(rows, before)

    def test_rejects_empty_and_wrong_containers(self) -> None:
        with self.assertRaises(ValueError):
            summarize([])
        for rows in (None, (), (_row(),), _row(), iter([_row()]), [None], [[]], [_row(), "x"]):
            with self.subTest(rows=rows), self.assertRaises(TypeError):
                summarize(rows)

    def test_rejects_missing_or_non_bool_fields_even_when_switched(self) -> None:
        for switched in (False, True):
            for field in _row():
                row = _row(switched=switched)
                del row[field]
                with self.subTest(field=field, missing=True), self.assertRaises(ValueError):
                    summarize([row])
                for value in (0, 1, None, "true"):
                    row = _row(switched=switched)
                    row[field] = value
                    with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                        summarize([_row(), row])


if __name__ == "__main__":
    unittest.main()
