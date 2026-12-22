"""Unit tests for tools.net_fork_alias (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_fork_alias import REQUIRED_FIELDS, summarize

SUMMARY_KEYS = (
    "rows",
    "keys",
    "repeated",
    "singletons",
    "opposed",
    "exposed",
    "opposed_nonzero",
)


def _vec(forces: list[int] | None = None, econ: list[int] | None = None) -> list[int]:
    head = [1, 2, 3, 4, 5, 6] if forces is None else list(forces)
    tail = [7, 8, 9, 10, 11, 12] if econ is None else list(econ)
    return head + tail


def _row(
    group: str = "g1",
    gain: int | float = 1.0,
    x: list[int] | None = None,
    *,
    split: object = "train",
    **extra: object,
) -> dict[str, object]:
    return {
        "split": split,
        "group": group,
        "x": _vec() if x is None else list(x),
        "gain": gain,
        **extra,
    }


class NetForkAliasTests(unittest.TestCase):
    def test_same_group_both_directions_is_not_opposed_or_repeated(self) -> None:
        rows = [
            _row("g1", 5),
            _row("g1", -3.5),
            _row("g1", 0),
        ]
        expected = {
            "rows": 3,
            "keys": 1,
            "repeated": 0,
            "singletons": 0,
            "opposed": 0,
            "exposed": 0,
            "opposed_nonzero": 0,
        }
        self.assertEqual(summarize(rows), {"forces": expected, "full": expected})

    def test_cross_group_opposite_gains_count_exposed_and_nonzero(self) -> None:
        rows = [
            _row("g1", 4.5),
            _row("g2", -2),
            _row("g2", 0.0),
            _row("g3", -0.0),
        ]
        expected = {
            "rows": 4,
            "keys": 1,
            "repeated": 1,
            "singletons": 0,
            "opposed": 1,
            "exposed": 4,
            "opposed_nonzero": 2,
        }
        self.assertEqual(summarize(rows), {"forces": expected, "full": expected})

        # Overlapping group sets: g1 has both signs while g2 adds one sign.
        for extra_gain in (2.0, -2.0):
            with self.subTest(extra_gain=extra_gain):
                overlap_rows = [_row("g1", 3), _row("g1", -1), _row("g2", extra_gain)]
                overlap_expected = {
                    "rows": 3,
                    "keys": 1,
                    "repeated": 1,
                    "singletons": 0,
                    "opposed": 1,
                    "exposed": 3,
                    "opposed_nonzero": 3,
                }
                self.assertEqual(
                    summarize(overlap_rows),
                    {"forces": overlap_expected, "full": overlap_expected},
                )

    def test_cross_group_only_adds_zeros_is_repeated_not_opposed(self) -> None:
        cases = (
            # g1 has both directions, g2 only adds zeros: repeated, NOT opposed.
            [_row("g1", 5), _row("g1", -5), _row("g2", 0), _row("g2", -0.0)],
            # g1 positive, g2 zero only.
            [_row("g1", 5), _row("g2", 0.0)],
            # g1 negative, g2 and g3 zeros only.
            [_row("g1", -5.5), _row("g2", 0), _row("g3", -0.0)],
        )
        for rows in cases:
            with self.subTest(gains=[r["gain"] for r in rows]):
                expected = {
                    "rows": len(rows),
                    "keys": 1,
                    "repeated": 1,
                    "singletons": 0,
                    "opposed": 0,
                    "exposed": 0,
                    "opposed_nonzero": 0,
                }
                self.assertEqual(summarize(rows), {"forces": expected, "full": expected})

    def test_same_forces_different_economy_splits_only_in_full(self) -> None:
        forces = [0, 3, 6, 9, 12, 15]
        rows = [
            _row("g1", 10, _vec(forces, [0, 0, 0, 0, 0, 0])),
            _row("g2", -10, _vec(forces, [1, 2, 3, 4, 5, 6])),
            _row("g3", 0, _vec(forces, [15, 15, 15, 15, 15, 15])),
        ]
        self.assertEqual(
            summarize(rows),
            {
                "forces": {
                    "rows": 3,
                    "keys": 1,
                    "repeated": 1,
                    "singletons": 0,
                    "opposed": 1,
                    "exposed": 3,
                    "opposed_nonzero": 2,
                },
                "full": {
                    "rows": 3,
                    "keys": 3,
                    "repeated": 0,
                    "singletons": 3,
                    "opposed": 0,
                    "exposed": 0,
                    "opposed_nonzero": 0,
                },
            },
        )

        # Boundary check between index 5 (last force slot) and index 6 (first econ slot).
        base = [4] * 12
        diff_idx5 = list(base)
        diff_idx5[5] = 5
        split_at_5 = summarize([_row("g1", 1, base), _row("g2", -1, diff_idx5)])
        self.assertEqual(split_at_5["forces"]["keys"], 2)
        self.assertEqual(split_at_5["forces"]["opposed"], 0)
        self.assertEqual(split_at_5["full"]["keys"], 2)

        diff_idx6 = list(base)
        diff_idx6[6] = 5
        split_at_6 = summarize([_row("g1", 1, base), _row("g2", -1, diff_idx6)])
        self.assertEqual(split_at_6["forces"]["keys"], 1)
        self.assertEqual(split_at_6["forces"]["opposed"], 1)
        self.assertEqual(split_at_6["full"]["keys"], 2)
        self.assertEqual(split_at_6["full"]["opposed"], 0)

    def test_mixed_dataset_extra_keys_order_invariance_purity_and_json(self) -> None:
        f_a = [0, 0, 0, 0, 0, 0]
        f_b = [15, 15, 15, 15, 15, 15]
        f_c = [1, 1, 1, 1, 1, 1]
        f_d = [2, 2, 2, 2, 2, 2]
        f_e = [3, 3, 3, 3, 3, 3]
        rows = [
            # f_a: full opposed across g1/g2 with a zero row from g3
            _row("g1", 1e-300, _vec(f_a, [1, 1, 1, 1, 1, 1]), mode="1v1", tick=120),
            _row("g2", -1e-300, _vec(f_a, [1, 1, 1, 1, 1, 1]), mode="1v1", raw=[0] * 12),
            _row("g3", 0.0, _vec(f_a, [1, 1, 1, 1, 1, 1]), note="zero"),
            # f_b: forces opposed across g1/g2, but distinct full vectors (singletons in full)
            _row("g1", 1e308, _vec(f_b, [0, 0, 0, 0, 0, 0])),
            _row("g2", -1e308, _vec(f_b, [0, 0, 0, 0, 0, 1])),
            # f_c: repeated across g1/g2 with same sign (not opposed)
            _row("g1", 2.0, _vec(f_c, [2, 2, 2, 2, 2, 2])),
            _row("g2", 3.0, _vec(f_c, [2, 2, 2, 2, 2, 2])),
            # f_d: same group twice with opposite signs (neither singleton nor repeated)
            _row("g4", 4.0, _vec(f_d, [3, 3, 3, 3, 3, 3])),
            _row("g4", -4.0, _vec(f_d, [3, 3, 3, 3, 3, 3])),
            # f_e: singleton
            _row("g5", 0, _vec(f_e, [4, 4, 4, 4, 4, 4])),
        ]
        before = copy.deepcopy(rows)
        result = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(tuple(result.keys()), ("forces", "full"))
        for section in result.values():
            self.assertEqual(tuple(section.keys()), SUMMARY_KEYS)
            self.assertTrue(all(type(v) is int for v in section.values()))

        self.assertEqual(
            result,
            {
                "forces": {
                    "rows": 10,
                    "keys": 5,
                    "repeated": 3,
                    "singletons": 1,
                    "opposed": 2,
                    "exposed": 5,
                    "opposed_nonzero": 4,
                },
                "full": {
                    "rows": 10,
                    "keys": 6,
                    "repeated": 2,
                    "singletons": 3,
                    "opposed": 1,
                    "exposed": 3,
                    "opposed_nonzero": 2,
                },
            },
        )
        self.assertEqual(summarize(list(reversed(rows))), result)
        self.assertEqual(summarize(rows[4:] + rows[:4]), result)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_rejects_wrong_splits(self) -> None:
        good = _row()
        bad_splits = (
            "valid",
            "val",
            "test",
            "TRAIN",
            "train ",
            " train",
            "",
            None,
            1,
            True,
            False,
            b"train",
            ["train"],
        )
        for bad in bad_splits:
            with self.subTest(split=bad), self.assertRaises(ValueError):
                summarize([good, _row(split=bad)])
        without_split = {k: v for k, v in good.items() if k != "split"}
        with self.assertRaises(ValueError):
            summarize([good, without_split])

    def test_rejects_wrong_types_shapes_and_values(self) -> None:
        good = _row()

        # Bad outer containers and row elements.
        for bad in (
            None,
            [],
            (),
            {},
            "rows",
            1,
            (good,),
            iter([good]),
            [None],
            [[]],
            ["row"],
            [good, None],
        ):
            with self.subTest(rows=repr(bad)[:24]), self.assertRaises(ValueError):
                summarize(bad)  # type: ignore[arg-type]

        # Missing required fields.
        for field in REQUIRED_FIELDS:
            with self.subTest(missing=field), self.assertRaises(ValueError):
                summarize([{k: v for k, v in good.items() if k != field}])

        # Bad group values.
        for bad_group in ("", "   ", "\t\n", None, 0, 1, True, False, b"g1", ["g1"]):
            with self.subTest(group=bad_group), self.assertRaises(ValueError):
                summarize([good, _row(group=bad_group)])  # type: ignore[arg-type]

        # Bad x container / length.
        for bad_x in (None, (), tuple(_vec()), [], _vec()[:11], _vec() + [0], "012345678901", {}):
            bad_row = {**good, "x": bad_x}
            with self.subTest(x=repr(bad_x)[:24]), self.assertRaises(ValueError):
                summarize([good, bad_row])

        # Bad x element values at every index.
        for pos in range(12):
            for bad_code in (-1, 16, True, False, 0.0, 1.0, "0", None):
                vec = _vec()
                vec[pos] = bad_code  # type: ignore[call-overload]
                with self.subTest(pos=pos, code=bad_code), self.assertRaises(ValueError):
                    summarize([good, {**good, "x": vec}])

        # Bad gain values (including bool, non-finite, overflow int, non-numeric).
        for bad_gain in (
            True,
            False,
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            -10**400,
            "1",
            "0.0",
            None,
            complex(1, 0),
            [1],
            {},
        ):
            with self.subTest(gain=str(bad_gain)[:16]), self.assertRaises(ValueError):
                summarize([good, _row(gain=bad_gain)])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
