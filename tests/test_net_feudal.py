"""Exhaustive unit and regression tests for training.net_feudal."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
import unittest

from tools.net_options import choices
from training.net_feudal import BANDS, bands, iter_range


class _SubInt(int):
    pass


def _feudal(oa: int = 0, os_: int = 0, ea: int = 1, es: int = 0) -> tuple[int, ...]:
    return (0, 0, oa, os_, 0, 0, ea, es, 0, 0, 0, 0)


class NetFeudalTests(unittest.TestCase):
    def test_exhaustive_enumeration_order_schema_and_determinism(self) -> None:
        it = iter_range()
        self.assertIsInstance(it, Iterator)
        self.assertIs(iter(it), it)

        rows = list(it)
        expected = [
            (0, 0, oa, os_, 0, 0, ea, es, 0, 0, 0, 0)
            for oa in range(16)
            for os_ in range(16)
            for ea in range(16)
            for es in range(16)
            if ea or es
        ]
        self.assertEqual(len(rows), 65280)
        self.assertEqual(rows, expected)
        self.assertEqual(rows, list(iter_range()))
        self.assertEqual(rows[0], (0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0))
        self.assertEqual(rows[-1], (0, 0, 15, 15, 0, 0, 15, 15, 0, 0, 0, 0))
        self.assertEqual(len(set(rows)), 65280)

        prev: tuple[int, ...] | None = None
        for row in rows:
            self.assertIs(type(row), tuple)
            self.assertEqual(len(row), 12)
            self.assertTrue(all(type(v) is int for v in row))
            self.assertEqual((row[0], row[1], row[4], row[5], *row[8:]), (0,) * 8)
            self.assertTrue(all(0 <= row[j] <= 15 for j in (2, 3, 6, 7)))
            self.assertTrue(row[6] > 0 or row[7] > 0)
            if prev is not None:
                self.assertLess(
                    (prev[2], prev[3], prev[6], prev[7]),
                    (row[2], row[3], row[6], row[7]),
                )
            prev = row

    def test_exclude_duplicates_any_age_generators_and_exhaustion(self) -> None:
        drop_a = _feudal(0, 0, 0, 1)
        drop_b = _feudal(7, 3, 5, 11)
        drop_c = _feudal(15, 15, 15, 15)
        any_age_valid = (
            (0, 0, 1, 2, 0, 0, 3, 4, 0, 0, 0, 8),
            (0, 0, 1, 2, 0, 0, 3, 4, 8, 0, 0, 0),
            (0, 0, 1, 2, 0, 0, 3, 4, 0, 8, 8, 0),
            (1, 0, 1, 2, 0, 0, 3, 4, 0, 0, 0, 0),
            (0, 1, 1, 2, 0, 0, 3, 4, 0, 0, 0, 0),
            (0, 0, 1, 2, 1, 0, 3, 4, 0, 0, 0, 0),
            (0, 0, 1, 2, 0, 1, 3, 4, 0, 0, 0, 0),
            (15, 15, 15, 15, 15, 15, 15, 15, 8, 8, 8, 8),
            (0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0),
            (0,) * 12,
        )
        for row in any_age_valid:
            choices(row, [1, 2, 3, 4], ready=[4, 7])

        exclude_items = [
            drop_a,
            list(drop_a),
            drop_b,
            drop_b,
            list(drop_c),
            *any_age_valid,
            list(any_age_valid[0]),
        ]
        it = iter_range(exclude=exclude_items)
        exclude_items.append(_feudal(0, 0, 0, 2))
        kept = list(it)
        kept_from_gen = list(iter_range(exclude=(r for r in exclude_items[:-1])))

        self.assertEqual(len(kept), 65280 - 3)
        self.assertEqual(kept, kept_from_gen)
        self.assertNotIn(drop_a, kept)
        self.assertNotIn(drop_b, kept)
        self.assertNotIn(drop_c, kept)
        self.assertIn(_feudal(1, 2, 3, 4), kept)
        self.assertIn(_feudal(0, 0, 0, 2), kept)
        self.assertEqual(kept[0], _feudal(0, 0, 0, 2))
        self.assertEqual(kept[-1], _feudal(15, 15, 15, 14))

        all_rows = list(iter_range())
        self.assertEqual(list(iter_range(exclude=all_rows)), [])

    def test_bands_exhaustive_counts_and_list_input(self) -> None:
        counts: Counter[str] = Counter()
        for row in iter_range():
            got = bands(row)
            ea, es = row[6], row[7]
            if es == 0:
                want = "enemy_archer_only"
            elif ea == 0:
                want = "enemy_skirm_only"
            elif ea > es:
                want = "archer_majority"
            elif es > ea:
                want = "skirm_majority"
            else:
                want = "balanced"
            self.assertEqual(got, want)
            counts[got] += 1

        self.assertEqual(set(counts), set(BANDS))
        self.assertEqual(
            dict(counts),
            {
                "enemy_archer_only": 3840,
                "enemy_skirm_only": 3840,
                "balanced": 3840,
                "archer_majority": 26880,
                "skirm_majority": 26880,
            },
        )
        self.assertEqual(sum(counts.values()), 65280)

        samples = (
            ([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], "enemy_archer_only"),
            ([0, 0, 15, 0, 0, 0, 0, 15, 0, 0, 0, 0], "enemy_skirm_only"),
            ([0, 0, 0, 15, 0, 0, 15, 14, 0, 0, 0, 0], "archer_majority"),
            ([0, 0, 15, 15, 0, 0, 14, 15, 0, 0, 0, 0], "skirm_majority"),
            ([0, 0, 15, 15, 0, 0, 15, 15, 0, 0, 0, 0], "balanced"),
        )
        for vec, want in samples:
            snap = list(vec)
            self.assertEqual(bands(vec), want)
            self.assertEqual(vec, snap)

    def test_validation_rejects_bad_inputs_and_non_feudal(self) -> None:
        with self.assertRaises(TypeError):
            iter_range(())  # type: ignore[misc]

        for bad_container in (None, 0, True, "", "0" * 12, b"", b"0" * 12, bytearray()):
            with self.subTest(bad_container=bad_container), self.assertRaises(TypeError):
                iter_range(exclude=bad_container)  # type: ignore[arg-type]

        ok = _feudal(1, 2, 3, 4)
        bad_types: tuple[object, ...] = (
            None,
            0,
            "0" * 12,
            {0: 1},
            {0, 1},
            (v for v in ok),
            [True, *ok[1:]],
            [*ok[:2], False, *ok[3:]],
            [*ok[:6], True, *ok[7:]],
            [*ok[:8], False, *ok[9:]],
            [*ok[:11], True],
            [0.0, *ok[1:]],
            [*ok[:6], 3.0, *ok[7:]],
            [*ok[:7], "4", *ok[8:]],
            [*ok[:2], None, *ok[3:]],
            [*ok[:2], _SubInt(1), *ok[3:]],
        )
        for bad in bad_types:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    iter_range(exclude=[ok, bad])
                with self.assertRaises(TypeError):
                    bands(bad)
                with self.assertRaises(TypeError):
                    choices(bad, [0, 0, 0, 0], ready=[])

        bad_values: tuple[object, ...] = (
            (),
            [0] * 11,
            [0] * 13,
            [-1, *ok[1:]],
            [*ok[:2], -1, *ok[3:]],
            [*ok[:3], 16, *ok[4:]],
            [*ok[:6], 16, *ok[7:]],
            [*ok[:7], -2, *ok[8:]],
            [*ok[:8], 1, 0, 0, 0],
            [*ok[:8], 0, 4, 0, 0],
            [*ok[:8], 0, 0, 7, 0],
            [*ok[:8], 0, 0, 0, 9],
            [*ok[:8], 0, 0, 0, -8],
            [*ok[:8], 0, 0, 0, 16],
        )
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    iter_range(exclude=[ok, bad])
                with self.assertRaises(ValueError):
                    bands(bad)
                with self.assertRaises(ValueError):
                    choices(bad, [0, 0, 0, 0], ready=[])

        non_feudal = (
            (1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0),
            (0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 1, 0, 8, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 1, 0, 0, 8, 0, 0),
            (0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 8, 0),
            (0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 8),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0),
        )
        for row in non_feudal:
            with self.subTest(row=row), self.assertRaises(ValueError):
                bands(row)


if __name__ == "__main__":
    unittest.main()
