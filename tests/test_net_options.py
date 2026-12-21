"""Unit tests for tools.net_options.choices."""

from __future__ import annotations

import itertools
import unittest

from tools.net_options import UNITS, choices

_POS = {u: i for i, u in enumerate(UNITS)}


def _x(castle: int = 8, enemy: tuple[int, ...] = (0, 1, 0, 0), own: tuple[int, ...] = (0, 0, 0, 0)) -> list[int]:
    return [*own, *enemy, 0, 8, 0, castle]


def _oracle(x: list[int] | tuple[int, ...], scores: list[int] | tuple[int, ...], ready: tuple[int, ...]) -> list[int]:
    if sum(x[4:8]) == 0:
        return []
    items = [(pos, u) for pos, u in enumerate(ready) if x[11] == 8 or u != 38]
    return [u for _, u in sorted(items, key=lambda it: (-scores[_POS[it[1]]], it[0]))]


class NetOptionsTests(unittest.TestCase):
    def test_all_subsets_and_permutations_cross(self) -> None:
        xs = (_x(0, (0, 15, 0, 0)), tuple(_x(8, (1, 0, 0, 0))), _x(8, (0, 0, 0, 0), (15, 15, 15, 15)))
        grid = (
            (40, 30, 20, 10), (10, 20, 30, 40), (-5, 100, -50, 0), (50, 20, 20, 20),
            (10, 10, 5, 5), (0, 0, 0, 0), (10**30, -10**30, 10**30, -10**30 - 1),
        )
        perms = [p for r in range(5) for p in itertools.permutations(UNITS, r)]
        self.assertEqual(len(perms), 65)
        for x, sc, p in itertools.product(xs, grid, perms):
            want, as_list = _oracle(x, sc, p), list(p)
            out_t, out_l = choices(x, sc, ready=p), choices(x, list(sc), ready=as_list)
            self.assertEqual((out_t, out_l, type(out_t), as_list), (want, want, list, list(p)))
            self.assertIsNot(out_l, as_list)

    def test_castle_without_stable_and_enemy_slots(self) -> None:
        xc, sc = _x(8, (0, 0, 0, 3)), [999, 20, 50, 20]
        self.assertEqual(choices(xc, sc, ready=[38, 7, 93, 4]), [38, 4, 7, 93])
        self.assertEqual(choices(xc, sc, ready=[7, 93, 4]), [4, 7, 93])
        self.assertEqual(choices(xc, sc, ready=[93, 7]), [93, 7])
        for p in (q for r in range(1, 4) for q in itertools.permutations((93, 4, 7), r)):
            got = choices(xc, sc, ready=p)
            self.assertEqual(got, _oracle(xc, sc, p))
            self.assertNotIn(38, got)
        self.assertEqual(choices(_x(0, (0, 0, 1, 0)), sc, ready=[38]), [])
        for slot in range(4):
            enemy = tuple(1 if i == slot else 0 for i in range(4))
            self.assertEqual(choices(_x(8, enemy), [1, 2, 3, 4], ready=[38, 7]), [7, 38])

    def test_strict_validation(self) -> None:
        ok_x, no_e, ok_s, ok_r = _x(8), _x(8, (0, 0, 0, 0)), [1, 2, 3, 4], [38, 93]
        with self.assertRaises(TypeError):
            choices(ok_x, ok_s)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            choices(ok_x, ok_s, ok_r)  # type: ignore[misc]
        for xv, sv, rv in (
            ("bad", ok_s, ok_r), (ok_x, {0: 1}, ok_r), (ok_x, ok_s, {38, 93}), (no_e, ok_s, (u for u in ok_r)),
            (ok_x, ok_s, None), ([True] + ok_x[1:], ok_s, ok_r), (ok_x[:4] + [True, 0, 0, 0] + ok_x[8:], ok_s, ok_r),
            (ok_x[:11] + [False], ok_s, ok_r), ([0.0] + ok_x[1:], ok_s, ok_r), (ok_x, [False, 1, 2, 3], ok_r),
            (no_e, [1, True, 2, 3], []), (ok_x, [1, 2.0, 3, 4], ok_r), (ok_x, ok_s, [True]),
            (no_e, ok_s, [False]), (ok_x, ok_s, [38.0]), (ok_x, ok_s, ["38"]),
        ):
            with self.subTest(xv=xv, sv=sv, rv=rv), self.assertRaises(TypeError):
                choices(xv, sv, ready=rv)
        for xv, sv, rv in (
            ([0] * 11, ok_s, ok_r), ([0] * 13, ok_s, ok_r), ([-1] + ok_x[1:], ok_s, ok_r),
            ([16] + ok_x[1:], ok_s, ok_r), (ok_x[:8] + [1, 0, 0, 8], ok_s, ok_r), (ok_x[:8] + [0, 0, 0, 4], ok_s, ok_r),
            (ok_x, [1, 2, 3], ok_r), (ok_x, [1, 2, 3, 4, 5], ok_r), (ok_x, ok_s, [1]),
            (no_e, ok_s, [39]), (ok_x, ok_s, [38, 38]), (no_e, ok_s, [4, 7, 4]),
        ):
            with self.subTest(xv=xv, sv=sv, rv=rv), self.assertRaises(ValueError):
                choices(xv, sv, ready=rv)
