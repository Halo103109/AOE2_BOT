"""Boundary unit tests for tools.net_guard.switch."""

from __future__ import annotations

import unittest

from tools.net_guard import switch


def _x(
    *,
    own_arch: int = 4,
    own_skirm: int = 1,
    enemy_skirm: int = 2,
    castle: int = 0,
) -> list[int]:
    return [0, 0, own_arch, own_skirm, 0, 0, 0, enemy_skirm, 0, 0, 0, castle]


def _kw(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "row": 15,
        "unit": 4,
        "demand": 0,
        "archer_ready": True,
        "skirm_ready": True,
        "food": 75,
        "wood": 35,
        "now": 0,
        "next_allowed": -1,
    }
    base.update(overrides)
    return base


class NetGuardTests(unittest.TestCase):
    def test_passing_boundaries(self) -> None:
        x = _x()
        scores = [999, 999, 10, 11]
        self.assertIs(switch(x, scores, **_kw()), True)
        self.assertEqual((x, scores), (_x(), [999, 999, 10, 11]))
        self.assertIs(switch(tuple(x), tuple(scores), **_kw(now=100, next_allowed=100)), True)
        self.assertIs(switch(_x(castle=8), [-10**30, 10**30, -10**30, -10**30 + 1], **_kw(now=-1, next_allowed=-1)), True)
        self.assertIs(switch(_x(own_arch=5, own_skirm=2), scores, **_kw()), True)
        self.assertIs(switch(_x(own_arch=15, own_skirm=7), scores, **_kw()), True)

    def test_single_factor_failures(self) -> None:
        scores = [0, 0, 10, 11]
        cases = (
            (_x(), scores, _kw(row=14)),
            (_x(), scores, _kw(row=16)),
            (_x(), scores, _kw(row=-1)),
            (_x(), [0, 0, 50, 10], _kw(unit=7)),
            (_x(), scores, _kw(unit=7)),
            (_x(), scores, _kw(unit=38)),
            (_x(), scores, _kw(unit=93)),
            (_x(), scores, _kw(demand=-1)),
            (_x(), scores, _kw(archer_ready=False)),
            (_x(), scores, _kw(skirm_ready=False)),
            (_x(), scores, _kw(food=74)),
            (_x(), scores, _kw(food=-5)),
            (_x(), scores, _kw(wood=34)),
            (_x(), scores, _kw(wood=-5)),
            (_x(), scores, _kw(now=99, next_allowed=100)),
            (_x(), scores, _kw(now=-2, next_allowed=-1)),
            (_x(enemy_skirm=1), scores, _kw()),
            (_x(enemy_skirm=0), scores, _kw()),
            (_x(own_arch=3, own_skirm=0), scores, _kw()),
            (_x(own_arch=4, own_skirm=2), scores, _kw()),
            (_x(own_arch=5, own_skirm=3), scores, _kw()),
            (_x(own_arch=15, own_skirm=8), scores, _kw()),
            (_x(), [0, 0, 10, 10], _kw()),
            (_x(), [0, 0, 11, 10], _kw()),
        )
        for xv, sv, kw in cases:
            with self.subTest(x=xv, scores=sv, kw=kw):
                self.assertIs(switch(xv, sv, **kw), False)

    def test_own_archer_skirm_ratio_grid(self) -> None:
        scores = [0, 0, -5, -4]
        kw = _kw()
        for own_arch in range(16):
            for own_skirm in range(16):
                want = own_arch >= 4 and 2 * own_skirm < own_arch
                self.assertIs(switch(_x(own_arch=own_arch, own_skirm=own_skirm), scores, **kw), want)

    def test_strict_validation(self) -> None:
        ok_x, ok_s = _x(), [0, 0, 10, 11]
        with self.assertRaises(TypeError):
            switch(ok_x, ok_s)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            switch(ok_x, ok_s, 15)  # type: ignore[misc]

        for xv, sv in (
            ("bad", ok_s),
            (ok_x, {0: 1}),
            ([True] + ok_x[1:], ok_s),
            (ok_x, [0, 0, 10, True]),
            (ok_x, [0, 0, 10.0, 11]),
        ):
            with self.subTest(x=xv, scores=sv), self.assertRaises(TypeError):
                switch(xv, sv, **_kw(row=0))

        for xv, sv in (
            ([0] * 11, ok_s),
            ([0] * 13, ok_s),
            (_x(enemy_skirm=16), ok_s),
            (ok_x[:11] + [4], ok_s),
            (ok_x, [1, 2, 3]),
            (ok_x, [1, 2, 3, 4, 5]),
        ):
            with self.subTest(x=xv, scores=sv), self.assertRaises(ValueError):
                switch(xv, sv, **_kw(row=0))

        for flag in ("archer_ready", "skirm_ready"):
            for bad in (1, 0, None, "True"):
                kw = _kw(row=0)
                kw[flag] = bad
                with self.subTest(flag=flag, bad=bad), self.assertRaises(TypeError):
                    switch(ok_x, ok_s, **kw)

        class IntSub(int):
            pass

        for field in ("row", "unit", "demand", "food", "wood", "now", "next_allowed"):
            for bad in (True, False, IntSub(1), 1.0, "1", None):
                kw = _kw(row=0)
                kw[field] = bad
                with self.subTest(field=field, bad=bad), self.assertRaises(TypeError):
                    switch(ok_x, ok_s, **kw)


if __name__ == "__main__":
    unittest.main()
