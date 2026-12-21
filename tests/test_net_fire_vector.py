"""Unit tests for tools.net_fire_vector."""

from __future__ import annotations

import unittest

from tools import net_lure as lure
from tools.net_fire_vector import FORTS, REACH, REQUIRED, UNITS, derive, recommend

_UNIT_ID = dict(zip(lure.TROOPS, UNITS, strict=True))
_FORT_ID = dict(zip(lure.DEFENSES, FORTS, strict=True))


class _IntSub(int):
    pass


def _frame(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "mode": 0,
        "n": 4,
        "majority": 4,
        "unit": 448,
        "upgrade": 448,
        "fort": 109,
        "reach": 600,
        "crew": 1,
        "army": 2,
        "total": 5,
        "distance": 600,
    }
    base.update(overrides)
    return base


class NetFireVectorTests(unittest.TestCase):
    def test_cross_validate_with_net_lure_design(self) -> None:
        total_cases = 0
        for rows in lure.design().values():
            for case in rows:
                uid = _UNIT_ID[case["unit"]]
                fid = _FORT_ID[case["fort"]]
                reach = REACH[fid]
                self.assertEqual(reach, lure.REACH[case["fort"]] * 100)
                expected = lure.vector(case)
                for mode in (0, 1):
                    frame = {
                        "mode": mode,
                        "n": case["n"],
                        "majority": case["n"],
                        "unit": uid,
                        "upgrade": uid,
                        "fort": fid,
                        "reach": reach,
                        "crew": int(case["occupied"]),
                        "army": case["army"],
                        "total": case["army"] + case["workers"],
                        "distance": reach + (case["band"] - 5) * 50,
                    }
                    got = derive(frame)
                    self.assertEqual(got, expected)
                    self.assertIs(type(got), list)
                    self.assertTrue(all(type(v) is int for v in got))
                    is_empty_tc = case["fort"] == "town_center" and not case["occupied"]
                    self.assertIs(recommend(got, [0, 0, 10, 11]), not is_empty_tc)
                    self.assertIs(recommend(got, [0, 0, 10, 10]), False)
                    self.assertIs(recommend(got, [0, 0, 11, 10]), False)
                total_cases += 1
        self.assertEqual(total_cases, 3648)

    def test_unit_fort_onehot_order_and_extra_keys(self) -> None:
        for ui, (uname, uid) in enumerate(zip(lure.TROOPS, UNITS, strict=True)):
            for fi, (fname, fid) in enumerate(zip(lure.DEFENSES, FORTS, strict=True)):
                for crew in (0, 1):
                    frame = _frame(
                        mode=1,
                        n=1 if crew == 0 else 8,
                        majority=1 if crew == 0 else 8,
                        unit=uid,
                        upgrade=uid,
                        fort=fid,
                        reach=REACH[fid],
                        crew=crew,
                        army=0,
                        total=6,
                        distance=REACH[fid],
                        extra_note="ignored",
                        extra_flag=True,
                    )
                    snapshot = dict(frame)
                    got = derive(frame)
                    self.assertEqual(frame, snapshot)
                    want = lure.vector({
                        "unit": uname,
                        "fort": fname,
                        "n": frame["n"],
                        "occupied": bool(crew),
                        "band": 5,
                        "army": 0,
                        "workers": 6,
                    })
                    self.assertEqual(got, want)
                    self.assertEqual(got[:4], [8 if i == ui else 0 for i in range(4)])
                    self.assertEqual(got[4:7], [8 if i == fi else 0 for i in range(3)])
                    self.assertEqual(got[8], 8 * crew)

    def test_distance_and_band_discrete_boundaries(self) -> None:
        for fid, reach in REACH.items():
            self.assertIsNone(derive(_frame(fort=fid, reach=reach, distance=reach - 251)))
            self.assertIsNone(derive(_frame(fort=fid, reach=reach, distance=reach + 501)))
            for dist in range(reach - 250, reach + 501):
                got = derive(_frame(fort=fid, reach=reach, distance=dist))
                self.assertIsNotNone(got)
                expected_band = (dist - reach + 275) // 50
                self.assertEqual(got[9], expected_band)
                self.assertTrue(0 <= got[9] <= 15)
            # Explicit step transitions for all 15 band boundaries plus endpoints
            self.assertEqual(derive(_frame(fort=fid, reach=reach, distance=reach - 250))[9], 0)
            for band in range(1, 16):
                edge = reach + 50 * band - 275
                self.assertEqual(derive(_frame(fort=fid, reach=reach, distance=edge - 1))[9], band - 1)
                self.assertEqual(derive(_frame(fort=fid, reach=reach, distance=edge))[9], band)
            self.assertEqual(derive(_frame(fort=fid, reach=reach, distance=reach + 500))[9], 15)

    def test_army_and_total_boundaries(self) -> None:
        for army in range(-1, 6):
            for total in range(-1, 13):
                got = derive(_frame(army=army, total=total))
                workers = total - army
                if 0 <= army <= 4 and 0 <= workers <= 6:
                    self.assertIsNotNone(got)
                    self.assertEqual(got[10], army)
                    self.assertEqual(got[11], workers)
                else:
                    self.assertIsNone(got)

    def test_domain_rejections(self) -> None:
        cases = (
            {"mode": -1},
            {"mode": 2},
            {"n": 0, "majority": 0},
            {"n": -1, "majority": -1},
            {"n": 9, "majority": 9},
            {"n": 4, "majority": 3},
            {"n": 4, "majority": 5},
            {"n": 1, "majority": 0},
            {"unit": 93, "upgrade": 93},
            {"unit": 546, "upgrade": 546},
            {"unit": 448, "upgrade": 546},
            {"unit": 38, "upgrade": 283},
            {"unit": 4, "upgrade": 24},
            {"unit": 7, "upgrade": 6},
            {"unit": 448, "upgrade": 38},
            {"fort": 71, "reach": 800},
            {"fort": 234, "reach": 800},
            {"fort": 621, "reach": 600},
            {"fort": 109, "reach": 599},
            {"fort": 109, "reach": 601},
            {"fort": 109, "reach": 800},
            {"fort": 79, "reach": 600},
            {"fort": 79, "reach": 799},
            {"fort": 79, "reach": 801},
            {"fort": 79, "reach": 900},
            {"fort": 82, "reach": 600},
            {"fort": 82, "reach": 799},
            {"fort": 82, "reach": 801},
            {"fort": 82, "reach": 900},
            {"crew": -1},
            {"crew": 2},
            {"crew": 8},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.assertIsNone(derive(_frame(**overrides)))

    def test_missing_keys_and_non_plain_int_return_none(self) -> None:
        for bad_frame in (None, [], (), 123, "frame"):
            with self.subTest(bad_frame=bad_frame):
                self.assertIsNone(derive(bad_frame))

        base = _frame(mode=1, n=1, majority=1, crew=1, army=1, total=1)
        self.assertIsNotNone(derive(base))
        for key in REQUIRED:
            missing = dict(base)
            del missing[key]
            with self.subTest(missing=key):
                self.assertIsNone(derive(missing))

            val = base[key]
            bad_values = (True, False, _IntSub(val), float(val), str(val), None, [val])
            for bad in bad_values:
                mutated = dict(base)
                mutated[key] = bad
                with self.subTest(key=key, bad=bad):
                    self.assertIsNone(derive(mutated))

    def test_empty_tc_and_recommend_gate(self) -> None:
        empty_tc = derive(_frame(fort=109, reach=600, crew=0))
        self.assertEqual(empty_tc, [8, 0, 0, 0, 8, 0, 0, 4, 0, 5, 2, 3])
        self.assertIs(recommend(empty_tc, [0, 0, -100, 100]), False)
        self.assertIs(recommend(tuple(empty_tc), (999, -999, 0, 1)), False)

        # Occupied TC, empty/occupied tower, and empty/occupied castle are all eligible.
        eligible = (
            derive(_frame(fort=109, reach=600, crew=1)),
            derive(_frame(fort=79, reach=800, crew=0)),
            derive(_frame(fort=79, reach=800, crew=1)),
            derive(_frame(fort=82, reach=800, crew=0)),
            derive(_frame(fort=82, reach=800, crew=1)),
        )
        for x in eligible:
            self.assertIsNotNone(x)
            self.assertIs(recommend(x, [999, -999, 10, 11]), True)
            self.assertIs(recommend(tuple(x), (-10**30, 10**30, -10**30, -10**30 + 1)), True)
            self.assertIs(recommend(x, [0, 0, 10, 10]), False)
            self.assertIs(recommend(x, [0, 0, 11, 10]), False)

        # None vector always returns False.
        self.assertIs(recommend(None, [0, 0, 0, 10]), False)
        self.assertIs(recommend(None, None), False)
        self.assertIs(recommend(derive(_frame(mode=2)), [0, 0, 0, 10]), False)

    def test_recommend_strict_validation(self) -> None:
        ok_x = derive(_frame(fort=79, reach=800, crew=0))
        empty_tc = derive(_frame(fort=109, reach=600, crew=0))
        ok_s = [0, 0, 1, 2]

        for xv, sv in (
            ("bad", ok_s),
            (ok_x, "bad"),
            (ok_x, {0: 1}),
            ([True] + ok_x[1:], ok_s),
            ([_IntSub(8)] + ok_x[1:], ok_s),
            (ok_x, [0, 0, 1, True]),
            (ok_x, [0, 0, 1.0, 2]),
            (empty_tc, [0, 0, 1, False]),
            (empty_tc, None),
        ):
            with self.subTest(x=xv, scores=sv), self.assertRaises(TypeError):
                recommend(xv, sv)

        for xv, sv in (
            ([0] * 11, ok_s),
            ([0] * 13, ok_s),
            ([0, 0, 0, 0, 8, 0, 0, 1, 8, 5, 0, 0], ok_s),
            ([8, 8, 0, 0, 8, 0, 0, 1, 8, 5, 0, 0], ok_s),
            ([4, 4, 0, 0, 8, 0, 0, 1, 8, 5, 0, 0], ok_s),
            ([8, 0, 0, 0, 0, 0, 0, 1, 8, 5, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 8, 0, 1, 8, 5, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 0, 8, 5, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 9, 8, 5, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 1, 5, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 8, -1, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 8, 16, 0, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 8, 5, -1, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 8, 5, 5, 0], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 8, 5, 0, -1], ok_s),
            ([8, 0, 0, 0, 8, 0, 0, 1, 8, 5, 0, 7], ok_s),
            (ok_x, [1, 2, 3]),
            (ok_x, [1, 2, 3, 4, 5]),
            (empty_tc, [1, 2, 3]),
        ):
            with self.subTest(x=xv, scores=sv), self.assertRaises(ValueError):
                recommend(xv, sv)


if __name__ == "__main__":
    unittest.main()
