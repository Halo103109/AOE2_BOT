"""Unit tests for training.net_raid_vector."""

from __future__ import annotations

import unittest

from training.net_raid_vector import FORTS, UNITS, encode


class _IntSub(int):
    pass


def _args(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "unit": 448, "fort": 109, "n": 4, "crew": 1, "reach": 600,
        "distance": 600, "worker_distance": 200, "worker_to_fort": 500,
        "army": 2, "workers": 3,
    }
    base.update(overrides)
    return base


class NetRaidVectorTests(unittest.TestCase):
    def test_unit_fort_crew_and_schema(self) -> None:
        for ui, unit in enumerate(UNITS):
            for fi, fort in enumerate(FORTS, 1):
                for crew in (0, 1):
                    got = encode(**_args(unit=unit, fort=fort, crew=crew))
                    self.assertIs(type(got), list)
                    self.assertEqual(len(got), 12)
                    self.assertTrue(all(type(v) is int for v in got))
                    self.assertEqual(got[:4], [8 if i == ui else 0 for i in range(4)])
                    self.assertEqual(got[4:7], [fi, 4, crew * 8])
                    self.assertEqual(got[7:], [6, 4, 4, 2, 3])

    def test_n_reach_army_workers_boundaries(self) -> None:
        for n in range(1, 17):
            self.assertEqual(encode(**_args(n=n))[5], min(n, 15))
        self.assertEqual(encode(**_args(reach=400, distance=400, worker_distance=0, worker_to_fort=400))[7:10], [6, 0, 6])
        self.assertEqual(encode(**_args(reach=1200, distance=1200, worker_distance=0, worker_to_fort=1200))[7:10], [6, 0, 6])
        for army in range(9):
            self.assertEqual(encode(**_args(army=army))[10], army)
        for workers in range(1, 9):
            self.assertEqual(encode(**_args(workers=workers))[11], workers)

    def test_distance_quantization_and_clamping(self) -> None:
        reach = 800
        # Channels 7 and 9: clamp((d - reach + 325) // 50, 0, 15)
        self.assertEqual(encode(**_args(reach=1200, distance=0, worker_distance=0, worker_to_fort=0))[7:10], [0, 0, 0])
        self.assertEqual(encode(**_args(reach=400, distance=3000, worker_distance=3000, worker_to_fort=3000))[7:10], [15, 15, 15])
        for k in range(1, 16):
            edge = reach + 50 * k - 325
            self.assertEqual(encode(**_args(reach=reach, distance=edge - 1, worker_distance=edge - 1, worker_to_fort=0))[7], k - 1)
            self.assertEqual(encode(**_args(reach=reach, distance=edge, worker_distance=edge, worker_to_fort=0))[7], k)
            self.assertEqual(encode(**_args(reach=reach, distance=0, worker_distance=edge - 1, worker_to_fort=edge - 1))[9], k - 1)
            self.assertEqual(encode(**_args(reach=reach, distance=0, worker_distance=edge, worker_to_fort=edge))[9], k)
        # Channel 8: clamp((worker_distance + 25) // 50, 0, 15)
        for k in range(1, 16):
            edge = 50 * k - 25
            self.assertEqual(encode(**_args(distance=1000, worker_distance=edge - 1, worker_to_fort=1000))[8], k - 1)
            self.assertEqual(encode(**_args(distance=1000, worker_distance=edge, worker_to_fort=1000))[8], k)
        self.assertEqual(encode(**_args(distance=1000, worker_distance=775, worker_to_fort=1000))[8], 15)

    def test_triangle_inequality_tolerance(self) -> None:
        for d, wd, wf in ((0, 0, 0), (3, 0, 0), (1003, 500, 500), (500, 1003, 500), (500, 500, 1003)):
            self.assertEqual(len(encode(**_args(distance=d, worker_distance=wd, worker_to_fort=wf))), 12)
        for d, wd, wf in ((4, 0, 0), (0, 4, 0), (0, 0, 4), (1004, 500, 500), (500, 1004, 500), (500, 500, 1004)):
            with self.subTest(d=d, wd=wd, wf=wf), self.assertRaises(ValueError):
                encode(**_args(distance=d, worker_distance=wd, worker_to_fort=wf))

    def test_range_and_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            encode(448, 109, 4, 1, 600, 600, 200, 500, 2, 3)  # type: ignore[misc]
        bad_values = (
            {"unit": 93}, {"fort": 71}, {"n": 0}, {"n": 17}, {"crew": -1}, {"crew": 2},
            {"reach": 399}, {"reach": 1201}, {"army": -1}, {"army": 9}, {"workers": 0}, {"workers": 9},
            {"distance": -1}, {"distance": 3001, "worker_distance": 1500, "worker_to_fort": 1500},
            {"worker_distance": -1}, {"worker_distance": 3001, "distance": 1500, "worker_to_fort": 1500},
            {"worker_to_fort": -1}, {"worker_to_fort": 3001, "distance": 1500, "worker_distance": 1500},
        )
        for overrides in bad_values:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                encode(**_args(**overrides))
        base = _args()
        for key, val in base.items():
            for bad in (True, False, _IntSub(val), float(val), str(val), None):
                with self.subTest(key=key, bad=bad), self.assertRaises(TypeError):
                    encode(**_args(**{key: bad}))
        with self.assertRaises(TypeError):
            encode(**_args(unit=999, workers=True))


if __name__ == "__main__":
    unittest.main()
