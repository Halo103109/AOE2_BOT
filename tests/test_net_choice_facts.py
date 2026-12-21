"""Unit tests for tools.net_choice_facts.derive."""

from __future__ import annotations

import unittest

from tools.net_choice_facts import derive


def _x(**overrides: int) -> list[int]:
    vals = [1, 2, 6, 3, 4, 5, 7, 8, 0, 8, 0, 0]
    index = {
        "own_knight": 0,
        "own_spear": 1,
        "own_archer": 2,
        "own_skirm": 3,
        "enemy_knight": 4,
        "enemy_spear": 5,
        "enemy_archer": 6,
        "enemy_skirm": 7,
    }
    for key, val in overrides.items():
        vals[index[key]] = val
    return vals


def _raw(**overrides: int) -> list[int]:
    fields = (
        "food",
        "wood",
        "gold",
        "vill_food",
        "vill_wood",
        "vill_gold",
        "vill_total",
        "archer_live",
        "archer_total",
        "skirm_live",
        "skirm_total",
        "civ_id",
        "enemy_scout",
        "res0",
        "res1",
    )
    data = {
        "food": 95,
        "wood": 124,
        "gold": 165,
        "vill_food": 9,
        "vill_wood": 10,
        "vill_gold": 4,
        "vill_total": 25,
        "archer_live": 6,
        "archer_total": 8,
        "skirm_live": 3,
        "skirm_total": 4,
        "civ_id": 7,
        "enemy_scout": 2,
        "res0": 0,
        "res1": 0,
    }
    data.update(overrides)
    return [data[name] for name in fields]


class NetChoiceFactsTests(unittest.TestCase):
    def test_valid_mapping_and_immutability(self) -> None:
        x = _x()
        raw = _raw()
        x_copy, raw_copy = list(x), list(raw)

        res = derive(x, raw)
        self.assertEqual(set(res.keys()), {"x", "excess", "archer_gap", "skirm_gap", "valid"})
        self.assertEqual(res, {
            "x": [6, 3, 7, 8, 5, 2, 9, 12, 11, 9, 10, 4],
            "excess": 0,
            "archer_gap": 2,
            "skirm_gap": 1,
            "valid": True,
        })
        self.assertIs(type(res["x"]), list)
        self.assertTrue(all(type(v) is int for v in res["x"]))
        self.assertIs(res["valid"], True)
        self.assertEqual((x, raw), (x_copy, raw_copy))

        # Tuples accepted; unused x slots (0..15) and reserved raw[13:15] ignored.
        x_alt = [15, 14, 6, 3, 13, 5, 7, 8, 12, 11, 10, 9]
        raw_alt = _raw(res0=-1, res1=999999)
        self.assertEqual(derive(tuple(x_alt), tuple(raw_alt)), res)

    def test_quantization_and_clamping_boundaries(self) -> None:
        for food, want_f in ((0, 0), (9, 0), (10, 1), (19, 1), (149, 14), (150, 15), (159, 15), (999, 15)):
            with self.subTest(food=food):
                res = derive(_x(), _raw(food=food))
                self.assertEqual(res["x"][6], want_f)
                self.assertIs(res["valid"], True)

        for wood, want_w in ((0, 0), (9, 0), (10, 1), (149, 14), (150, 15), (500, 15)):
            with self.subTest(wood=wood):
                res = derive(_x(), _raw(wood=wood))
                self.assertEqual(res["x"][7], want_w)
                self.assertIs(res["valid"], True)

        for gold, want_g in ((0, 0), (14, 0), (15, 1), (29, 1), (224, 14), (225, 15), (239, 15), (999, 15)):
            with self.subTest(gold=gold):
                res = derive(_x(), _raw(gold=gold))
                self.assertEqual(res["x"][8], want_g)
                self.assertIs(res["valid"], True)

        # Values above 15 clamp cleanly in output while staying valid when consistent.
        res = derive(
            _x(own_archer=15, own_skirm=15),
            _raw(
                enemy_scout=23,
                vill_food=18,
                vill_wood=16,
                vill_gold=20,
                vill_total=54,
                archer_live=19,
                archer_total=22,
                skirm_live=16,
                skirm_total=16,
            ),
        )
        self.assertEqual(res["x"][0:2], [15, 15])
        self.assertEqual(res["x"][5], 15)
        self.assertEqual(res["x"][9:12], [15, 15, 15])
        self.assertEqual(res["excess"], 0)
        self.assertEqual(res["archer_gap"], 3)
        self.assertEqual(res["skirm_gap"], 0)
        self.assertIs(res["valid"], True)

        # Zero gatherers, zero army, minimal positive civ_id and vill_total.
        zero = derive(
            [0] * 12,
            _raw(
                food=0,
                wood=0,
                gold=0,
                vill_food=0,
                vill_wood=0,
                vill_gold=0,
                vill_total=1,
                archer_live=0,
                archer_total=0,
                skirm_live=0,
                skirm_total=0,
                civ_id=1,
                enemy_scout=0,
            ),
        )
        self.assertEqual(zero, {
            "x": [0] * 12,
            "excess": 0,
            "archer_gap": 0,
            "skirm_gap": 0,
            "valid": True,
        })

    def test_count_anomalies_return_invalid(self) -> None:
        # Negative in any of the first 13 raw slots -> valid=False (never raises).
        for idx in range(13):
            with self.subTest(neg_index=idx):
                raw = _raw()
                raw[idx] = -1
                res = derive(_x(), raw)
                self.assertIs(res["valid"], False)
                self.assertTrue(all(0 <= v <= 15 for v in res["x"]))

        # Negative live count must still be invalid even when x[2:4] is 0 (clamp(-1) == 0).
        self.assertIs(
            derive(_x(own_archer=0), _raw(archer_live=-1, archer_total=0))["valid"],
            False,
        )
        self.assertIs(
            derive(_x(own_skirm=0), _raw(skirm_live=-1, skirm_total=0))["valid"],
            False,
        )
        # Negative resources clamp to 0 in output x.
        neg_res = derive(_x(), _raw(food=-1, wood=-25, gold=-15, enemy_scout=-3))
        self.assertEqual(neg_res["x"][5:9], [0, 0, 0, 0])
        self.assertIs(neg_res["valid"], False)

        # civ_id == 0 and vill_total == 0.
        self.assertIs(derive(_x(), _raw(civ_id=0))["valid"], False)
        zero_v = derive(_x(), _raw(vill_food=0, vill_wood=0, vill_gold=0, vill_total=0))
        self.assertEqual(zero_v["excess"], 0)
        self.assertIs(zero_v["valid"], False)

        # Gatherer excess uses unclamped counts, including above-15 saturation.
        over = derive(_x(), _raw(vill_food=16, vill_wood=0, vill_gold=0, vill_total=15))
        self.assertEqual(over["x"][9], 15)
        self.assertEqual(over["excess"], 1)
        self.assertIs(over["valid"], False)

        over_small = derive(_x(), _raw(vill_food=5, vill_wood=5, vill_gold=5, vill_total=12))
        self.assertEqual(over_small["excess"], 3)
        self.assertIs(over_small["valid"], False)

        # Negative archer_gap / skirm_gap.
        a_neg = derive(_x(own_archer=15), _raw(archer_live=18, archer_total=17))
        self.assertEqual(a_neg["archer_gap"], -1)
        self.assertIs(a_neg["valid"], False)

        s_neg = derive(_x(own_skirm=3), _raw(skirm_live=3, skirm_total=2))
        self.assertEqual(s_neg["skirm_gap"], -1)
        self.assertIs(s_neg["valid"], False)

        # Live counts disagreeing with x[2:4] (before or after clamping).
        for xv, rv in (
            (_x(own_archer=6), _raw(archer_live=5, archer_total=6)),
            (_x(own_archer=6), _raw(archer_live=7, archer_total=7)),
            (_x(own_archer=14), _raw(archer_live=16, archer_total=16)),
            (_x(own_archer=15), _raw(archer_live=14, archer_total=15)),
            (_x(own_skirm=3), _raw(skirm_live=2, skirm_total=3)),
            (_x(own_skirm=3), _raw(skirm_live=4, skirm_total=4)),
            (_x(own_skirm=14), _raw(skirm_live=18, skirm_total=18)),
        ):
            with self.subTest(x=xv[2:4], live=(rv[7], rv[9])):
                res = derive(xv, rv)
                self.assertIs(res["valid"], False)
                self.assertEqual(res["x"][0:2], xv[2:4])

    def test_invalid_types_lengths_and_x_bounds_raise(self) -> None:
        ok_x, ok_raw = _x(), _raw()

        class IntSub(int):
            pass

        for bad_x in (None, "012345678901", bytes(12), {0: 0}, (i for i in range(12))):
            with self.subTest(bad_x=bad_x), self.assertRaises(TypeError):
                derive(bad_x, ok_raw)

        for bad_raw in (None, "0" * 15, bytes(15), {0: 0}, (0 for _ in range(15))):
            with self.subTest(bad_raw=bad_raw), self.assertRaises(TypeError):
                derive(ok_x, bad_raw)

        for bad_len_x in ([], [0] * 11, [0] * 13):
            with self.subTest(len_x=len(bad_len_x)), self.assertRaises(ValueError):
                derive(bad_len_x, ok_raw)

        for bad_len_raw in ([], [0] * 14, [0] * 16):
            with self.subTest(len_raw=len(bad_len_raw)), self.assertRaises(ValueError):
                derive(ok_x, bad_len_raw)

        for bad_elem in (True, False, 1.0, "1", None, IntSub(1)):
            with self.subTest(x_elem=bad_elem), self.assertRaises(TypeError):
                derive([bad_elem] + ok_x[1:], ok_raw)
            for slot in (0, 12, 13, 14):
                raw = list(ok_raw)
                raw[slot] = bad_elem  # type: ignore[call-overload]
                with self.subTest(raw_slot=slot, raw_elem=bad_elem), self.assertRaises(TypeError):
                    derive(ok_x, raw)

        for idx in range(12):
            for bad_val in (-1, 16):
                xv = list(ok_x)
                xv[idx] = bad_val
                with self.subTest(x_idx=idx, bad_val=bad_val), self.assertRaises(ValueError):
                    derive(xv, ok_raw)


if __name__ == "__main__":
    unittest.main()
