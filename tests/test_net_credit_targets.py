"""Unit tests for tools.net_credit_targets (hand-computed synthetic values)."""

import copy
import math
import unittest

from tools.net_credit_targets import build


def _case():
    # Row 0: a tie at 2. Row 1: the best guess is not mobile. Row 2: illegal first.
    return {
        "r0": [1, 2.0, 100.0],
        "later": [[9.0, 1.0, 5.0], [7.0, 4.0, 8.0], [0.0, 3.0, -1.0]],
        "prediction": [[0.0, 2.0, 2.0], [9.0, -3.0, -4.0], [1.0, 0.5, 6.0]],
        "legal": [True, True, False],
        "mobile": [[True, True, True], [False, True, True], [True, True, False]],
    }


class NetCreditTargetsTests(unittest.TestCase):
    def test_selection_masks_and_values(self):
        case = _case()
        before = copy.deepcopy(case)
        self.assertEqual(build(**case), {
            "actions": [1, 1, 0],
            "bootstrap": [3.0, -1.0, 101.0],
            "observed": [2.0, 6.0, 100.0],
            "relative": [-0.125, 0.125, 0.0],  # mean 4, spread 4, row 2 left out
        })
        self.assertEqual(case, before)

    def test_later_never_changes_actions_or_bootstrap(self):
        case = _case()
        base = build(**case)
        case["later"] = [[-v for v in row] for row in case["later"]]
        flipped = build(**case)
        self.assertEqual(flipped["actions"], base["actions"])
        self.assertEqual(flipped["bootstrap"], base["bootstrap"])
        self.assertEqual(flipped["observed"], [0.0, -2.0, 100.0])

    def test_spread_floor_and_single_legal(self):
        case = _case()
        case["r0"], case["later"] = [0.0, 0.01, 5.0], [[0.0] * 3 for _ in range(3)]
        side = 0.25 * 0.005 / (0.25 * math.tanh(25 / 300))
        for got, want in zip(build(**case)["relative"], [-side, side, 0.0]):
            self.assertAlmostEqual(got, want, places=15)
        case["legal"] = [False, True, False]
        self.assertEqual(build(**case)["relative"], [0.0, 0.0, 0.0])

    def test_rejects_invalid_inputs(self):
        bad = [("r0", [1.0]), ("r0", (1.0, 2.0, 3.0)), ("legal", [False] * 3),
               ("legal", [1, 1, 0]), ("legal", [True, True])]
        for name in ("later", "prediction", "mobile"):
            rows = _case()[name]
            bad += [(name, None), (name, rows[:2]), (name, rows[:2] + [rows[2][:2]]),
                    (name, [row[:1] for row in rows])]
        for value in (True, None, "1", math.nan, math.inf, -math.inf, 10**400):
            bad.append(("r0", [0.0, 0.0, value]))
            for name in ("later", "prediction"):  # also at a position mobile forbids
                bad.append((name, _case()[name][:2] + [[0.0, 0.0, value]]))
        # Every mobile row needs a True, even for an illegal first action.
        bad += [("mobile", _case()["mobile"][:2] + [row]) for row in ([False] * 3, [1, 0, 0])]
        for name, value in bad:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                build(**{**_case(), name: value})
        narrow = {key: [row[:1] for row in _case()[key]] for key in ("later", "prediction")}
        with self.assertRaises(ValueError):
            build(**{**_case(), **narrow, "mobile": [[True]] * 3})
        with self.assertRaises(ValueError):  # finite inputs whose sum overflows
            build(**{**_case(), "r0": [1e308] * 3, "later": [[1e308] * 3] * 3})


if __name__ == "__main__":
    unittest.main()
