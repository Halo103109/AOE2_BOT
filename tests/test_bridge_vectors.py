import json
import unittest

from tools import bridge_vectors as bv, xs_bridge
from training.apprentice import student

FEATURES = ["hp", "missing_foe_dist_ct", "foe_dist_ct", "missing_eco_path_in_fire",
            "can_retreat", "can_attack"]
ACTIONS = ["attack", "keep", "retreat"]


def layout():
    return xs_bridge.describe(dict(
        schema=student.SCHEMA, topic="cavalry", features=list(FEATURES), actions=list(ACTIONS),
        mean=[0.0] * 6, scale=[1.0] * 6, w1=[[0.5] * 6], b1=[0.0],
        w2=[[1.0], [0.0], [-1.0]], b2=[0.0] * 3))


def row(legal, **x):
    base = dict(hp=40, foe_dist_ct=7, eco_path_in_fire=0, fixed=3)
    base.update(x)
    return dict(topic="cavalry", x=base, legal=list(legal), label="keep", group="g", y=2)


class Select(unittest.TestCase):
    def test_one_probe_per_output_prefers_wider_menu_and_first_tie(self):
        rows = [row(["keep"], hp=1),
                row(["keep", "attack"], hp=2),
                row(["retreat", "keep", "charge"], hp=3, foe_dist_ct=99999),
                row(["keep", "retreat"], hp=4),
                row(["attack", "keep", "retreat"], hp=5, eco_path_in_fire=-1),
                row(["charge"], hp=6)]
        out = bv.select(layout(), iter(rows), iter([1, 1, 2, 1, 0, -1]))
        # raw order is eco_path_in_fire, foe_dist_ct, hp; extra "fixed" and labels are dropped
        self.assertEqual(out, [
            dict(index=4, action=0, raw=[-1, 7, 5], masks=[1, 1, 1]),
            dict(index=1, action=1, raw=[0, 7, 2], masks=[1, 1, 0]),
            dict(index=2, action=2, raw=[0, 99999, 3], masks=[0, 1, 1])])
        self.assertEqual(json.loads(json.dumps(out)), out)

    def test_labels_and_extra_fields_never_change_the_result(self):
        rows = [row(["keep", "attack"]), row(["attack", "keep", "retreat"], hp=9)]
        relabeled = [dict(r, label="attack", y=0, group="h", score=9.5) for r in rows]
        self.assertEqual(bv.select(layout(), rows, [0, 2]),
                         bv.select(layout(), relabeled, [0, 2]))

    def test_empty_input_and_abstain_only(self):
        self.assertEqual(bv.select(layout(), [], []), [])
        self.assertEqual(bv.select(layout(), [row([]), row(["charge"])], [-1, -1]), [])

    def test_rejects_bad_rows_and_choices(self):
        good = row(["keep"])
        cases = [
            (dict(good, topic="siege"), 1, ValueError),
            ({k: v for k, v in good.items() if k != "legal"}, 1, ValueError),
            ({k: v for k, v in good.items() if k != "x"}, 1, ValueError),
            (row(["keep"], hp=None), 1, TypeError),
            (dict(good, x={k: v for k, v in good["x"].items() if k != "hp"}), 1, ValueError),
            (row(["keep"], hp=True), 1, TypeError),
            (row(["keep"], hp=1.0), 1, TypeError),
            (row(["keep"], hp=(1 << 24) + 1), 1, ValueError),
            (row(["keep"], fixed=-(1 << 24) - 1), 1, ValueError),
            (row(["keep"], can_keep=1), 1, ValueError),
            (dict(good, legal="keep"), 1, TypeError),
            (dict(good, legal=["keep", ""]), 1, TypeError),
            (dict(good, legal=["keep", "keep"]), 1, ValueError),
            (good, 0, ValueError),
            (good, 3, ValueError),
            (good, -1, ValueError),
            (good, True, TypeError),
            (good, 1.0, TypeError),
            (row(["charge"]), 1, ValueError),
            ([good], 1, TypeError),
        ]
        for bad, choice, error in cases:
            with self.subTest(bad=bad, choice=choice), self.assertRaises(error):
                bv.select(layout(), [good, bad], [1, choice])

    def test_boundary_values_and_unknown_actions_are_accepted(self):
        rows = [row(["charge", "attack"], hp=1 << 24, fixed=-(1 << 24))]
        self.assertEqual(bv.select(layout(), rows, [0]),
                         [dict(index=0, action=0, raw=[0, 7, 1 << 24], masks=[1, 0, 0])])

    def test_rows_and_choices_must_pair_up(self):
        for choices in ([1], [1, 1, 1]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                bv.select(layout(), [row(["keep"]), row(["keep"])], choices)


if __name__ == "__main__":
    unittest.main()
