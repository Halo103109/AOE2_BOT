from copy import deepcopy
import json
import unittest

from tools import xs_inputs as xi
from training.apprentice import batch_data, student

FEATURES = ["hp", "missing_foe_dist_ct", "foe_dist_ct", "missing_eco_path_in_fire",
            "can_retreat", "can_attack"]
ACTIONS = ["attack", "keep", "retreat"]


def model(**change):
    m = dict(schema=student.SCHEMA, topic="cavalry", features=list(FEATURES),
             actions=list(ACTIONS), mean=[0.0] * 6, scale=[1.0] * 6,
             w1=[[0.5] * 6], b1=[0.0], w2=[[1.0], [0.0], [-1.0]], b2=[0.0] * 3)
    m.update(change)
    return m


def obs(**change):
    x = dict(hp=40, foe_dist_ct=7, eco_path_in_fire=0, fixed=3)
    x.update(change)
    return x


class Describe(unittest.TestCase):
    def test_layout_is_ordered_and_serializable(self):
        student.check(model())
        d = xi.describe(model())
        self.assertEqual(json.loads(json.dumps(d)), d)
        self.assertEqual((d["feature_goals"], d["legal_goals"], d["result_goal"]),
                         (12300, 12600, 12700))
        self.assertEqual([(r["goal"], r["name"], r["kind"], r["source"]) for r in d["features"]], [
            (12300, "hp", "raw", "hp"),
            (12301, "missing_foe_dist_ct", "missing", "foe_dist_ct"),
            (12302, "foe_dist_ct", "raw", "foe_dist_ct"),
            (12303, "missing_eco_path_in_fire", "missing", "eco_path_in_fire"),
            (12304, "can_retreat", "legal", "retreat"),
            (12305, "can_attack", "legal", "attack")])
        self.assertEqual(d["actions"], [dict(goal=12600, name="attack"),
                                        dict(goal=12601, name="keep"),
                                        dict(goal=12602, name="retreat")])
        self.assertEqual(d["counts"], dict(raw=2, missing=2, legal=2))
        self.assertEqual(d["raw_inputs"], [
            dict(name="eco_path_in_fire", kind="flag_sentinel_-1"),
            dict(name="foe_dist_ct", kind="distance_sentinel_99999"),
            dict(name="hp", kind="int")])
        self.assertEqual(d["raw_input_kinds"],
                         {"distance_sentinel_99999": 1, "flag_sentinel_-1": 1, "int": 1})

    def test_rejects_invalid_or_unmappable_models(self):
        with self.assertRaises(ValueError):
            xi.describe(model(schema="other"))
        with self.assertRaises(TypeError):
            xi.describe([])
        for bad in ("can_charge", "missing_hp"):
            features = FEATURES[:-1] + [bad]
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, bad):
                xi.describe(model(features=features))


class Encode(unittest.TestCase):
    def test_matches_training_transform_in_order(self):
        x, legal = obs(foe_dist_ct=batch_data.SENTINEL), ["retreat", "keep"]
        out = xi.encode(model(), x, legal)
        want = batch_data.transformed(model(), x, legal)
        self.assertEqual([out[12300 + i] for i in range(6)], [want[k] for k in FEATURES])
        self.assertEqual([out[12300 + i] for i in range(6)], [40, 1, 0, 0, 1, 0])
        self.assertEqual([out[12600 + j] for j in range(3)], [0, 1, 1])
        self.assertEqual(set(out), {*range(12300, 12306), *range(12600, 12603)})
        self.assertNotIn(xi.RESULT_GOAL, out)
        self.assertTrue(all(type(k) is int and type(v) is int for k, v in out.items()))

    def test_flag_sentinel_and_present_distance(self):
        out = xi.encode(model(), obs(eco_path_in_fire=-1, foe_dist_ct=0), ["attack"])
        self.assertEqual([out[12300 + i] for i in range(6)], [40, 0, 0, 1, 0, 1])

    def test_unknown_actions_get_no_slot_and_empty_menu_is_zero(self):
        for legal in ([], ["charge"], ["charge", "flee"]):
            with self.subTest(legal=legal):
                out = xi.encode(model(), obs(), legal)
                self.assertEqual([out[k] for k in (12304, 12305, 12600, 12601, 12602)], [0] * 5)
                self.assertEqual(len(out), 9)
        out = xi.encode(model(), obs(), ["charge", "keep"])
        self.assertEqual([out[12600 + j] for j in range(3)], [0, 1, 0])

    def test_absent_inputs_are_errors_not_zero(self):
        for key in ("hp", "foe_dist_ct", "eco_path_in_fire"):
            x = obs()
            del x[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                xi.encode(model(), x, [])

    def test_strict_value_contract(self):
        edge = xi.encode(model(), obs(hp=2**24, fixed=-2**24), [])
        self.assertEqual(edge[12300], 2**24)
        for value, error in ((True, TypeError), (False, TypeError), (1.0, TypeError),
                             ("1", TypeError), (None, TypeError), (2**24 + 1, ValueError),
                             (-2**24 - 1, ValueError), (2**31, ValueError)):
            for key in ("hp", "fixed"):
                with self.subTest(value=value, key=key), self.assertRaises(error):
                    xi.encode(model(), obs(**{key: value}), [])

    def test_strict_key_and_menu_contract(self):
        for x in ({**obs(), "can_keep": 1}, {**obs(), "missing_hp": 0}, {**obs(), 3: 1}, []):
            with self.subTest(x=x), self.assertRaises((TypeError, ValueError)):
                xi.encode(model(), x, [])
        for legal in (("keep",), ["keep", "keep"], ["keep", 1], [""], [True]):
            with self.subTest(legal=legal), self.assertRaises((TypeError, ValueError)):
                xi.encode(model(), obs(), legal)

    def test_encoder_parses_once_and_ignores_later_mutation(self):
        m = model()
        enc = xi.Encoder(m)
        before = enc.encode(obs(), ["attack"])
        m["features"].reverse()
        m["actions"].append("charge")
        self.assertEqual(enc.encode(obs(), ["attack"]), before)
        self.assertEqual(before, xi.encode(model(), obs(), ["attack"]))
        self.assertEqual(xi.encode(model(), obs(extra=9), ["attack"]), before)
        self.assertEqual(student.predict(model(), batch_data.transformed(model(), obs(), ACTIONS),
                                         ACTIONS), "attack")


if __name__ == "__main__":
    unittest.main()
