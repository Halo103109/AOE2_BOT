import unittest

from tools import xs_inputs as xi
from tools import xs_observe as xo
from tools.xs_observe_vm import Program
from training.apprentice import batch_data, student


FEATURES = [
    "hp",
    "missing_foe_dist_ct",
    "foe_dist_ct",
    "missing_eco_path_in_fire",
    "eco_path_in_fire",
    "can_retreat",
    "can_attack",
]
ACTIONS = ["attack", "keep", "retreat"]


def make_model(features=FEATURES, actions=ACTIONS, **change):
    f, a = len(features), len(actions)
    m = dict(
        schema=student.SCHEMA,
        topic="cavalry",
        features=list(features),
        actions=list(actions),
        mean=[0.0] * f,
        scale=[1.0] * f,
        w1=[[0.5] * f],
        b1=[0.0],
        w2=[[float(a - i)] for i in range(a)],
        b2=[0.0] * a,
    )
    m.update(change)
    return m


class Harness:
    def __init__(self, model):
        self.model = model
        self.desc = xi.describe(model)
        self.program = Program(xo.render(model))
        self.goals = {}
        self.predict_calls = 0

    def _predict(self, goals):
        self.predict_calls += 1
        legal = [a["name"] for a in self.desc["actions"] if goals.get(a["goal"], 0) == 1]
        if not legal:
            return -1
        x = {f["name"]: goals[f["goal"]] for f in self.desc["features"]}
        chosen = student.predict(self.model, x, legal)
        return self.model["actions"].index(chosen)

    def reset(self):
        self.goals = self.program.run("abObservationReset", self.goals)
        self.writes = [(k, v) for _, k, v in self.program.functions["abObservationReset"]]

    def fill(self, raw_values, legal_bits):
        for i, item in enumerate(self.desc["raw_inputs"]):
            if item["name"] in raw_values:
                self.goals[12800 + i] = raw_values[item["name"]]
        for j, action in enumerate(self.desc["actions"]):
            if action["name"] in legal_bits:
                self.goals[12600 + j] = legal_bits[action["name"]]

    def observe(self):
        self.goals = self.program.run("abObserve", self.goals, self._predict)


class FormatAndResetTests(unittest.TestCase):
    def test_exact_rendered_suffix_format(self):
        code = xo.render(make_model())
        self.assertEqual(code.count("abPredict();"), 1)
        self.assertTrue(code.isascii() and code.endswith("}\n") and "\r" not in code)
        Program(code)

    def test_reset_order_follows_raw_inputs_and_model_actions(self):
        m = make_model(
            features=["zeta", "alpha", "can_stay", "can_go"],
            actions=["stay", "flee", "go"],
        )
        h = Harness(m)
        h.goals.update({12700: 2, 12701: 2, 12800: 5, 12801: 6, 12600: 1, 12601: 1, 12602: 0})
        h.reset()
        self.assertEqual([r["name"] for r in h.desc["raw_inputs"]], ["alpha", "zeta"])
        self.assertEqual(h.writes, [
            (12700, -1),
            (12800, -16777217),
            (12801, -16777217),
            (12600, -1),
            (12601, -1),
            (12602, -1),
            (12701, 1),
        ])

    def test_legal_only_model_without_raw_inputs(self):
        m = make_model(features=["can_retreat", "can_attack"], actions=["attack", "retreat"])
        h = Harness(m)
        self.assertEqual(h.desc["raw_inputs"], [])
        h.reset()
        self.assertEqual(h.writes, [(12700, -1), (12600, -1), (12601, -1), (12701, 1)])
        h.fill({}, {"attack": 0, "retreat": 1})
        h.observe()
        self.assertEqual(h.predict_calls, 1)
        self.assertEqual((h.goals[12300], h.goals[12301], h.goals[12700], h.goals[12701]), (1, 0, 1, 2))

    def test_rejects_invalid_models_via_xs_inputs(self):
        with self.assertRaises(TypeError):
            xo.render([])
        with self.assertRaises(ValueError):
            xo.render(make_model(schema="bad"))
        with self.assertRaises(ValueError):
            xo.render(make_model(features=["missing_hp"]))
        with self.assertRaises(ValueError):
            xo.render(make_model(features=["can_unknown"]))


class SentinelAndLegalTests(unittest.TestCase):
    def _run_and_match(self, model, x, legal):
        h = Harness(model)
        h.reset()
        h.fill(x, {a: int(a in legal) for a in model["actions"]})
        h.observe()
        want = xi.encode(model, x, legal)
        self.assertEqual(h.predict_calls, 1)
        self.assertEqual(h.goals[12701], 2)
        for goal, value in want.items():
            self.assertEqual(h.goals[goal], value, f"mismatch on Goal {goal}")
        return h

    def test_both_sentinels_and_non_sentinel_values_match_xs_inputs(self):
        m = make_model()
        cases = [
            (dict(hp=40, foe_dist_ct=batch_data.SENTINEL, eco_path_in_fire=-1), ["retreat", "keep"]),
            (dict(hp=-1, foe_dist_ct=-1, eco_path_in_fire=0), ["attack"]),
            (dict(hp=99999, foe_dist_ct=0, eco_path_in_fire=1), ["attack", "retreat"]),
            (dict(hp=-16777216, foe_dist_ct=16777216, eco_path_in_fire=99999), ["keep"]),
            (dict(hp=16777216, foe_dist_ct=99998, eco_path_in_fire=-16777216), ["attack", "keep", "retreat"]),
        ]
        for x, legal in cases:
            with self.subTest(x=x, legal=legal):
                h = self._run_and_match(m, x, legal)
                expected_action = student.predict(m, batch_data.transformed(m, x, legal), legal)
                self.assertEqual(h.goals[12700], m["actions"].index(expected_action))

    def test_all_distance_sentinel_suffixes(self):
        features = [
            "a_dist_ct", "missing_a_dist_ct",
            "b_margin_ct", "missing_b_margin_ct",
            "c_path_margin", "missing_c_path_margin",
            "d_spear_gap", "missing_d_spear_gap",
        ]
        m = make_model(features=features, actions=["keep"])
        x_missing = dict(a_dist_ct=99999, b_margin_ct=99999, c_path_margin=99999, d_spear_gap=99999)
        h = self._run_and_match(m, x_missing, ["keep"])
        self.assertEqual([h.goals[12300 + i] for i in range(8)], [0, 1, 0, 1, 0, 1, 0, 1])

        x_present = dict(a_dist_ct=5, b_margin_ct=-3, c_path_margin=0, d_spear_gap=12)
        h = self._run_and_match(m, x_present, ["keep"])
        self.assertEqual([h.goals[12300 + i] for i in range(8)], [5, 0, -3, 0, 0, 0, 12, 0])

    def test_all_zero_legal_mask_delegates_minus_one_to_ab_predict(self):
        m = make_model()
        h = self._run_and_match(m, dict(hp=10, foe_dist_ct=7, eco_path_in_fire=0), [])
        self.assertEqual(h.goals[12700], -1)
        self.assertEqual([h.goals[12305], h.goals[12306], h.goals[12600], h.goals[12601], h.goals[12602]], [0] * 5)

    def test_raw_sentinel_features_without_missing_columns_and_cycle_overwrite(self):
        m = make_model(features=["eco_path_in_fire", "foe_dist_ct"], actions=["keep"])
        h = Harness(m)
        h.reset()
        h.fill(dict(eco_path_in_fire=1, foe_dist_ct=7), dict(keep=1))
        h.observe()
        self.assertEqual((h.goals[12300], h.goals[12301], h.goals[12700], h.goals[12701]), (1, 7, 0, 2))
        h.reset()
        h.fill(dict(eco_path_in_fire=-1, foe_dist_ct=batch_data.SENTINEL), dict(keep=1))
        h.observe()
        self.assertEqual((h.goals[12300], h.goals[12301], h.goals[12700], h.goals[12701]), (0, 0, 0, 2))


class StaleAndBoundsGuardTests(unittest.TestCase):
    def test_observe_without_reset_clears_stale_result_and_skips_predict(self):
        m = make_model()
        for bad_state in (0, 2, -1, 3):
            with self.subTest(bad_state=bad_state):
                h = Harness(m)
                h.goals[12701] = bad_state
                h.goals[12700] = 1
                h.goals[12300] = 777
                h.fill(dict(hp=10, foe_dist_ct=5, eco_path_in_fire=0), dict(attack=1, keep=0, retreat=0))
                h.observe()
                self.assertEqual(h.predict_calls, 0)
                self.assertEqual(h.goals[12700], -1)
                self.assertEqual(h.goals[12701], 0)
                self.assertEqual(h.goals[12300], 777)

    def test_second_observe_without_reset_cannot_reuse_stale_result(self):
        m = make_model()
        h = Harness(m)
        h.reset()
        h.fill(dict(hp=10, foe_dist_ct=5, eco_path_in_fire=0), dict(attack=1, keep=1, retreat=0))
        h.observe()
        self.assertEqual((h.predict_calls, h.goals[12700], h.goals[12701]), (1, 0, 2))
        h.observe()
        self.assertEqual((h.predict_calls, h.goals[12700], h.goals[12701]), (1, -1, 0))

    def test_missing_raw_or_legal_slot_fails_after_reset(self):
        m = make_model()
        full_raw = dict(hp=10, foe_dist_ct=5, eco_path_in_fire=0)
        full_legal = dict(attack=1, keep=0, retreat=1)

        for omitted in full_raw:
            with self.subTest(omitted_raw=omitted):
                h = Harness(m)
                h.reset()
                raw = dict(full_raw)
                del raw[omitted]
                h.fill(raw, full_legal)
                h.goals[12700] = 2
                h.observe()
                self.assertEqual((h.predict_calls, h.goals[12700], h.goals[12701]), (0, -1, 0))

        for omitted in full_legal:
            with self.subTest(omitted_legal=omitted):
                h = Harness(m)
                h.reset()
                legal = dict(full_legal)
                del legal[omitted]
                h.fill(full_raw, legal)
                h.goals[12700] = 2
                h.observe()
                self.assertEqual((h.predict_calls, h.goals[12700], h.goals[12701]), (0, -1, 0))

    def test_out_of_bounds_raw_or_legal_values_are_rejected(self):
        m = make_model()
        full_raw = dict(hp=10, foe_dist_ct=5, eco_path_in_fire=0)
        full_legal = dict(attack=1, keep=0, retreat=1)

        for field in full_raw:
            for bad in (-16777217, 16777217, -10**9, 10**9):
                with self.subTest(field=field, bad=bad):
                    h = Harness(m)
                    h.reset()
                    h.fill({**full_raw, field: bad}, full_legal)
                    h.observe()
                    self.assertEqual((h.predict_calls, h.goals[12700], h.goals[12701]), (0, -1, 0))

        for action in full_legal:
            for bad in (-1, 2, -2, 99999):
                with self.subTest(action=action, bad=bad):
                    h = Harness(m)
                    h.reset()
                    h.fill(full_raw, {**full_legal, action: bad})
                    h.observe()
                    self.assertEqual((h.predict_calls, h.goals[12700], h.goals[12701]), (0, -1, 0))


if __name__ == "__main__":
    unittest.main()
