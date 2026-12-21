import operator
import re
import unittest

from tools import xs_inputs as xi
from tools import xs_observe as xo
from training.apprentice import batch_data, student

INT = r"(?:0|-?[1-9][0-9]*)"
SET_CONST = re.compile(rf"^xsSetGoal\(({INT}), ({INT})\);$")
SET_COPY = re.compile(rf"^xsSetGoal\(({INT}), xsGetGoal\(({INT})\)\);$")
IF_GOAL = re.compile(rf"^if \(xsGetGoal\(({INT})\) (!=|==|<|>) ({INT})\) \{{$")
OPS = {"!=": operator.ne, "==": operator.eq, "<": operator.lt, ">": operator.gt}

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


def _strip_indent(line, depth):
    prefix = "    " * depth
    assert line.startswith(prefix) and not line.startswith(prefix + " "), f"bad indent: {line!r}"
    return line[len(prefix):]


def parse_xs(code):
    """Strictly validate grammar/formatting and return ASTs for both XS functions."""
    assert code.isascii(), "non-ASCII output"
    assert "\r" not in code, "CR found in output"
    assert code.endswith("\n"), "missing trailing LF"
    lines = code[:-1].split("\n")
    assert all(lines), "blank line found"
    assert not any("//" in line or "/*" in line for line in lines), "comment found"

    idx = 0
    assert lines[idx] == "void abObservationReset() {", f"unexpected header: {lines[idx]!r}"
    idx += 1
    reset_stmts = []
    while idx < len(lines) and lines[idx] != "}":
        body = _strip_indent(lines[idx], 1)
        m = SET_CONST.fullmatch(body)
        assert m, f"illegal reset stmt: {lines[idx]!r}"
        reset_stmts.append(("set", int(m.group(1)), int(m.group(2))))
        idx += 1
    assert idx < len(lines) and lines[idx] == "}", "missing reset close brace"
    idx += 1

    assert idx < len(lines) and lines[idx] == "void abObserve() {", f"unexpected header: {lines[idx]!r}"
    idx += 1
    assert _strip_indent(lines[idx], 1) == "int ok = 1;", f"first observe stmt must be int ok = 1;: {lines[idx]!r}"
    idx += 1

    pre_stmts = []
    while idx < len(lines):
        body = _strip_indent(lines[idx], 1)
        if body == "if (ok == 1) {":
            idx += 1
            break
        if m := SET_CONST.fullmatch(body):
            pre_stmts.append(("set", int(m.group(1)), int(m.group(2))))
            idx += 1
        elif m := IF_GOAL.fullmatch(body):
            assert _strip_indent(lines[idx + 1], 2) == "ok = 0;", f"illegal check body: {lines[idx + 1]!r}"
            assert _strip_indent(lines[idx + 2], 1) == "}", f"missing check close brace: {lines[idx + 2]!r}"
            pre_stmts.append(("check", int(m.group(1)), m.group(2), int(m.group(3))))
            idx += 3
        else:
            raise AssertionError(f"illegal observe stmt: {lines[idx]!r}")

    ok_stmts = []
    while idx < len(lines) and lines[idx] != "    }":
        body = _strip_indent(lines[idx], 2)
        if body == "abPredict();":
            ok_stmts.append(("predict",))
            idx += 1
        elif m := SET_CONST.fullmatch(body):
            ok_stmts.append(("set", int(m.group(1)), int(m.group(2))))
            idx += 1
        elif m := SET_COPY.fullmatch(body):
            ok_stmts.append(("copy", int(m.group(1)), int(m.group(2))))
            idx += 1
        elif m := IF_GOAL.fullmatch(body):
            inner = SET_CONST.fullmatch(_strip_indent(lines[idx + 1], 3))
            assert inner, f"illegal feature-if body: {lines[idx + 1]!r}"
            assert _strip_indent(lines[idx + 2], 2) == "}", f"missing feature-if close brace: {lines[idx + 2]!r}"
            ok_stmts.append(("if_set", int(m.group(1)), m.group(2), int(m.group(3)),
                             int(inner.group(1)), int(inner.group(2))))
            idx += 3
        else:
            raise AssertionError(f"illegal ok-block stmt: {lines[idx]!r}")

    assert idx + 1 < len(lines) and lines[idx] == "    }" and lines[idx + 1] == "}", "bad observe close"
    assert idx + 2 == len(lines), f"trailing lines after abObserve: {lines[idx + 2:]!r}"
    assert ok_stmts[-2:] == [("predict",), ("set", 12701, 2)], f"unexpected ok tail: {ok_stmts[-2:]!r}"
    return reset_stmts, pre_stmts, ok_stmts


class Harness:
    """Minimal test executor for parsed XS reset/observe ASTs."""

    def __init__(self, model, predict_fn=None):
        self.model = model
        self.desc = xi.describe(model)
        self.code = xo.render(model)
        self.reset_stmts, self.pre_stmts, self.ok_stmts = parse_xs(self.code)
        self.goals = {}
        self.writes = []
        self.predict_calls = 0
        self.predict_fn = predict_fn or self._default_predict

    def _default_predict(self, goals):
        legal = [a["name"] for a in self.desc["actions"] if goals.get(a["goal"], 0) == 1]
        if not legal:
            return -1
        x = {f["name"]: goals[f["goal"]] for f in self.desc["features"]}
        chosen = student.predict(self.model, x, legal)
        return self.model["actions"].index(chosen)

    def _set(self, goal, value):
        self.goals[goal] = value
        self.writes.append((goal, value))

    def _get(self, goal):
        return self.goals.get(goal, 0)

    def reset(self):
        self.writes.clear()
        for _, goal, value in self.reset_stmts:
            self._set(goal, value)

    def fill(self, raw_values, legal_bits):
        for i, item in enumerate(self.desc["raw_inputs"]):
            if item["name"] in raw_values:
                self.goals[12800 + i] = raw_values[item["name"]]
        for j, action in enumerate(self.desc["actions"]):
            if action["name"] in legal_bits:
                self.goals[12600 + j] = legal_bits[action["name"]]

    def observe(self):
        self.writes.clear()
        ok = 1
        for stmt in self.pre_stmts:
            if stmt[0] == "set":
                self._set(stmt[1], stmt[2])
            elif OPS[stmt[2]](self._get(stmt[1]), stmt[3]):
                ok = 0
        if ok == 1:
            for stmt in self.ok_stmts:
                tag = stmt[0]
                if tag == "set":
                    self._set(stmt[1], stmt[2])
                elif tag == "copy":
                    self._set(stmt[1], self._get(stmt[2]))
                elif tag == "if_set":
                    if OPS[stmt[2]](self._get(stmt[1]), stmt[3]):
                        self._set(stmt[4], stmt[5])
                elif tag == "predict":
                    self.predict_calls += 1
                    self._set(12700, self.predict_fn(self.goals))


class FormatAndResetTests(unittest.TestCase):
    def test_exact_rendered_suffix_format(self):
        m = make_model(
            features=["hp", "missing_foe_dist_ct", "foe_dist_ct", "missing_eco_path_in_fire", "can_retreat"],
            actions=["retreat", "attack"],
        )
        expected = "\n".join([
            "void abObservationReset() {",
            "    xsSetGoal(12700, -1);",
            "    xsSetGoal(12800, -16777217);",
            "    xsSetGoal(12801, -16777217);",
            "    xsSetGoal(12802, -16777217);",
            "    xsSetGoal(12600, -1);",
            "    xsSetGoal(12601, -1);",
            "    xsSetGoal(12701, 1);",
            "}",
            "void abObserve() {",
            "    int ok = 1;",
            "    if (xsGetGoal(12701) != 1) {",
            "        ok = 0;",
            "    }",
            "    xsSetGoal(12701, 0);",
            "    xsSetGoal(12700, -1);",
            "    if (xsGetGoal(12800) < -16777216) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12800) > 16777216) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12801) < -16777216) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12801) > 16777216) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12802) < -16777216) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12802) > 16777216) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12600) < 0) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12600) > 1) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12601) < 0) {",
            "        ok = 0;",
            "    }",
            "    if (xsGetGoal(12601) > 1) {",
            "        ok = 0;",
            "    }",
            "    if (ok == 1) {",
            "        xsSetGoal(12300, xsGetGoal(12802));",
            "        xsSetGoal(12301, 0);",
            "        if (xsGetGoal(12801) == 99999) {",
            "            xsSetGoal(12301, 1);",
            "        }",
            "        xsSetGoal(12302, xsGetGoal(12801));",
            "        if (xsGetGoal(12801) == 99999) {",
            "            xsSetGoal(12302, 0);",
            "        }",
            "        xsSetGoal(12303, 0);",
            "        if (xsGetGoal(12800) == -1) {",
            "            xsSetGoal(12303, 1);",
            "        }",
            "        xsSetGoal(12304, xsGetGoal(12600));",
            "        abPredict();",
            "        xsSetGoal(12701, 2);",
            "    }",
            "}",
        ]) + "\n"
        code = xo.render(m)
        self.assertEqual(code, expected)
        parse_xs(code)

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
