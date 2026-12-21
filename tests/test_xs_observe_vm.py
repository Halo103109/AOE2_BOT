import ast
from pathlib import Path
import unittest

from tools import xs_observe_vm as vm

# Synthetic bridge: raw hp -> 12800, raw foe_dist_ct (sentinel 99999) -> 12801,
# actions attack/retreat -> 12600/12601; features hp, missing_foe_dist_ct, foe_dist_ct,
# can_retreat -> 12300..12303.
RESET = """void abObservationReset() {
    xsSetGoal(12700, -1);
    xsSetGoal(12800, -16777217);
    xsSetGoal(12801, -16777217);
    xsSetGoal(12600, -1);
    xsSetGoal(12601, -1);
    xsSetGoal(12701, 1);
}
"""
CHECKS = "".join(f"""    if (xsGetGoal({g}) {op} {v}) {{
        {body}
    }}
""" for g, op, v, body in [
    (12701, "!=", 1, "ok = 0;"), (12701, "!=", 1, "xsSetGoal(12701, 0);"),
    (12701, "!=", 1, "xsSetGoal(12700, -1);"),
    (12800, "<", -16777216, "ok = 0;"), (12800, ">", 16777216, "ok = 0;"),
    (12801, "<", -16777216, "ok = 0;"), (12801, ">", 16777216, "ok = 0;"),
    (12600, "<", 0, "ok = 0;"), (12600, ">", 1, "ok = 0;"),
    (12601, "<", 0, "ok = 0;"), (12601, ">", 1, "ok = 0;")])
FEATURES = """    if (ok == 1) {
        xsSetGoal(12300, xsGetGoal(12800));
        xsSetGoal(12301, 0);
        if (xsGetGoal(12801) == 99999) {
            xsSetGoal(12301, 1);
        }
        xsSetGoal(12302, xsGetGoal(12801));
        if (xsGetGoal(12801) == 99999) {
            xsSetGoal(12302, 0);
        }
        xsSetGoal(12303, xsGetGoal(12601));
        abPredict();
        xsSetGoal(12701, 2);
    }
}
"""
SOURCE = RESET + "void abObserve() {\n    int ok = 1;\n" + CHECKS + FEATURES


def observed(hp=40, dist=7, attack=1, retreat=0):
    goals = vm.Program(SOURCE).run("abObservationReset", {})
    goals.update({12800: hp, 12801: dist, 12600: attack, 12601: retreat})
    return goals


class Run(unittest.TestCase):
    def test_reset_writes_sentinels_on_a_copy(self):
        given = {12700: 5, 1: 9}
        out = vm.Program(SOURCE).run("abObservationReset", given)
        self.assertEqual(given, {12700: 5, 1: 9})
        self.assertEqual(out, {1: 9, 12700: -1, 12800: -16777217, 12801: -16777217,
                               12600: -1, 12601: -1, 12701: 1})

    def test_observe_expands_features_and_writes_prediction(self):
        seen = []
        def predict(goals):
            seen.append(dict(goals))
            goals[12300] = 0  # a copy: must not leak back
            return 1
        out = vm.Program(SOURCE).run("abObserve", observed(), predict)
        self.assertEqual([seen[0][g] for g in range(12300, 12304)], [40, 0, 7, 0])
        self.assertEqual((out[12300], out[12700], out[12701]), (40, 1, 2))
        out = vm.Program(SOURCE).run("abObserve", observed(dist=99999, retreat=1), lambda g: 0)
        self.assertEqual([out[g] for g in range(12300, 12304)], [40, 1, 0, 1])

    def test_bad_state_or_values_skip_prediction(self):
        def predict(goals):
            raise AssertionError("abPredict must not run")
        program = vm.Program(SOURCE)
        out = program.run("abObserve", {12800: 1, 12801: 1, 12600: 1, 12601: 0}, predict)
        self.assertEqual((out[12700], out[12701]), (-1, 0))
        unfilled = program.run("abObservationReset", {})
        for goals in (unfilled, observed(attack=2), observed(hp=16777217), observed(dist=-16777217)):
            out = program.run("abObserve", goals, predict)
            self.assertEqual((out[12700], out[12701]), (-1, 1))
        self.assertEqual(program.run("abObserve", observed(hp=-16777216), lambda g: 0)[12701], 2)

    def test_run_rejects_bad_calls(self):
        program = vm.Program(SOURCE)
        with self.assertRaises(RuntimeError):
            program.run("abObserve", observed())
        with self.assertRaises(TypeError):
            program.run("abObserve", observed(), lambda g: True)
        with self.assertRaises(TypeError):
            program.run("abObserve", {12800: "1"})
        with self.assertRaises(KeyError):
            program.run("abPredict", {})


class Parse(unittest.TestCase):
    def test_rejects_text_outside_the_subset(self):
        swaps = [
            ("\n", "\r\n"), ("12700, -1", "12700, \u22121"),
            ("    int ok = 1;\n", "    int ok = 1;\n\n"),
            ("    int ok = 1;\n", "    int ok = 1;\n    // note\n"),
            ("    int ok = 1;\n", "    int ok = 1;\n    int x = 1;\n"),
            ("    int ok = 1;\n", "    int ok = 1;\n    abPredict();\n"),
            ("    int ok = 1;\n", ""), ("abObservationReset", "abReset"),
            ("        abPredict();\n", "        abPredict();\n        return;\n"),
            ("    xsSetGoal(12701, 1);", "\txsSetGoal(12701, 1);"),
            ("    xsSetGoal(12701, 1);", "   xsSetGoal(12701, 1);"),
            ("    xsSetGoal(12701, 1);", "    xsSetGoal(12701, 1); "),
            ("    xsSetGoal(12701, 1);", "    xsSetGoal(12701,1);"),
            ("xsSetGoal(12700, -1);", "xsSetGoal(012700, -1);"),
            ("xsSetGoal(12700, -1);", "xsSetGoal(12700, -0);"),
            ("xsSetGoal(12700, -1);", "xsSetGoal(12299, -1);"),
            ("xsSetGoal(12700, -1);", "xsSetGoal(13056, -1);"),
            ("xsSetGoal(12700, -1);", "xsSetGoal(12700, xsGetGoal(1));"),
            ("(12800) < -16777216", "(12800) <= -16777216"),
            ("        ok = 0;\n", "        ok = 0;\n        ok = 0;\n"),
            ("            xsSetGoal(12301, 1);", "            ok = 0;"),
            ("            xsSetGoal(12301, 1);\n", "            if (xsGetGoal(1) == 1) {\n"
             "                xsSetGoal(12301, 1);\n            }\n"),
            ("    if (ok == 1) {", "    if (ok == 0) {"),
            ("    }\n}\n", "    }\n    xsSetGoal(12701, 2);\n}\n"),
        ]
        bad = [SOURCE.replace(a, b, 1) for a, b in swaps]
        bad += [SOURCE[:-1], SOURCE[:-2], SOURCE + "\n", SOURCE + "}\n",
                "".join(reversed(SOURCE.split("void abObserve() {\n")))]
        for i, text in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.assertNotEqual(text, SOURCE)
                vm.Program(text)

    def test_interpreter_uses_no_dynamic_code(self):
        tree = ast.parse(Path(vm.__file__).read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertFalse(names & {"eval", "exec", "compile", "__import__", "open"})
        imports = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                   for a in getattr(n, "names", [])}
        self.assertEqual(imports, {"annotations", "operator", "re"})


if __name__ == "__main__":
    unittest.main()
