from copy import deepcopy
import re
import unittest

from tools import xs_local, xs_mlp


def toy():
    return {
        "schema": "apprentice.mlp.v1",
        "topic": "Secret Topic",
        "features": ["feat_a", "feat_b", "feat_c"],
        "actions": ["hold", "raid", "boom", "wall"],
        "mean": [1, 0.0, -3],
        "scale": [2, 1, 4.0],
        "w1": [[1, 0, -1], [0.5, -0.0, 1e-7]],
        "b1": [-0.5, 0.25],
        "w2": [[1, -0.0], [2, 0.5], [-1, 1], [3, -1]],
        "b2": [0, 1, -0.25, -0.0],
    }


def make_model(f, h, a):
    return {
        "schema": "apprentice.mlp.v1",
        "topic": "synthetic",
        "features": [f"f{j}" for j in range(f)],
        "actions": [f"a{k}" for k in range(a)],
        "mean": [(-1 if j % 2 else 1) * (j + 0.5) for j in range(f)],
        "scale": [1.0 + 0.25 * j for j in range(f)],
        "w1": [[(-1 if (i + j) % 2 else 1) * (0.25 * (i + j + 1)) for j in range(f)] for i in range(h)],
        "b1": [(-1 if i % 2 else 1) * (0.5 * i) for i in range(h)],
        "w2": [[(-1 if (k + i) % 2 else 1) * (0.5 * (k + 1)) for i in range(h)] for k in range(a)],
        "b2": [(-1 if k % 2 else 1) * 0.25 * k for k in range(a)],
    }


class XsLocalRenderTests(unittest.TestCase):
    def test_exact_golden_protocol_and_formatting(self):
        model = toy()
        before = deepcopy(model)
        src = xs_local.render(model)
        self.assertEqual(model, before)
        self.assertTrue(src.isascii())
        self.assertNotIn("\r", src)
        self.assertTrue(src.endswith("}\n"))
        self.assertFalse(src.endswith("}\n\n"))
        self.assertNotIn("Secret", src)
        self.assertNotIn("feat_a", src)
        self.assertNotIn("hold", src)

        expected = "\n".join([
            "// apprentice.mlp.v1 offline research scorer (not part of the mod)",
            "",
            "void abPredict() {",
            "    float h = 0.0;",
            "    float top = 0.0;",
            "    int best = -1;",
            "    float s0 = 0.0;",
            "    float s1 = 1.0;",
            "    float s2 = -0.25;",
            "    float s3 = 0.0;",
            "    float z0 = 0.0;",
            "    float z1 = 0.0;",
            "    float z2 = 0.0;",
            "    z0 = xsGetGoal(12300);",
            "    z0 = (z0 - 1.0) / 2.0;",
            "    z1 = xsGetGoal(12301);",
            "    z1 = (z1 - 0.0) / 1.0;",
            "    z2 = xsGetGoal(12302);",
            "    z2 = (z2 + 3.0) / 4.0;",
            "    h = -0.5;",
            "    h = h + 1.0 * z0;",
            "    h = h + 0.0 * z1;",
            "    h = h - 1.0 * z2;",
            "    if (h < 0.0) {",
            "        h = 0.0;",
            "    }",
            "    s0 = s0 + h * 1.0;",
            "    s1 = s1 + h * 2.0;",
            "    s2 = s2 - h * 1.0;",
            "    s3 = s3 + h * 3.0;",
            "    h = 0.25;",
            "    h = h + 0.5 * z0;",
            "    h = h + 0.0 * z1;",
            "    h = h + 0.0000001 * z2;",
            "    if (h < 0.0) {",
            "        h = 0.0;",
            "    }",
            "    s0 = s0 + h * 0.0;",
            "    s1 = s1 + h * 0.5;",
            "    s2 = s2 + h * 1.0;",
            "    s3 = s3 - h * 1.0;",
            "    if (xsGetGoal(12600) == 1) {",
            "        if (best < 0) {",
            "            best = 0;",
            "            top = s0;",
            "        }",
            "        if (s0 > top) {",
            "            best = 0;",
            "            top = s0;",
            "        }",
            "    }",
            "    if (xsGetGoal(12601) == 1) {",
            "        if (best < 0) {",
            "            best = 1;",
            "            top = s1;",
            "        }",
            "        if (s1 > top) {",
            "            best = 1;",
            "            top = s1;",
            "        }",
            "    }",
            "    if (xsGetGoal(12602) == 1) {",
            "        if (best < 0) {",
            "            best = 2;",
            "            top = s2;",
            "        }",
            "        if (s2 > top) {",
            "            best = 2;",
            "            top = s2;",
            "        }",
            "    }",
            "    if (xsGetGoal(12603) == 1) {",
            "        if (best < 0) {",
            "            best = 3;",
            "            top = s3;",
            "        }",
            "        if (s3 > top) {",
            "            best = 3;",
            "            top = s3;",
            "        }",
            "    }",
            "    xsSetGoal(12700, best);",
            "}",
            "",
        ])
        self.assertEqual(src, expected)
        lines = src.splitlines()
        self.assertEqual([idx for idx, line in enumerate(lines) if line == ""], [1])

    def test_decimal_signs_and_no_disallowed_tokens(self):
        model = toy()
        model["mean"] = [-0.0, -1e-7, 123456789.0]
        model["scale"] = [1e-7, 1 / 3, 2.0]
        model["b1"] = [-0.0, -1e-7]
        model["w1"] = [[-1e-7, 0.0, 1.0], [-0.0, -2.0, 1 / 3]]
        model["w2"][0] = [-1e-7, -0.0]
        src = xs_local.render(model)

        self.assertNotRegex(src, r"[eE][+-]?\d|&&|\|\||else|\[|\]|\bbool\b|- -|\+ -|-0\.0\b")
        self.assertIn("    z0 = (z0 - 0.0) / 0.0000001;\n", src)
        self.assertIn("    z1 = (z1 + 0.0000001) / 0.33333334;\n", src)
        self.assertIn("    z2 = (z2 - 123456790.0) / 2.0;\n", src)
        self.assertIn("    h = 0.0;\n", src)
        self.assertIn("    h = -0.0000001;\n", src)
        self.assertIn("    h = h - 0.0000001 * z0;\n", src)
        self.assertIn("    h = h + 0.0 * z1;\n", src)
        self.assertIn("    h = h + 0.0 * z0;\n", src)
        self.assertIn("    h = h + 0.33333334 * z2;\n", src)
        self.assertIn("    s0 = s0 - h * 0.0000001;\n", src)
        self.assertIn("    s0 = s0 + h * 0.0;\n", src)

    def test_call_counts_hoisted_once_per_feature(self):
        for f, h, a in ((1, 1, 1), (3, 2, 4), (5, 4, 3)):
            src = xs_local.render(make_model(f, h, a))
            body_lines = src.splitlines()[2:]
            body = "\n".join(body_lines)

            self.assertEqual(body.count("xsGetGoal("), f + a)
            for j in range(f):
                self.assertEqual(body.count(f"xsGetGoal({xs_mlp.FEATURE + j})"), 1)
                self.assertEqual(body.count(f"    float z{j} = 0.0;"), 1)
                self.assertEqual(body.count(f" * z{j};"), h)
            for k in range(a):
                self.assertEqual(body.count(f"xsGetGoal({xs_mlp.LEGAL + k}) == 1"), 1)
            self.assertEqual(body.count(" / "), f)
            self.assertEqual(body.count("if (h < 0.0) {"), h)
            self.assertEqual(body.count(f"xsSetGoal({xs_mlp.OUT}, best);"), 1)

    def test_single_function_locals_only(self):
        src = xs_local.render(make_model(4, 3, 2))
        lines = src.splitlines()
        fn_headers = [line for line in lines if re.fullmatch(r"(?:void|float|int) \w+\(.*\) \{", line)]
        self.assertEqual(fn_headers, ["void abPredict() {"])
        self.assertEqual(lines[2], "void abPredict() {")
        self.assertEqual(lines[-1], "}")
        self.assertNotIn("abH", src)
        self.assertNotRegex(src, r"\b(?:return|extern|static|const|xsArray\w*)\b")

        # Every statement inside abPredict is indented; no top-level declarations exist.
        self.assertTrue(all(line.startswith("    ") for line in lines[3:-1]))
        decls = re.findall(r"^    (?:float|int) (\w+) = ", src, flags=re.MULTILINE)
        self.assertEqual(decls, ["h", "top", "best", "s0", "s1", "z0", "z1", "z2", "z3"])

    def test_operation_order_and_xs_mlp_alignment(self):
        model = make_model(3, 4, 2)
        src = xs_local.render(model)
        ref = xs_mlp.render(model)
        lines = src.splitlines()
        ref_lines = ref.splitlines()

        # Header + blank line + abPredict() declarations through last sK match xs_mlp exactly.
        self.assertEqual(lines[:2], ref_lines[:2])
        ref_pred = ref_lines.index("void abPredict() {")
        decl_count = 4 + len(model["actions"])  # void abPredict + h + top + best + s0..s{A-1}
        self.assertEqual(lines[2 : 2 + decl_count], ref_lines[ref_pred : ref_pred + decl_count])

        # Tail from first legal action check to EOF matches xs_mlp exactly.
        legal_marker = f"    if (xsGetGoal({xs_mlp.LEGAL}) == 1) {{"
        self.assertEqual(
            lines[lines.index(legal_marker) :],
            ref_lines[ref_lines.index(legal_marker) :],
        )

        # Strict phase order: declarations -> zJ norm -> hidden units -> legal checks.
        pos = 2 + decl_count
        f, h, a = len(model["features"]), len(model["w1"]), len(model["actions"])
        for j in range(f):
            self.assertEqual(lines[pos], f"    float z{j} = 0.0;")
            pos += 1
        for j in range(f):
            self.assertEqual(lines[pos], f"    z{j} = xsGetGoal({xs_mlp.FEATURE + j});")
            self.assertRegex(lines[pos + 1], rf"^    z{j} = \(z{j} [+-] \d+\.\d+\) / \d+\.\d+;$")
            pos += 2
        for i in range(h):
            self.assertEqual(lines[pos], f"    h = {xs_mlp._lit(model['b1'][i])};")
            pos += 1
            for j in range(f):
                self.assertRegex(lines[pos], rf"^    h = h [+-] \d+\.\d+ \* z{j};$")
                pos += 1
            self.assertEqual(lines[pos : pos + 3], ["    if (h < 0.0) {", "        h = 0.0;", "    }"])
            pos += 3
            for k in range(a):
                self.assertRegex(lines[pos], rf"^    s{k} = s{k} [+-] h \* \d+\.\d+;$")
                pos += 1
        self.assertEqual(lines[pos], legal_marker)

    def test_rejects_invalid_and_non_float32_models(self):
        cases = (
            (("w1", 0, 0), float("nan")),
            (("b2", 1), float("inf")),
            (("w2", 0, 0), 1e39),
            (("mean", 0), 1e-50),
            (("scale", 0), 1e-46),
            (("scale", 0), 0.0),
            (("b1", 0), True),
            (("b1", 1), 1e-50),
        )
        for path, value in cases:
            model = deepcopy(toy())
            target = model
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises((TypeError, ValueError), msg=path):
                xs_local.render(model)
        with self.assertRaises(TypeError):
            xs_local.render(["not", "a", "dict"])
        with self.assertRaises(ValueError):
            xs_local.render({**toy(), "extra": 1})


if __name__ == "__main__":
    unittest.main()
