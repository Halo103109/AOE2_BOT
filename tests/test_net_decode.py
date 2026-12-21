"""Unit tests for independent abNet XS decoder and integer scorer."""

from __future__ import annotations

import copy
import re
import unittest

from tools.net_decode import decode, score


def _format_bias(value: int) -> str:
    if value < 0:
        return f"0 - {-value}"
    return str(value)


def _render_synthetic_xs(model: dict) -> str:
    """Local synthetic XS fixture builder used only by tests."""
    w1 = model["w1"]
    b1 = model["b1"]
    w2 = model["w2"]
    b2 = model["b2"]
    h = len(w1)
    d = len(w1[0])

    lines = [
        "void abNet() {",
        "    if (xsGetGoal(12027) == 1) {",
    ]
    for j in range(d):
        lines.append(f"        int x{j} = xsGetGoal({12100 + j});")
    for i in range(h):
        lines.append(f"        int h{i} = {_format_bias(b1[i])};")
        for j, weight in enumerate(w1[i]):
            if weight > 0:
                lines.append(f"        h{i} = h{i} + x{j} * {weight};")
            elif weight < 0:
                lines.append(f"        h{i} = h{i} - x{j} * {-weight};")
        lines.append(f"        if (h{i} < 0) {{")
        lines.append(f"            h{i} = 0;")
        lines.append("        }")
    for k in range(4):
        lines.append(f"        int y{k} = {_format_bias(b2[k])};")
        for i, weight in enumerate(w2[k]):
            if weight > 0:
                lines.append(f"        y{k} = y{k} + h{i} * {weight};")
            elif weight < 0:
                lines.append(f"        y{k} = y{k} - h{i} * {-weight};")
        lines.append(f"        xsSetGoal({12010 + k}, y{k});")
    lines.append("        xsSetGoal(12027, 2);")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _eval_xs_goals(text: str, x: list[int]) -> dict[int, int]:
    """Tiny independent line-by-line XS simulator for test cross-checking."""
    goals: dict[int, int] = {12027: 1}
    for j, val in enumerate(x):
        goals[12100 + j] = val
    env: dict[str, int] = {}
    lines = text[:-1].split("\n")
    idx = 2  # skip function header and receipt guard
    while idx < len(lines) - 2:
        line = lines[idx].strip()
        if m := re.fullmatch(r"int (x\d+) = xsGetGoal\((\d+)\);", line):
            env[m.group(1)] = goals[int(m.group(2))]
            idx += 1
        elif m := re.fullmatch(r"int ([hy]\d+) = 0 - (\d+);", line):
            env[m.group(1)] = -int(m.group(2))
            idx += 1
        elif m := re.fullmatch(r"int ([hy]\d+) = (\d+);", line):
            env[m.group(1)] = int(m.group(2))
            idx += 1
        elif m := re.fullmatch(r"([hy]\d+) = ([hy]\d+) ([+-]) ([xh]\d+) \* (\d+);", line):
            lhs, src, op, var, mag = m.groups()
            assert lhs == src
            delta = env[var] * int(mag)
            env[lhs] = env[lhs] + delta if op == "+" else env[lhs] - delta
            idx += 1
        elif m := re.fullmatch(r"if \((h\d+) < 0\) \{", line):
            var = m.group(1)
            if env[var] < 0:
                env[var] = 0
            idx += 3
        elif m := re.fullmatch(r"xsSetGoal\((\d+), (y\d+)\);", line):
            goals[int(m.group(1))] = env[m.group(2)]
            idx += 1
        elif m := re.fullmatch(r"xsSetGoal\((\d+), (\d+)\);", line):
            goals[int(m.group(1))] = int(m.group(2))
            idx += 1
        else:
            raise AssertionError(f"unexpected line in test simulator: {line!r}")
    return goals


class NetDecodeValidTests(unittest.TestCase):
    def test_handwritten_minimal_all_zero_weights(self) -> None:
        xs = (
            "void abNet() {\n"
            "    if (xsGetGoal(12027) == 1) {\n"
            "        int x0 = xsGetGoal(12100);\n"
            "        int h0 = 0;\n"
            "        if (h0 < 0) {\n"
            "            h0 = 0;\n"
            "        }\n"
            "        int y0 = 0;\n"
            "        xsSetGoal(12010, y0);\n"
            "        int y1 = 1;\n"
            "        xsSetGoal(12011, y1);\n"
            "        int y2 = 0 - 1;\n"
            "        xsSetGoal(12012, y2);\n"
            "        int y3 = 32767;\n"
            "        xsSetGoal(12013, y3);\n"
            "        xsSetGoal(12027, 2);\n"
            "    }\n"
            "}\n"
        )
        model = decode(xs)
        self.assertEqual(set(model.keys()), {"w1", "b1", "w2", "b2"})
        self.assertEqual(
            model,
            {
                "w1": [[0]],
                "b1": [0],
                "w2": [[0], [0], [0], [0]],
                "b2": [0, 1, -1, 32767],
            },
        )
        out = score(model, [15])
        self.assertEqual(out, [0, 1, -1, 32767])
        self.assertIs(type(out), list)
        for value in out:
            self.assertIs(type(value), int)

    def test_handwritten_2x2_decode_and_score_with_relu(self) -> None:
        xs = (
            "void abNet() {\n"
            "    if (xsGetGoal(12027) == 1) {\n"
            "        int x0 = xsGetGoal(12100);\n"
            "        int x1 = xsGetGoal(12101);\n"
            "        int h0 = 0;\n"
            "        h0 = h0 + x0 * 12;\n"
            "        if (h0 < 0) {\n"
            "            h0 = 0;\n"
            "        }\n"
            "        int h1 = 0 - 123;\n"
            "        h1 = h1 - x0 * 5;\n"
            "        h1 = h1 + x1 * 20;\n"
            "        if (h1 < 0) {\n"
            "            h1 = 0;\n"
            "        }\n"
            "        int y0 = 0;\n"
            "        y0 = y0 - h0 * 12;\n"
            "        y0 = y0 + h1 * 3;\n"
            "        xsSetGoal(12010, y0);\n"
            "        int y1 = 5;\n"
            "        xsSetGoal(12011, y1);\n"
            "        int y2 = 0 - 32767;\n"
            "        y2 = y2 + h0 * 1;\n"
            "        y2 = y2 - h1 * 2;\n"
            "        xsSetGoal(12012, y2);\n"
            "        int y3 = 32767;\n"
            "        y3 = y3 + h0 * 127;\n"
            "        y3 = y3 - h1 * 127;\n"
            "        xsSetGoal(12013, y3);\n"
            "        xsSetGoal(12027, 2);\n"
            "    }\n"
            "}\n"
        )
        expected_model = {
            "w1": [[12, 0], [-5, 20]],
            "b1": [0, -123],
            "w2": [[-12, 3], [0, 0], [1, -2], [127, -127]],
            "b2": [0, 5, -32767, 32767],
        }
        model = decode(xs)
        self.assertEqual(model, expected_model)

        # Verify strict Python list and strict int (non-bool) types throughout.
        for key in ("w1", "w2"):
            self.assertIs(type(model[key]), list)
            for row in model[key]:
                self.assertIs(type(row), list)
                for value in row:
                    self.assertIs(type(value), int)
        for key in ("b1", "b2"):
            self.assertIs(type(model[key]), list)
            for value in model[key]:
                self.assertIs(type(value), int)

        # Case 1: h1 pre-ReLU is negative (-123 - 15 + 100 = -38 -> 0), h0 = 36
        # y0 = -36*12 = -432, y1 = 5, y2 = -32767 + 36 = -32731, y3 = 32767 + 36*127 = 37339
        self.assertEqual(score(model, [3, 5]), [-432, 5, -32731, 37339])

        # Case 2: h1 pre-ReLU is positive (-123 - 5 + 200 = 72), h0 = 12
        # y0 = -12*12 + 72*3 = 72, y1 = 5, y2 = -32767 + 12 - 144 = -32899,
        # y3 = 32767 + 12*127 - 72*127 = 25147
        self.assertEqual(score(model, (1, 10)), [72, 5, -32899, 25147])

        # Cross-check with independent XS simulator.
        for x in ([0, 0], [3, 5], [1, 10], [15, 15]):
            goals = _eval_xs_goals(xs, x)
            self.assertEqual(goals[12027], 2)
            self.assertEqual(score(model, x), [goals[12010 + k] for k in range(4)])

    def test_max_dimensions_32x32_and_extremes(self) -> None:
        w1 = [
            [127 if (i + j) % 5 == 0 else (-127 if (i + j) % 7 == 0 else 0) for j in range(32)]
            for i in range(32)
        ]
        b1 = [32767 if i % 3 == 0 else (-32767 if i % 3 == 1 else 0) for i in range(32)]
        w2 = [
            [((i * 17 + k * 29) % 255) - 127 for i in range(32)]
            for k in range(4)
        ]
        b2 = [-32767, 0, 1, 32767]
        model = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}

        xs = _render_synthetic_xs(model)
        decoded = decode(xs)
        self.assertEqual(decoded, model)

        for x in ([0] * 32, [15] * 32, [j % 16 for j in range(32)]):
            goals = _eval_xs_goals(xs, x)
            self.assertEqual(goals[12027], 2)
            self.assertEqual(score(decoded, x), [goals[12010 + k] for k in range(4)])

    def test_asymmetric_boundary_dimensions(self) -> None:
        for d, h in ((1, 32), (32, 1)):
            model = {
                "w1": [[((i + j) % 3) - 1 for j in range(d)] for i in range(h)],
                "b1": [i - 5 for i in range(h)],
                "w2": [[127 if (i + k) % 2 == 0 else -127 for i in range(h)] for k in range(4)],
                "b2": [0, -1, 1, -32767],
            }
            xs = _render_synthetic_xs(model)
            decoded = decode(xs)
            self.assertEqual(decoded, model)
            x = [j % 16 for j in range(d)]
            goals = _eval_xs_goals(xs, x)
            self.assertEqual(score(decoded, x), [goals[12010 + k] for k in range(4)])


class NetDecodeRejectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_model = {
            "w1": [[12, -3], [0, 4]],
            "b1": [0, -10],
            "w2": [[-2, 5], [0, 0], [1, -1], [127, -127]],
            "b2": [0, 7, -8, 32767],
        }
        self.base_xs = _render_synthetic_xs(self.base_model)

    def _replace_once(self, old: str, new: str) -> str:
        self.assertIn(old, self.base_xs)
        return self.base_xs.replace(old, new, 1)

    def test_non_string_and_encoding_and_line_endings(self) -> None:
        for bad in (None, 123, b"void abNet() {\n", [], {}):
            with self.assertRaises(ValueError):
                decode(bad)  # type: ignore[arg-type]

        bad_texts = [
            "",
            "\n",
            self.base_xs[:-1],  # missing trailing LF
            self.base_xs + "\n",  # extra trailing blank line
            "\n" + self.base_xs,  # leading blank line
            self.base_xs.replace("\n", "\r\n"),  # CRLF
            self.base_xs.replace("\n", "\r", 1),  # bare CR
            "\ufeff" + self.base_xs,  # UTF-8 BOM (non-ASCII)
            self.base_xs.replace("12", "１２", 1),  # non-ASCII digits
            self._replace_once("        int x0 = xsGetGoal(12100);\n", "\n        int x0 = xsGetGoal(12100);\n"),
            self._replace_once("        int x0 = xsGetGoal(12100);", "\t\tint x0 = xsGetGoal(12100);"),
            self._replace_once("        int x0 = xsGetGoal(12100);", "        int x0 = xsGetGoal(12100); "),
            self._replace_once("void abNet() {", " void abNet() {"),
            self._replace_once("void abNet() {", "void abNet() { // comment"),
            self._replace_once("        int h0 = 0;\n", "        // comment\n        int h0 = 0;\n"),
            self._replace_once("        int h0 = 0;\n", "        /* c */\n        int h0 = 0;\n"),
        ]
        for text in bad_texts:
            with self.assertRaises(ValueError):
                decode(text)

    def test_header_guard_receipt_and_extra_code(self) -> None:
        bad_texts = [
            self._replace_once("void abNet() {", "void abNet2() {"),
            self._replace_once("void abNet() {", "void abNet(){"),
            self._replace_once("    if (xsGetGoal(12027) == 1) {", "    if (xsGetGoal(12027) == 0) {"),
            self._replace_once("    if (xsGetGoal(12027) == 1) {", "    if (xsGetGoal(12028) == 1) {"),
            self._replace_once("    if (xsGetGoal(12027) == 1) {", "  if (xsGetGoal(12027) == 1) {"),
            self._replace_once("        xsSetGoal(12027, 2);", "        xsSetGoal(12027, 1);"),
            self._replace_once("        xsSetGoal(12027, 2);", "        xsSetGoal(12027, 3);"),
            self._replace_once("        xsSetGoal(12027, 2);", "        xsSetGoal(12028, 2);"),
            self._replace_once("        xsSetGoal(12027, 2);\n", ""),
            self._replace_once(
                "        xsSetGoal(12027, 2);\n",
                "        xsSetGoal(12027, 2);\n        xsSetGoal(12027, 2);\n",
            ),
            self._replace_once("    }\n}", "    }\n    xsSetGoal(12027, 2);\n}"),
            self.base_xs + "void extra() {\n}\n",
            "int g = 0;\n" + self.base_xs,
            "\n".join(self.base_xs.split("\n")[:5]) + "\n",  # truncated
        ]
        for text in bad_texts:
            with self.assertRaises(ValueError):
                decode(text)

    def test_input_declaration_rejections(self) -> None:
        # D = 0
        no_x = self._replace_once(
            "        int x0 = xsGetGoal(12100);\n        int x1 = xsGetGoal(12101);\n",
            "",
        )
        # D = 33
        lines_33 = "".join(f"        int x{j} = xsGetGoal({12100 + j});\n" for j in range(33))
        too_many_x = self._replace_once(
            "        int x0 = xsGetGoal(12100);\n        int x1 = xsGetGoal(12101);\n",
            lines_33,
        )
        bad_texts = [
            no_x,
            too_many_x,
            self._replace_once(
                "        int x0 = xsGetGoal(12100);\n        int x1 = xsGetGoal(12101);",
                "        int x1 = xsGetGoal(12101);\n        int x0 = xsGetGoal(12100);",
            ),
            self._replace_once(
                "        int x1 = xsGetGoal(12101);",
                "        int x0 = xsGetGoal(12100);",
            ),
            self._replace_once(
                "        int x1 = xsGetGoal(12101);",
                "        int x2 = xsGetGoal(12102);",
            ),
            self._replace_once(
                "        int x0 = xsGetGoal(12100);",
                "        int x00 = xsGetGoal(12100);",
            ),
            self._replace_once(
                "        int x1 = xsGetGoal(12101);",
                "        int x01 = xsGetGoal(12101);",
            ),
            self._replace_once(
                "        int x0 = xsGetGoal(12100);",
                "        int x0 = xsGetGoal(12101);",
            ),
            self._replace_once(
                "        int x0 = xsGetGoal(12100);",
                "        int  x0 = xsGetGoal(12100);",
            ),
        ]
        for text in bad_texts:
            with self.assertRaises(ValueError):
                decode(text)

    def test_hidden_unit_and_bias_and_weight_and_relu_rejections(self) -> None:
        # H = 0
        no_h = (
            "void abNet() {\n"
            "    if (xsGetGoal(12027) == 1) {\n"
            "        int x0 = xsGetGoal(12100);\n"
            "        int y0 = 0;\n"
            "        xsSetGoal(12010, y0);\n"
            "        int y1 = 0;\n"
            "        xsSetGoal(12011, y1);\n"
            "        int y2 = 0;\n"
            "        xsSetGoal(12012, y2);\n"
            "        int y3 = 0;\n"
            "        xsSetGoal(12013, y3);\n"
            "        xsSetGoal(12027, 2);\n"
            "    }\n"
            "}\n"
        )
        # H = 33
        h33_blocks = "".join(
            f"        int h{i} = 0;\n        if (h{i} < 0) {{\n            h{i} = 0;\n        }}\n"
            for i in range(33)
        )
        too_many_h = (
            "void abNet() {\n"
            "    if (xsGetGoal(12027) == 1) {\n"
            "        int x0 = xsGetGoal(12100);\n"
            + h33_blocks
            + "        int y0 = 0;\n"
            "        xsSetGoal(12010, y0);\n"
            "        int y1 = 0;\n"
            "        xsSetGoal(12011, y1);\n"
            "        int y2 = 0;\n"
            "        xsSetGoal(12012, y2);\n"
            "        int y3 = 0;\n"
            "        xsSetGoal(12013, y3);\n"
            "        xsSetGoal(12027, 2);\n"
            "    }\n"
            "}\n"
        )

        bad_texts = [
            no_h,
            too_many_h,
            # Bias formatting and bounds
            self._replace_once("        int h0 = 0;", "        int h0 = 0 - 0;"),
            self._replace_once("        int h0 = 0;", "        int h0 = -0;"),
            self._replace_once("        int h0 = 0;", "        int h0 = +0;"),
            self._replace_once("        int h0 = 0;", "        int h0 = 00;"),
            self._replace_once("        int h0 = 0;", "        int h0 = 01;"),
            self._replace_once("        int h0 = 0;", "        int h0 = 32768;"),
            self._replace_once("        int h0 = 0;", "        int h0 = 1_000;"),
            self._replace_once("        int h1 = 0 - 10;", "        int h1 = -10;"),
            self._replace_once("        int h1 = 0 - 10;", "        int h1 = 0 - 010;"),
            self._replace_once("        int h1 = 0 - 10;", "        int h1 = 0-10;"),
            self._replace_once("        int h1 = 0 - 10;", "        int h1 = 0 - 32768;"),
            self._replace_once("        int h1 = 0 - 10;", "        int h1 = 0 + 10;"),
            # Weight term formatting, order, duplicates, zero, bounds
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x0 * 0;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 - x0 * 0;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x0 * 128;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 - x0 * 128;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x0 * 012;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x0 * -12;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x0 * +12;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x0;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + 12 * x0;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + x00 * 12;"),
            self._replace_once("        h0 = h0 - x1 * 3;", "        h0 = h0 - x01 * 3;"),
            self._replace_once("        h0 = h0 - x1 * 3;", "        h0 = h0 - x2 * 3;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h1 + x0 * 12;"),
            self._replace_once("        h0 = h0 + x0 * 12;", "        h0 = h0 + h0 * 12;"),
            self._replace_once(
                "        h0 = h0 + x0 * 12;\n        h0 = h0 - x1 * 3;",
                "        h0 = h0 - x1 * 3;\n        h0 = h0 + x0 * 12;",
            ),
            self._replace_once(
                "        h0 = h0 - x1 * 3;",
                "        h0 = h0 + x0 * 3;",
            ),
            # ReLU violations
            self._replace_once(
                "        if (h0 < 0) {\n            h0 = 0;\n        }\n",
                "",
            ),
            self._replace_once("        if (h0 < 0) {", "        if (h0 <= 0) {"),
            self._replace_once("        if (h0 < 0) {", "        if (h1 < 0) {"),
            self._replace_once("            h0 = 0;", "            h0 = 1;"),
            self._replace_once("            h0 = 0;", "        h0 = 0;"),
            self._replace_once("            h0 = 0;", "            h1 = 0;"),
        ]
        for text in bad_texts:
            with self.assertRaises(ValueError):
                decode(text)

    def test_output_unit_rejections(self) -> None:
        bad_texts = [
            # Output count, ordering, goal IDs
            self._replace_once(
                "        int y3 = 32767;\n"
                "        y3 = y3 + h0 * 127;\n"
                "        y3 = y3 - h1 * 127;\n"
                "        xsSetGoal(12013, y3);\n",
                "",
            ),
            self._replace_once(
                "        xsSetGoal(12013, y3);\n",
                "        xsSetGoal(12013, y3);\n"
                "        int y4 = 0;\n"
                "        xsSetGoal(12014, y4);\n",
            ),
            self._replace_once("        xsSetGoal(12010, y0);", "        xsSetGoal(12011, y0);"),
            self._replace_once("        xsSetGoal(12010, y0);", "        xsSetGoal(12010, y1);"),
            self._replace_once("        xsSetGoal(12010, y0);", "        xsSetGoal(12010,y0);"),
            # Deferred xsSetGoal instead of per-unit
            self._replace_once(
                "        xsSetGoal(12010, y0);\n        int y1 = 7;\n        xsSetGoal(12011, y1);",
                "        int y1 = 7;\n        xsSetGoal(12010, y0);\n        xsSetGoal(12011, y1);",
            ),
            # Output ReLU not allowed
            self._replace_once(
                "        xsSetGoal(12011, y1);",
                "        if (y1 < 0) {\n            y1 = 0;\n        }\n        xsSetGoal(12011, y1);",
            ),
            # Output bias and weight violations
            self._replace_once("        int y2 = 0 - 8;", "        int y2 = -8;"),
            self._replace_once("        int y3 = 32767;", "        int y3 = 32768;"),
            self._replace_once("        y0 = y0 - h0 * 2;", "        y0 = y0 - h0 * 0;"),
            self._replace_once("        y0 = y0 - h0 * 2;", "        y0 = y0 - h0 * 128;"),
            self._replace_once("        y0 = y0 + h1 * 5;", "        y0 = y0 + h2 * 5;"),
            self._replace_once("        y0 = y0 - h0 * 2;", "        y0 = y0 - x0 * 2;"),
            self._replace_once("        y0 = y0 - h0 * 2;", "        y0 = y0 - h00 * 2;"),
            self._replace_once(
                "        y0 = y0 - h0 * 2;\n        y0 = y0 + h1 * 5;",
                "        y0 = y0 + h1 * 5;\n        y0 = y0 - h0 * 2;",
            ),
            self._replace_once(
                "        y0 = y0 + h1 * 5;",
                "        y0 = y0 + h0 * 5;",
            ),
        ]
        for text in bad_texts:
            with self.assertRaises(ValueError):
                decode(text)


class NetScoreValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = {
            "w1": [[1, -2], [3, 0]],
            "b1": [0, -5],
            "w2": [[1, 2], [-1, 0], [0, 3], [4, -5]],
            "b2": [0, 1, -2, 3],
        }

    def _mutated(self, **overrides: object) -> dict:
        m = copy.deepcopy(self.model)
        m.update(overrides)
        return m

    def test_invalid_model_structure_and_keys(self) -> None:
        bad_models: list[object] = [
            None,
            [],
            "model",
            {"w1": [[1]], "b1": [0], "w2": [[0]] * 4},  # missing b2
            {**self.model, "extra": []},  # extra key
            self._mutated(w1=((1, -2), (3, 0))),  # tuple instead of list
            self._mutated(b1=(0, -5)),
            self._mutated(w2=[[1, 2], [-1, 0], [0, 3], (4, -5)]),
            self._mutated(b2=(0, 1, -2, 3)),
            self._mutated(w1=[]),  # H = 0
            self._mutated(w1=[[]], b1=[0], w2=[[0]] * 4),  # D = 0
            self._mutated(w1=[[1, 2], [3]]),  # ragged w1
            self._mutated(w1=[123, [3, 0]]),  # non-list row
            self._mutated(b1=[0]),  # len(b1) != H
            self._mutated(w2=[[1, 2]] * 3),  # len(w2) != 4
            self._mutated(w2=[[1, 2]] * 5),  # len(w2) != 4
            self._mutated(w2=[[1, 2], [1], [0, 3], [4, -5]]),  # len(w2[k]) != H
            self._mutated(b2=[0, 1, 2]),  # len(b2) != 4
            {
                "w1": [[0] * 33],
                "b1": [0],
                "w2": [[0]] * 4,
                "b2": [0] * 4,
            },  # D = 33
            {
                "w1": [[0]] * 33,
                "b1": [0] * 33,
                "w2": [[0] * 33] * 4,
                "b2": [0] * 4,
            },  # H = 33
        ]
        for bad in bad_models:
            with self.assertRaises(ValueError):
                score(bad, [0, 0])

    def test_invalid_model_types_and_bounds(self) -> None:
        bad_models = [
            self._mutated(w1=[[True, 0], [0, 0]]),
            self._mutated(w1=[[1.0, 0], [0, 0]]),
            self._mutated(w1=[[128, 0], [0, 0]]),
            self._mutated(w1=[[-128, 0], [0, 0]]),
            self._mutated(b1=[False, 0]),
            self._mutated(b1=[0.0, 0]),
            self._mutated(b1=[32768, 0]),
            self._mutated(b1=[-32768, 0]),
            self._mutated(w2=[[True, 0], [0, 0], [0, 0], [0, 0]]),
            self._mutated(w2=[[128, 0], [0, 0], [0, 0], [0, 0]]),
            self._mutated(w2=[[-128, 0], [0, 0], [0, 0], [0, 0]]),
            self._mutated(b2=[0, False, 0, 0]),
            self._mutated(b2=[0, 32768, 0, 0]),
            self._mutated(b2=[0, -32768, 0, 0]),
        ]
        for bad in bad_models:
            with self.assertRaises(ValueError):
                score(bad, [0, 0])

    def test_invalid_x_inputs(self) -> None:
        bad_xs: list[object] = [
            None,
            0,
            "00",
            b"\x00\x00",
            {0: 0, 1: 0},
            {0, 1},
            (v for v in (0, 0)),
            [0],
            [0, 0, 0],
            [-1, 0],
            [0, 16],
            [True, 0],
            [0, False],
            [0.0, 0],
            ["0", 0],
            [None, 0],
        ]
        for bad_x in bad_xs:
            with self.assertRaises(ValueError):
                score(self.model, bad_x)


if __name__ == "__main__":
    unittest.main()
