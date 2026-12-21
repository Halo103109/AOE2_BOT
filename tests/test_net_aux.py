"""Synthetic unit tests for tools.net_aux (abChoice XS emitter and decoder)."""

from __future__ import annotations

from copy import deepcopy
import random
import re
import unittest

from tools import net_aux, net_decode, net_emit


def _zero_model(h: int = 1, d: int = 12) -> dict:
    return {
        "w1": [[0] * d for _ in range(h)],
        "b1": [0] * h,
        "w2": [[0] * h for _ in range(4)],
        "b2": [0, 0, 0, 0],
    }


def _sample_model() -> dict:
    return {
        "w1": [
            [12, 0, -1, 3, 0, 5, -7, 2, 0, -4, 1, 9],
            [-5, 3, 1, 0, -8, 0, 4, -2, 6, 0, -3, 1],
        ],
        "b1": [-123, 45],
        "w2": [
            [-12, 4],
            [0, 0],
            [1, -7],
            [5, 2],
        ],
        "b2": [0, -7, 3, 19],
    }


def _run_xs(source: str, goals: dict[int, int]) -> dict[int, int]:
    """Independent line-by-line XS simulator for a single abNet or abChoice function."""
    state = dict(goals)
    lines = source[:-1].split("\n")
    guard = re.fullmatch(r"    if \(xsGetGoal\((\d+)\) == 1\) \{", lines[1])
    if guard is None:
        raise AssertionError(f"unexpected guard line: {lines[1]!r}")
    if state.get(int(guard.group(1)), 0) != 1:
        return state

    env: dict[str, int] = {}
    idx = 2
    while idx < len(lines) - 2:
        line = lines[idx].strip()
        if m := re.fullmatch(r"int (x\d+) = xsGetGoal\((\d+)\);", line):
            env[m.group(1)] = state.get(int(m.group(2)), 0)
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
            if env[m.group(1)] < 0:
                env[m.group(1)] = 0
            idx += 3
        elif m := re.fullmatch(r"xsSetGoal\((\d+), (y\d+)\);", line):
            state[int(m.group(1))] = env[m.group(2)]
            idx += 1
        elif m := re.fullmatch(r"xsSetGoal\((\d+), (\d+)\);", line):
            state[int(m.group(1))] = int(m.group(2))
            idx += 1
        else:
            raise AssertionError(f"unexpected XS line: {line!r}")
    return state


class NetAuxTests(unittest.TestCase):
    def test_constants_and_disjoint_slots(self) -> None:
        self.assertEqual(net_aux.INPUTS, tuple(range(12120, 12132)))
        self.assertEqual(net_aux.SCORES, tuple(range(12132, 12136)))
        self.assertEqual(net_aux.ACK, 12136)

        abnet_slots = {
            net_emit.RECEIPT_GOAL,
            *(net_emit.INPUT_BASE + j for j in range(12)),
            *(net_emit.OUTPUT_BASE + k for k in range(4)),
        }
        choice_slots = {net_aux.ACK, *net_aux.INPUTS, *net_aux.SCORES}
        self.assertEqual(len(choice_slots), 17)
        self.assertTrue(abnet_slots.isdisjoint(choice_slots))

    def test_endpoints_h1_and_h32_and_render_validation(self) -> None:
        # H = 1 minimal golden check
        m1 = _zero_model(h=1)
        m1["b1"] = [-32767]
        m1["b2"] = [-32767, 0, 1, 32767]
        snap = deepcopy(m1)
        src1 = net_aux.render(m1)
        self.assertEqual(m1, snap)

        expected = "\n".join([
            "void abChoice() {",
            "    if (xsGetGoal(12136) == 1) {",
            *(f"        int x{j} = xsGetGoal({12120 + j});" for j in range(12)),
            "        int h0 = 0 - 32767;",
            "        if (h0 < 0) {",
            "            h0 = 0;",
            "        }",
            "        int y0 = 0 - 32767;",
            "        xsSetGoal(12132, y0);",
            "        int y1 = 0;",
            "        xsSetGoal(12133, y1);",
            "        int y2 = 1;",
            "        xsSetGoal(12134, y2);",
            "        int y3 = 32767;",
            "        xsSetGoal(12135, y3);",
            "        xsSetGoal(12136, 2);",
            "    }",
            "}",
        ]) + "\n"
        self.assertEqual(src1, expected)
        self.assertEqual(net_aux.decode(src1), m1)

        # H = 32 maximum hidden size with extreme weights/biases
        m32 = {
            "w1": [[127 if (i + j) % 2 == 0 else -127 for j in range(12)] for i in range(32)],
            "b1": [32767 if i % 2 == 0 else -32767 for i in range(32)],
            "w2": [[127 if (k + i) % 3 == 0 else (-127 if (k + i) % 3 == 1 else 0) for i in range(32)] for k in range(4)],
            "b2": [-32767, 0, 1, 32767],
        }
        src32 = net_aux.render(m32)
        self.assertEqual(net_aux.decode(src32), m32)

        # Reject invalid D, H, weights, biases, types
        bad_models: list[object] = [
            _zero_model(h=1, d=1),
            _zero_model(h=1, d=11),
            _zero_model(h=1, d=13),
            _zero_model(h=1, d=32),
            _zero_model(h=0, d=12),
            _zero_model(h=33, d=12),
            {**_zero_model(1), "b1": [32768]},
            {**_zero_model(1), "b2": [0, 0, 0, -32768]},
            {**_zero_model(1), "w1": [[128] + [0] * 11]},
            {**_zero_model(1), "w2": [[-128], [0], [0], [0]]},
            {**_zero_model(1), "b1": [True]},
            {**_zero_model(1), "extra": 0},
            None,
        ]
        for bad in bad_models:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    net_aux.render(bad)

    def test_biases_matching_old_and_new_goal_ids_and_negatives(self) -> None:
        goal_biases = [
            12027, -12027,
            12010, -12010,
            12013, -12013,
            12100, -12100,
            12111, -12111,
            12120, -12120,
            12131, -12131,
            12132, -12132,
            12135, -12135,
            12136, -12136,
        ]
        for b2 in (
            [12027, -12100, 12120, -12136],
            [-12010, 12013, -12132, 12135],
        ):
            model = {
                "w1": [[((i + j) % 3) - 1 for j in range(12)] for i in range(len(goal_biases))],
                "b1": list(goal_biases),
                "w2": [[1 if (k + i) % 4 == 0 else (-1 if (k + i) % 4 == 1 else 0) for i in range(len(goal_biases))] for k in range(4)],
                "b2": list(b2),
            }
            src = net_aux.render(model)
            for i, bias in enumerate(goal_biases):
                lit = str(bias) if bias >= 0 else f"0 - {-bias}"
                self.assertIn(f"        int h{i} = {lit};\n", src)
            for k, bias in enumerate(b2):
                lit = str(bias) if bias >= 0 else f"0 - {-bias}"
                self.assertIn(f"        int y{k} = {lit};\n", src)

            decoded = net_aux.decode(src)
            self.assertEqual(decoded, model)

            x = [j % 16 for j in range(12)]
            goals = {net_aux.ACK: 1, **{g: v for g, v in zip(net_aux.INPUTS, x)}}
            after = _run_xs(src, goals)
            want = net_emit.score(model, x)
            self.assertEqual(net_decode.score(decoded, x), want)
            self.assertEqual([after[g] for g in net_aux.SCORES], want)
            self.assertEqual(after[net_aux.ACK], 2)

    def test_decode_score_consistency_and_parallel_coexistence(self) -> None:
        rng = random.Random(202619)
        for h in (1, 4, 16, 32):
            model = {
                "w1": [[0 if rng.random() < 0.4 else rng.randint(-127, 127) for _ in range(12)] for _ in range(h)],
                "b1": [rng.randint(-32767, 32767) for _ in range(h)],
                "w2": [[0 if rng.random() < 0.4 else rng.randint(-127, 127) for _ in range(h)] for _ in range(4)],
                "b2": [rng.randint(-32767, 32767) for _ in range(4)],
            }
            src = net_aux.render(model)
            decoded = net_aux.decode(src)
            self.assertEqual(decoded, model)
            for x in ([0] * 12, [15] * 12, [rng.randint(0, 15) for _ in range(12)]):
                want = net_emit.score(model, x)
                self.assertEqual(net_decode.score(decoded, x), want)
                goals = {net_aux.ACK: 1, **{g: v for g, v in zip(net_aux.INPUTS, x)}}
                after = _run_xs(src, goals)
                self.assertEqual([after[g] for g in net_aux.SCORES], want)
                self.assertEqual(after[net_aux.ACK], 2)

        # Guard no-op when ACK != 1
        src = net_aux.render(_sample_model())
        for flag in (-1, 0, 2, 9):
            init = {net_aux.ACK: flag, 12120: 15, 12132: 999}
            self.assertEqual(_run_xs(src, init), init)

        # Parallel abNet and abChoice share one goal table without interfering
        m_net = _sample_model()
        m_aux = _zero_model(h=2)
        m_aux["w1"] = [[2] * 12, [-1] * 12]
        m_aux["b1"] = [10, 5]
        m_aux["w2"] = [[3, -2], [-1, 4], [0, 1], [5, 5]]
        m_aux["b2"] = [12027, -12120, 7, -9]

        x_net = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        x_aux = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        shared = {
            net_emit.RECEIPT_GOAL: 1,
            **{net_emit.INPUT_BASE + j: v for j, v in enumerate(x_net)},
            net_aux.ACK: 1,
            **{g: v for g, v in zip(net_aux.INPUTS, x_aux)},
        }
        after = _run_xs(net_aux.render(m_aux), _run_xs(net_emit.render(m_net), shared))
        self.assertEqual(after[net_emit.RECEIPT_GOAL], 2)
        self.assertEqual(after[net_aux.ACK], 2)
        self.assertEqual([after[net_emit.OUTPUT_BASE + k] for k in range(4)], net_emit.score(m_net, x_net))
        self.assertEqual([after[g] for g in net_aux.SCORES], net_decode.score(net_aux.decode(net_aux.render(m_aux)), x_aux))

    def test_decode_rejects_other_functions_and_cross_function_injection(self) -> None:
        m = _sample_model()
        abnet_src = net_emit.render(m)
        choice_src = net_aux.render(m)

        bad_cases = [
            abnet_src,
            choice_src.replace("void abChoice() {", "void abChoice2() {", 1),
            abnet_src + choice_src,
            choice_src + abnet_src,
            choice_src + choice_src,
            choice_src + "void helper() {\n}\n",
            "int g = 0;\n" + choice_src,
            choice_src.replace(
                "        xsSetGoal(12136, 2);\n",
                "        abNet();\n        xsSetGoal(12136, 2);\n",
                1,
            ),
            choice_src.replace(
                "        int h0 = 0 - 123;\n",
                "        void abNet() {\n        int h0 = 0 - 123;\n",
                1,
            ),
            "void abChoice() {\n    abNet();\n}\n",
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad[:60]):
                with self.assertRaises(ValueError):
                    net_aux.decode(bad)

    def test_decode_rejects_slot_swaps_extra_calls_aliases_and_dirty_input(self) -> None:
        base = net_aux.render(_sample_model())

        def rep(old: str, new: str) -> str:
            self.assertIn(old, base)
            return base.replace(old, new, 1)

        # D = 11 and D = 13 variants
        d11 = rep("        int x11 = xsGetGoal(12131);\n", "").replace("        h0 = h0 + x11 * 9;\n", "").replace("        h1 = h1 + x11 * 1;\n", "")
        d13_score = rep("        int x11 = xsGetGoal(12131);\n", "        int x11 = xsGetGoal(12131);\n        int x12 = xsGetGoal(12132);\n")
        d13_old = rep("        int x11 = xsGetGoal(12131);\n", "        int x11 = xsGetGoal(12131);\n        int x12 = xsGetGoal(12112);\n")
        d13_ack = rep("        int x11 = xsGetGoal(12131);\n", "        int x11 = xsGetGoal(12131);\n        int x12 = xsGetGoal(12136);\n")

        # H = 0 and H = 33
        h0 = "\n".join([
            "void abChoice() {",
            "    if (xsGetGoal(12136) == 1) {",
            *(f"        int x{j} = xsGetGoal({12120 + j});" for j in range(12)),
            *(f"        int y{k} = 0;\n        xsSetGoal({12132 + k}, y{k});" for k in range(4)),
            "        xsSetGoal(12136, 2);",
            "    }",
            "}",
        ]) + "\n"
        h33 = "\n".join([
            "void abChoice() {",
            "    if (xsGetGoal(12136) == 1) {",
            *(f"        int x{j} = xsGetGoal({12120 + j});" for j in range(12)),
            *(f"        int h{i} = 0;\n        if (h{i} < 0) {{\n            h{i} = 0;\n        }}" for i in range(33)),
            *(f"        int y{k} = 0;\n        xsSetGoal({12132 + k}, y{k});" for k in range(4)),
            "        xsSetGoal(12136, 2);",
            "    }",
            "}",
        ]) + "\n"

        bad_cases: list[object] = [
            # Non-str / encoding / line endings / dirty lines
            None,
            123,
            base.encode("ascii"),
            "",
            "\n",
            base[:-1],
            base + "\n",
            "\n" + base,
            base.replace("\n", "\r\n"),
            base.replace("\n", "\r", 1),
            "\ufeff" + base,
            rep("        int x0 = xsGetGoal(12120);\n", "\n        int x0 = xsGetGoal(12120);\n"),
            rep("        int x0 = xsGetGoal(12120);", "\t\tint x0 = xsGetGoal(12120);"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = xsGetGoal(12120); "),
            rep("void abChoice() {", "void abChoice() { // dirty"),
            rep("        int h0 = 0 - 123;\n", "        /* dirty */\n        int h0 = 0 - 123;\n"),
            # Slot swaps: old abNet slots leaked into abChoice
            rep("    if (xsGetGoal(12136) == 1) {", "    if (xsGetGoal(12027) == 1) {"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = xsGetGoal(12100);"),
            rep("        xsSetGoal(12132, y0);", "        xsSetGoal(12010, y0);"),
            rep("        xsSetGoal(12136, 2);", "        xsSetGoal(12027, 2);"),
            # Slot swaps: cross-role or permuted abChoice slots
            rep("    if (xsGetGoal(12136) == 1) {", "    if (xsGetGoal(12120) == 1) {"),
            rep("    if (xsGetGoal(12136) == 1) {", "    if (xsGetGoal(12132) == 1) {"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = xsGetGoal(12121);"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = xsGetGoal(12132);"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = xsGetGoal(12136);"),
            rep("        xsSetGoal(12132, y0);", "        xsSetGoal(12133, y0);"),
            rep("        xsSetGoal(12132, y0);", "        xsSetGoal(12120, y0);"),
            rep("        xsSetGoal(12132, y0);", "        xsSetGoal(12136, y0);"),
            rep("        xsSetGoal(12136, 2);", "        xsSetGoal(12132, 2);"),
            rep("        xsSetGoal(12136, 2);", "        xsSetGoal(12120, 2);"),
            # Dimension bounds
            d11,
            d13_score,
            d13_old,
            d13_ack,
            h0,
            h33,
            # Extra calls
            rep("        xsSetGoal(12136, 2);\n", "        xsSetGoal(12136, 2);\n        xsSetGoal(12136, 2);\n"),
            rep("    }\n}", "    }\n    xsSetGoal(12136, 2);\n}"),
            rep("        int h0 = 0 - 123;", "        int h0 = xsGetGoal(12120);"),
            rep("        int h0 = 0 - 123;\n", "        xsGetGoal(12120);\n        int h0 = 0 - 123;\n"),
            # Aliases and non-canonical forms
            rep("    if (xsGetGoal(12136) == 1) {", "    int ack = 12136;\n    if (xsGetGoal(ack) == 1) {"),
            rep("        int x0 = xsGetGoal(12120);", "        int a0 = xsGetGoal(12120);"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = myGet(12120);"),
            rep("    if (xsGetGoal(12136) == 1) {", "    if (xsGetGoal(012136) == 1) {"),
            rep("    if (xsGetGoal(12136) == 1) {", "    if (xsGetGoal( 12136 ) == 1) {"),
            rep("        int x0 = xsGetGoal(12120);", "        int x0 = xsGetGoal(12120 + 0);"),
            rep("        xsSetGoal(12132, y0);", "        xsSetGoal(12132,y0);"),
            rep("        int h0 = 0 - 123;", "        int h0 = -123;"),
            rep("        int y0 = 0;", "        int y0 = 0 - 0;"),
            rep("        if (h0 < 0) {", "        if (h0 <= 0) {"),
            rep("    if (xsGetGoal(12136) == 1) {", "    if (xsGetGoal(12136) == 0) {"),
            rep("        xsSetGoal(12136, 2);", "        xsSetGoal(12136, 3);"),
        ]
        for idx, bad in enumerate(bad_cases):
            with self.subTest(case=idx):
                with self.assertRaises(ValueError):
                    net_aux.decode(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
