"""Unit tests for tools.net_fire_xs (abFire XS generator and strict decoder)."""

from __future__ import annotations

from copy import deepcopy
import random
import unittest

from tools import net_aux, net_decode, net_emit, net_fire_xs as fire


def _zero(h: int = 1, d: int = 12) -> dict:
    return {"w1": [[0] * d for _ in range(h)], "b1": [0] * h, "w2": [[0] * h for _ in range(4)], "b2": [0, 0, 0, 0]}


def _sample() -> dict:
    return {"w1": [[9, 0, -2, 4, 0, 1, -7, 3, 0, -5, 2, 8], [-4, 6, 0, -1, 5, 0, -3, 2, 7, 0, -6, 1]], "b1": [-12200, 12027], "w2": [[-8, 3], [0, 0], [2, -5], [4, 1]], "b2": [0, -12216, 12120, 12212]}


def _skeleton(h: int) -> str:
    return "\n".join([
        "void abFire() {", "    if (xsGetGoal(12216) == 1) {", *(f"        int x{j} = xsGetGoal({12200 + j});" for j in range(12)),
        *(f"        int h{i} = 0;\n        if (h{i} < 0) {{\n            h{i} = 0;\n        }}" for i in range(h)),
        *(f"        int y{k} = 0;\n        xsSetGoal({12212 + k}, y{k});" for k in range(4)), "        xsSetGoal(12216, 2);", "    }", "}",
    ]) + "\n"


class NetFireXsTests(unittest.TestCase):
    def test_slots_and_disjointness(self) -> None:
        self.assertEqual(fire.INPUTS, tuple(range(12200, 12212)))
        self.assertEqual(fire.SCORES, tuple(range(12212, 12216)))
        self.assertEqual(fire.ACK, 12216)
        fire_slots = {fire.ACK, *fire.INPUTS, *fire.SCORES}
        abnet_slots = {net_emit.RECEIPT_GOAL, *(net_emit.INPUT_BASE + j for j in range(12)), *(net_emit.OUTPUT_BASE + k for k in range(4))}
        aux_slots = {net_aux.ACK, *net_aux.INPUTS, *net_aux.SCORES}
        self.assertEqual(len(fire_slots), 17)
        self.assertTrue(fire_slots.isdisjoint(abnet_slots))
        self.assertTrue(fire_slots.isdisjoint(aux_slots))

    def test_roundtrip_golden_extremes_and_goal_literal_biases(self) -> None:
        m1 = {**_zero(1), "b1": [-32767], "b2": [-32767, 0, 1, 32767]}
        snap = deepcopy(m1)
        src1 = fire.render(m1)
        self.assertEqual(m1, snap)
        expected = _skeleton(1).replace("int h0 = 0;", "int h0 = 0 - 32767;").replace("int y0 = 0;", "int y0 = 0 - 32767;").replace("int y2 = 0;", "int y2 = 1;").replace("int y3 = 0;", "int y3 = 32767;")
        self.assertEqual(src1, expected)
        self.assertEqual(fire.decode(src1), m1)

        rng = random.Random(202620)
        models = [
            _sample(),
            {"w1": [[127 if (i + j) % 2 == 0 else -127 for j in range(12)] for i in range(32)], "b1": [32767 if i % 2 == 0 else -32767 for i in range(32)], "w2": [[(i + k) % 3 - 1 for i in range(32)] for k in range(4)], "b2": [-12027, 12100, -12200, 12216]},
            *({"w1": [[0 if rng.random() < 0.4 else rng.randint(-127, 127) for _ in range(12)] for _ in range(h)], "b1": [rng.randint(-32767, 32767) for _ in range(h)], "w2": [[0 if rng.random() < 0.4 else rng.randint(-127, 127) for _ in range(h)] for _ in range(4)], "b2": [rng.randint(-32767, 32767) for _ in range(4)]} for h in (1, 5, 16, 32)),
        ]
        for model in models:
            src = fire.render(model)
            decoded = fire.decode(src)
            self.assertEqual(decoded, model)
            self.assertEqual(fire.render(decoded), src)
            for x in ([0] * 12, [15] * 12, [rng.randint(0, 15) for _ in range(12)]):
                self.assertEqual(net_decode.score(decoded, x), net_emit.score(model, x))

    def test_render_rejects_invalid_models(self) -> None:
        bad = [
            _zero(1, 1), _zero(1, 11), _zero(1, 13), _zero(1, 32), _zero(0, 12), _zero(33, 12),
            {**_zero(1), "w1": [[128] + [0] * 11]}, {**_zero(1), "w2": [[-128], [0], [0], [0]]},
            {**_zero(1), "b1": [32768]}, {**_zero(1), "b2": [0, 0, 0, -32768]},
            {**_zero(1), "b1": [True]}, {**_zero(1), "extra": 0}, None,
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                fire.render(item)

    def test_decode_rejects_adversarial_inputs(self) -> None:
        m = _sample()
        base = fire.render(m)
        d11 = base.replace("        int x11 = xsGetGoal(12211);\n", "").replace("        h0 = h0 + x11 * 8;\n", "").replace("        h1 = h1 + x11 * 1;\n", "")
        mutations = [
            ("void abFire() {", "void abFire2() {"), ("void abFire() {", "void abFire() { // c"),
            ("        int x0 = xsGetGoal(12200);", "\t\tint x0 = xsGetGoal(12200);"),
            ("        int x0 = xsGetGoal(12200);", "        int x0 = xsGetGoal(12200); "),
            ("        int h0 = 0 - 12200;\n", "        /* c */\n        int h0 = 0 - 12200;\n"),
            ("        xsSetGoal(12216, 2);\n", "        abNet();\n        xsSetGoal(12216, 2);\n"),
            ("        xsSetGoal(12216, 2);\n", "        xsSetGoal(12216, 2);\n        xsSetGoal(12216, 2);\n"),
            *(("    if (xsGetGoal(12216) == 1) {", f"    if (xsGetGoal({g}) == 1) {{") for g in (12027, 12136, 12200, 12212, "012216", " 12216 ")),
            *(("        int x0 = xsGetGoal(12200);", f"        int x0 = xsGetGoal({g});") for g in (12100, 12120, 12201, 12212, 12216, "12200 + 0")),
            *(("        xsSetGoal(12212, y0);", f"        xsSetGoal({g}, y0);") for g in (12010, 12132, 12213, 12200, 12216)),
            *(("        xsSetGoal(12216, 2);", f"        xsSetGoal({g}, 2);") for g in (12027, 12136, 12212)),
            *(("        int x11 = xsGetGoal(12211);\n", f"        int x11 = xsGetGoal(12211);\n        int x12 = xsGetGoal({g});\n") for g in (12212, 12216, 12112)),
            ("        xsSetGoal(12212, y0);", "        xsSetGoal(12212,y0);"),
            ("        int h0 = 0 - 12200;", "        int h0 = -12200;"), ("        int y0 = 0;", "        int y0 = 0 - 0;"),
            ("        if (h0 < 0) {", "        if (h0 <= 0) {"), ("    if (xsGetGoal(12216) == 1) {", "    if (xsGetGoal(12216) == 0) {"),
            ("        xsSetGoal(12216, 2);", "        xsSetGoal(12216, 3);"), ("        int x0 = xsGetGoal(12200);", "        int a0 = xsGetGoal(12200);"),
        ]
        bad_sources: list[object] = [
            None, 123, base.encode("ascii"), "", "\n", base[:-1], base + "\n", "\n" + base,
            base.replace("\n", "\r\n"), base.replace("\n", "\r", 1), "\ufeff" + base,
            net_emit.render(m), net_aux.render(m), base + net_emit.render(m), net_aux.render(m) + base,
            base + "void extra() {\n}\n", "int g = 0;\n" + base, d11, _skeleton(0), _skeleton(33),
            *((self.assertIn(old, base), base.replace(old, new, 1))[1] for old, new in mutations),
        ]
        for idx, src in enumerate(bad_sources):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                fire.decode(src)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
