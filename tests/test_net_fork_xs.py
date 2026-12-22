"""Unit tests for tools.net_fork_xs (abFork isolated XS scorer)."""

from __future__ import annotations

from copy import deepcopy
import random
import unittest

from tools import (
    net_arc_xs, net_aux, net_decode, net_early_xs, net_emit,
    net_fire_xs, net_fork_xs as fork, net_raid_xs, net_wave_xs,
)


def _zero(h: int = 8, d: int = 12, out: int = 4) -> dict:
    return {"w1": [[0] * d for _ in range(h)], "b1": [0] * h, "w2": [[0] * h for _ in range(out)], "b2": [0] * out}


def _skeleton(h: int, d: int = 12, out: int = 4) -> str:
    return "\n".join([
        "void abFork() {", "    if (xsGetGoal(12816) == 1) {",
        *(f"        int x{j} = xsGetGoal({12800 + j});" for j in range(d)),
        *(f"        int h{i} = 0;\n        if (h{i} < 0) {{\n            h{i} = 0;\n        }}" for i in range(h)),
        *(f"        int y{k} = 0;\n        xsSetGoal({12812 + k}, y{k});" for k in range(out)),
        "        xsSetGoal(12816, 2);", "    }", "}",
    ]) + "\n"


def _colliding_model(h: int, seed: int) -> dict:
    rng = random.Random(seed)
    goal_biases = [
        *range(12800, 12817), -12800, -12811, -12812, -12815, -12816,
        12027, -12027, 12100, -12111, 12010, -12013, 32767, -32767, 0, 1,
    ]
    b1 = [goal_biases[i] for i in range(h)]
    w1 = [[0 if rng.random() < 0.3 else rng.randint(-127, 127) for _ in range(12)] for _ in range(h)]
    w1[0][:6] = [1, -1, 2, -2, 127, -127]
    w2 = [[0 if rng.random() < 0.3 else rng.randint(-127, 127) for _ in range(h)] for _ in range(4)]
    return {"w1": w1, "b1": b1, "w2": w2, "b2": [12800, -12812, 12816, -12027]}


class NetForkXsTests(unittest.TestCase):
    def test_slots_and_disjointness(self) -> None:
        self.assertEqual(fork.INPUTS, tuple(range(12800, 12812)))
        self.assertEqual(fork.SCORES, tuple(range(12812, 12816)))
        self.assertEqual(fork.ACK, 12816)
        fork_slots = {fork.ACK, *fork.INPUTS, *fork.SCORES}
        self.assertEqual(len(fork_slots), 17)
        others = [
            {net_emit.RECEIPT_GOAL, *(net_emit.INPUT_BASE + j for j in range(12)), *(net_emit.OUTPUT_BASE + k for k in range(4))},
            *({m.ACK, *m.INPUTS, *m.SCORES} for m in (net_aux, net_fire_xs, net_raid_xs, net_early_xs, net_arc_xs, net_wave_xs)),
        ]
        for peer in others:
            self.assertTrue(fork_slots.isdisjoint(peer))

    def test_roundtrip_widths_and_goal_literal_collisions(self) -> None:
        rng = random.Random(202638)
        for h in (8, 16, 32):
            model = _colliding_model(h, 3800 + h)
            snap = deepcopy(model)
            src = fork.render(model)
            self.assertEqual(model, snap)
            self.assertTrue(src.startswith("void abFork() {\n    if (xsGetGoal(12816) == 1) {\n"))
            self.assertIn("        int h0 = 12800;\n", src)
            if h == 32:
                self.assertIn("        int h16 = 12816;\n", src)
                self.assertIn("        int h21 = 0 - 12816;\n", src)
            self.assertIn("        int y2 = 12816;\n", src)
            self.assertIn("        int y3 = 0 - 12027;\n", src)
            decoded = fork.decode(src)
            self.assertEqual(decoded, model)
            self.assertEqual(fork.render(decoded), src)
            for x in ([0] * 12, [15] * 12, [rng.randint(0, 15) for _ in range(12)]):
                self.assertEqual(net_decode.score(decoded, x), net_emit.score(model, x))

    def test_boundary_arithmetic(self) -> None:
        pos = {"w1": [[127] * 12 for _ in range(32)], "b1": [32767] * 32,
               "w2": [[127] * 32, [-127] * 32, [127 if i % 2 == 0 else -127 for i in range(32)], [0] * 32],
               "b2": [32767, -32767, 0, -12816]}
        h_max = 32767 + 12 * 15 * 127
        expected_pos = [32767 + 32 * h_max * 127, -32767 - 32 * h_max * 127, 0, -12816]
        self.assertLess(max(abs(v) for v in expected_pos), 2**31 - 1)
        self.assertEqual(net_decode.score(fork.decode(fork.render(pos)), [15] * 12), expected_pos)

        neg = {**_zero(8), "w1": [[-127] * 12 for _ in range(8)], "b1": [-32767] * 8, "w2": [[127] * 8 for _ in range(4)], "b2": [-32767, -1, 0, 32767]}
        self.assertEqual(net_decode.score(fork.decode(fork.render(neg)), [15] * 12), neg["b2"])

        edge = {**_zero(8), "w1": [[1] + [0] * 11 for _ in range(8)], "b1": [-1, 0, 1, -2, -1, 0, 1, 2], "w2": [[1] * 8, [-1] * 8, [0] * 8, [2] * 8]}
        self.assertEqual(net_decode.score(fork.decode(fork.render(edge)), [1] + [0] * 11), [9, -9, 0, 18])

        for bad_x in ([-1] + [0] * 11, [16] + [0] * 11, [0] * 11, [0] * 13, [True] + [0] * 11):
            with self.subTest(bad_x=bad_x):
                with self.assertRaises(ValueError):
                    net_emit.score(edge, bad_x)
                with self.assertRaises(ValueError):
                    net_decode.score(edge, bad_x)

    def test_render_rejects_invalid_models(self) -> None:
        bad = [
            *(_zero(8, d) for d in (1, 11, 13, 32)), *(_zero(h, 12) for h in (0, 1, 4, 7, 9, 15, 17, 24, 31, 33)),
            _zero(8, 12, 3), _zero(8, 12, 5),
            {**_zero(8), "w1": [[128] + [0] * 11] + [[0] * 12 for _ in range(7)]},
            {**_zero(8), "w2": [[-128] + [0] * 7] + [[0] * 8 for _ in range(3)]},
            {**_zero(8), "b1": [32768] + [0] * 7}, {**_zero(8), "b2": [0, 0, 0, -32768]},
            {**_zero(8), "b1": [True] + [0] * 7}, {**_zero(8), "b2": [0.0, 0, 0, 0]},
            {**_zero(8), "extra": 0}, {"w1": _zero(8)["w1"]}, None,
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                fork.render(item)

    def test_decode_rejects_wrong_interface_mixed_and_invalid_xs(self) -> None:
        m32 = _colliding_model(32, 99)
        base = fork.render(m32)
        mutations = [
            ("void abFork() {", "void abFork2() {"), ("void abFork() {", "void abFork() { // x"),
            ("    if (xsGetGoal(12816) == 1) {", "    if (xsGetGoal(12716) == 1) {"),
            ("    if (xsGetGoal(12816) == 1) {", "    if (xsGetGoal(12800) == 1) {"),
            ("    if (xsGetGoal(12816) == 1) {", "    if (xsGetGoal(12816) == 0) {"),
            ("        int x0 = xsGetGoal(12800);", "        int x0 = xsGetGoal(12100);"),
            ("        int x0 = xsGetGoal(12800);", "        int x0 = xsGetGoal(12812);"),
            ("        int x0 = xsGetGoal(12800);", "        int x0 = xsGetGoal(12816);"),
            ("        xsSetGoal(12812, y0);", "        xsSetGoal(12010, y0);"),
            ("        xsSetGoal(12812, y0);", "        xsSetGoal(12800, y0);"),
            ("        xsSetGoal(12812, y0);", "        xsSetGoal(12816, y0);"),
            ("        xsSetGoal(12816, 2);", "        xsSetGoal(12812, 2);"),
            ("        xsSetGoal(12816, 2);", "        xsSetGoal(12816, 3);"),
            ("        xsSetGoal(12816, 2);\n", "        abWave();\n        xsSetGoal(12816, 2);\n"),
            ("        int h21 = 0 - 12816;", "        int h21 = -12816;"),
            ("        if (h0 < 0) {", "        if (h0 <= 0) {"),
        ]
        bad_sources: list[object] = [
            None, 123, base.encode("ascii"), "", base[:-1], base + "\n", base.replace("\n", "\r\n"), "\ufeff" + base,
            net_emit.render(m32), net_aux.render(m32), net_fire_xs.render(m32), net_early_xs.render(m32), net_wave_xs.render(m32),
            base + net_wave_xs.render(m32), net_early_xs.render(m32) + base, base + net_emit.render(m32), base + base,
            _skeleton(8, d=11), _skeleton(8, d=13), _skeleton(8, out=3), _skeleton(8, out=5),
            *(_skeleton(h) for h in (0, 1, 7, 12, 24, 33)),
            *((self.assertIn(old, base), base.replace(old, new, 1))[1] for old, new in mutations),
        ]
        for idx, src in enumerate(bad_sources):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                fork.decode(src)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
