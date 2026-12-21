from copy import deepcopy
import random
import re
import unittest

from tools import net_emit

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def _toy_model() -> dict:
    return {
        "w1": [
            [12, 0, -1],
            [-5, 3, 1],
        ],
        "b1": [-123, 0],
        "w2": [
            [-12, 4],
            [0, 0],
            [1, -7],
            [5, 2],
        ],
        "b2": [0, -7, 3, 19],
    }


def _parse_and_run_xs(source: str, goals: dict[int, int]) -> tuple[dict[int, int], dict[str, int]]:
    """Strictly verify the fixed XS grammar and simulate execution under signed int32."""
    if not source.isascii():
        raise AssertionError("source must be ASCII")
    if "\r" in source:
        raise AssertionError("source must use LF line endings only")
    if not source.endswith("\n") or source.endswith("\n\n"):
        raise AssertionError("source must end with a single LF")

    lines = source[:-1].split("\n")
    for idx, line in enumerate(lines):
        if not line:
            raise AssertionError(f"empty line at {idx + 1}")
        if "//" in line or "/*" in line or "*/" in line:
            raise AssertionError(f"comment found at line {idx + 1}: {line!r}")
        if line.endswith(" ") or "\t" in line:
            raise AssertionError(f"trailing space or tab at line {idx + 1}: {line!r}")
        stripped = line.lstrip(" ")
        if "  " in stripped:
            raise AssertionError(f"extra interior spaces at line {idx + 1}: {line!r}")

    if len(lines) < 5:
        raise AssertionError("source too short")
    if lines[0] != "void abNet() {":
        raise AssertionError(f"unexpected header: {lines[0]!r}")
    if lines[1] != "    if (xsGetGoal(12027) == 1) {":
        raise AssertionError(f"unexpected guard: {lines[1]!r}")
    if lines[-3] != "        xsSetGoal(12027, 2);":
        raise AssertionError(f"unexpected receipt write: {lines[-3]!r}")
    if lines[-2] != "    }":
        raise AssertionError(f"unexpected guard close: {lines[-2]!r}")
    if lines[-1] != "}":
        raise AssertionError(f"unexpected function close: {lines[-1]!r}")

    body = lines[2:-3]
    pos = 0

    def parse_bias(text: str) -> int:
        if re.fullmatch(r"0|[1-9][0-9]*", text):
            val = int(text)
            if val > 32767:
                raise AssertionError(f"bias literal out of range: {text}")
            return val
        m = re.fullmatch(r"0 - ([1-9][0-9]*)", text)
        if m:
            val = int(m.group(1))
            if val > 32767:
                raise AssertionError(f"negative bias literal out of range: {text}")
            return -val
        raise AssertionError(f"invalid bias expression: {text!r}")

    def check_int32(val: int, label: str) -> int:
        if not (INT32_MIN <= val <= INT32_MAX):
            raise AssertionError(f"int32 overflow in {label}: {val}")
        return val

    # 1. Input reads: int x{j} = xsGetGoal(12100 + j);
    d = 0
    while pos < len(body) and body[pos].startswith("        int x"):
        expected = f"        int x{d} = xsGetGoal({12100 + d});"
        if body[pos] != expected:
            raise AssertionError(f"expected {expected!r}, got {body[pos]!r}")
        d += 1
        pos += 1
    if not (1 <= d <= 32):
        raise AssertionError(f"invalid input count: {d}")

    # 2. Hidden unit blocks
    hidden_ops: list[tuple[int, list[tuple[int, int]]]] = []
    h = 0
    while pos < len(body) and body[pos].startswith("        int h"):
        m = re.fullmatch(rf"        int h{h} = (.+);", body[pos])
        if not m:
            raise AssertionError(f"invalid hidden init: {body[pos]!r}")
        bias = parse_bias(m.group(1))
        pos += 1

        terms: list[tuple[int, int]] = []
        last_j = -1
        term_re = re.compile(rf"        h{h} = h{h} ([+-]) x(0|[1-9][0-9]*) \* ([1-9][0-9]*);")
        while pos < len(body) and body[pos].startswith(f"        h{h} = "):
            tm = term_re.fullmatch(body[pos])
            if not tm:
                raise AssertionError(f"invalid hidden term: {body[pos]!r}")
            sign = 1 if tm.group(1) == "+" else -1
            j = int(tm.group(2))
            mag = int(tm.group(3))
            if not (0 <= j < d) or j <= last_j:
                raise AssertionError(f"hidden input index out of order: j={j}, last={last_j}")
            if not (1 <= mag <= 127):
                raise AssertionError(f"hidden weight magnitude out of range: {mag}")
            last_j = j
            terms.append((j, sign * mag))
            pos += 1

        if pos + 2 >= len(body):
            raise AssertionError(f"missing ReLU block for h{h}")
        if body[pos] != f"        if (h{h} < 0) {{":
            raise AssertionError(f"invalid ReLU if: {body[pos]!r}")
        if body[pos + 1] != f"            h{h} = 0;":
            raise AssertionError(f"invalid ReLU body: {body[pos + 1]!r}")
        if body[pos + 2] != "        }":
            raise AssertionError(f"invalid ReLU close: {body[pos + 2]!r}")
        pos += 3

        hidden_ops.append((bias, terms))
        h += 1
    if not (1 <= h <= 32):
        raise AssertionError(f"invalid hidden count: {h}")

    # 3. Output unit blocks
    output_ops: list[tuple[int, list[tuple[int, int]]]] = []
    for k in range(4):
        if pos >= len(body):
            raise AssertionError(f"missing output block y{k}")
        m = re.fullmatch(rf"        int y{k} = (.+);", body[pos])
        if not m:
            raise AssertionError(f"invalid output init: {body[pos]!r}")
        bias = parse_bias(m.group(1))
        pos += 1

        terms = []
        last_i = -1
        term_re = re.compile(rf"        y{k} = y{k} ([+-]) h(0|[1-9][0-9]*) \* ([1-9][0-9]*);")
        while pos < len(body) and body[pos].startswith(f"        y{k} = "):
            tm = term_re.fullmatch(body[pos])
            if not tm:
                raise AssertionError(f"invalid output term: {body[pos]!r}")
            sign = 1 if tm.group(1) == "+" else -1
            i = int(tm.group(2))
            mag = int(tm.group(3))
            if not (0 <= i < h) or i <= last_i:
                raise AssertionError(f"output hidden index out of order: i={i}, last={last_i}")
            if not (1 <= mag <= 127):
                raise AssertionError(f"output weight magnitude out of range: {mag}")
            last_i = i
            terms.append((i, sign * mag))
            pos += 1

        expected_set = f"        xsSetGoal({12010 + k}, y{k});"
        if pos >= len(body) or body[pos] != expected_set:
            raise AssertionError(f"expected {expected_set!r}, got {body[pos] if pos < len(body) else None!r}")
        pos += 1
        output_ops.append((bias, terms))

    if pos != len(body):
        raise AssertionError(f"unexpected trailing body lines: {body[pos:]!r}")

    # Simulate XS execution with signed int32 tracking
    state = dict(goals)
    stats = {
        "max_l1_prod": 0,
        "max_l1_acc": 0,
        "max_l2_prod": 0,
        "max_l2_acc": 0,
    }
    if state.get(12027, 0) != 1:
        return state, stats

    xs = [check_int32(state.get(12100 + j, 0), f"x{j}") for j in range(d)]
    hs: list[int] = []
    for i, (bias, terms) in enumerate(hidden_ops):
        acc = check_int32(bias, f"h{i}_init")
        stats["max_l1_acc"] = max(stats["max_l1_acc"], abs(acc))
        for j, weight in terms:
            prod = check_int32(xs[j] * abs(weight), f"h{i}_term_{j}")
            stats["max_l1_prod"] = max(stats["max_l1_prod"], abs(prod))
            acc = check_int32(acc + prod if weight > 0 else acc - prod, f"h{i}_acc_{j}")
            stats["max_l1_acc"] = max(stats["max_l1_acc"], abs(acc))
        if acc < 0:
            acc = 0
        hs.append(acc)

    for k, (bias, terms) in enumerate(output_ops):
        acc = check_int32(bias, f"y{k}_init")
        stats["max_l2_acc"] = max(stats["max_l2_acc"], abs(acc))
        for i, weight in terms:
            prod = check_int32(hs[i] * abs(weight), f"y{k}_term_{i}")
            stats["max_l2_prod"] = max(stats["max_l2_prod"], abs(prod))
            acc = check_int32(acc + prod if weight > 0 else acc - prod, f"y{k}_acc_{i}")
            stats["max_l2_acc"] = max(stats["max_l2_acc"], abs(acc))
        state[12010 + k] = acc

    state[12027] = 2
    return state, stats


class NetEmitTests(unittest.TestCase):
    def test_validate_valid_dimensions_and_non_mutation(self):
        m = _toy_model()
        snap = deepcopy(m)
        self.assertEqual(net_emit.validate(m), (3, 2))
        self.assertEqual(m, snap)

        # Asymmetric dimensions confirm (D, H) order
        for d, h in ((1, 1), (1, 32), (32, 1), (32, 32), (5, 11), (11, 5)):
            model = {
                "w1": [[0] * d for _ in range(h)],
                "b1": [0] * h,
                "w2": [[0] * h for _ in range(4)],
                "b2": [0, 0, 0, 0],
            }
            self.assertEqual(net_emit.validate(model), (d, h))

        # Exact legal weight and bias bounds
        bounds = {
            "w1": [[-127, 0, 127]],
            "b1": [-32767],
            "w2": [[-127], [0], [1], [127]],
            "b2": [-32767, 0, 1, 32767],
        }
        self.assertEqual(net_emit.validate(bounds), (3, 1))

    def test_validate_rejects_invalid_models(self):
        bad_models: list[tuple[str, object]] = [
            ("none", None),
            ("list", []),
            ("tuple", ()),
            ("missing_key", {"w1": [[1]], "b1": [0], "w2": [[1]] * 4}),
            ("extra_key", {**_toy_model(), "extra": 0}),
            ("w1_empty", {"w1": [], "b1": [], "w2": [[]] * 4, "b2": [0] * 4}),
            ("w1_empty_row", {"w1": [[]], "b1": [0], "w2": [[0]] * 4, "b2": [0] * 4}),
            ("h_too_large", {
                "w1": [[0] for _ in range(33)],
                "b1": [0] * 33,
                "w2": [[0] * 33 for _ in range(4)],
                "b2": [0] * 4,
            }),
            ("d_too_large", {
                "w1": [[0] * 33],
                "b1": [0],
                "w2": [[0] for _ in range(4)],
                "b2": [0] * 4,
            }),
            ("w1_tuple", {**_toy_model(), "w1": ([1, 2, 3], [4, 5, 6])}),
            ("w1_row_tuple", {**_toy_model(), "w1": [(1, 2, 3), [4, 5, 6]]}),
            ("b1_tuple", {**_toy_model(), "b1": (0, 0)}),
            ("w2_tuple", {**_toy_model(), "w2": ([0, 0], [0, 0], [0, 0], [0, 0])}),
            ("w2_row_tuple", {**_toy_model(), "w2": [(0, 0), [0, 0], [0, 0], [0, 0]]}),
            ("b2_tuple", {**_toy_model(), "b2": (0, 0, 0, 0)}),
            ("jagged_w1", {**_toy_model(), "w1": [[1, 2, 3], [4, 5]]}),
            ("jagged_w2", {**_toy_model(), "w2": [[1, 2], [3], [4, 5], [6, 7]]}),
            ("b1_wrong_len", {**_toy_model(), "b1": [0]}),
            ("w2_3_rows", {**_toy_model(), "w2": [[0, 0]] * 3}),
            ("w2_5_rows", {**_toy_model(), "w2": [[0, 0]] * 5}),
            ("w2_wrong_h", {**_toy_model(), "w2": [[0, 0, 0]] * 4}),
            ("b2_3_elems", {**_toy_model(), "b2": [0, 0, 0]}),
            ("b2_5_elems", {**_toy_model(), "b2": [0, 0, 0, 0, 0]}),
        ]

        # Weight/bias out-of-range and bad element types
        for key, path, bad_vals in (
            ("w1", ("w1", 0, 0), (-128, 128, 1000, True, False, 0.0, 1.0, "1", None)),
            ("b1", ("b1", 0), (-32768, 32768, 99999, True, False, 0.0, "0", None)),
            ("w2", ("w2", 3, 1), (-128, 128, -999, True, False, 1.5, "2", None)),
            ("b2", ("b2", 2), (-32768, 32768, -99999, True, False, -0.0, "3", None)),
        ):
            for val in bad_vals:
                m = _toy_model()
                target = m
                for step in path[:-1]:
                    target = target[step]
                target[path[-1]] = val
                bad_models.append((f"{key}_{val!r}", m))

        for label, bad in bad_models:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    net_emit.validate(bad)
                with self.assertRaises(ValueError):
                    net_emit.render(bad)
                with self.assertRaises(ValueError):
                    net_emit.score(bad, [0, 0, 0])

    def test_score_rejects_invalid_x(self):
        m = _toy_model()
        bad_xs: list[object] = [
            None,
            0,
            "012",
            b"\x00\x01\x02",
            {0: 1, 1: 2, 2: 3},
            {0, 1, 2},
            (v for v in (0, 1, 2)),
            [],
            [0, 1],
            [0, 1, 2, 3],
            [-1, 0, 0],
            [0, 16, 0],
            [0, 0, 100],
            [True, 0, 0],
            [0, False, 0],
            [0.0, 0, 0],
            [0, 1.0, 0],
            [0, "2", 0],
            [0, None, 0],
        ]
        for bad_x in bad_xs:
            with self.subTest(x=bad_x):
                with self.assertRaises(ValueError):
                    net_emit.score(m, bad_x)

    def test_score_exact_math_and_relu_boundary(self):
        # Single hidden unit to probe ReLU at -1, 0, +1
        relu_model = {
            "w1": [[1, -1]],
            "b1": [0],
            "w2": [[10], [-3], [0], [1]],
            "b2": [-5, 2, -1, 0],
        }
        self.assertEqual(net_emit.score(relu_model, [4, 5]), [-5, 2, -1, 0])  # h_pre = -1 -> 0
        self.assertEqual(net_emit.score(relu_model, [5, 5]), [-5, 2, -1, 0])  # h_pre = 0 -> 0
        self.assertEqual(net_emit.score(relu_model, [6, 5]), [5, -1, -1, 1])  # h_pre = 1 -> 1

        # Toy model hand calculation: x = [10, 15, 2]
        # h0 = relu(-123 + 12*10 - 1*2) = relu(-5) = 0
        # h1 = relu(0 - 5*10 + 3*15 + 1*2) = relu(-3) = 0
        m = _toy_model()
        out0 = net_emit.score(m, [10, 15, 2])
        self.assertEqual(out0, [0, -7, 3, 19])
        self.assertTrue(all(type(v) is int for v in out0))

        # x = (12, 15, 1) -> h0 = relu(-123 + 144 - 1) = 20; h1 = relu(-60 + 45 + 1) = 0
        # y = [-12*20, -7, 3 + 20, 19 + 5*20] = [-240, -7, 23, 119]
        self.assertEqual(net_emit.score(m, (12, 15, 1)), [-240, -7, 23, 119])

    def test_render_exact_golden_text(self):
        model = _toy_model()
        expected = "\n".join([
            "void abNet() {",
            "    if (xsGetGoal(12027) == 1) {",
            "        int x0 = xsGetGoal(12100);",
            "        int x1 = xsGetGoal(12101);",
            "        int x2 = xsGetGoal(12102);",
            "        int h0 = 0 - 123;",
            "        h0 = h0 + x0 * 12;",
            "        h0 = h0 - x2 * 1;",
            "        if (h0 < 0) {",
            "            h0 = 0;",
            "        }",
            "        int h1 = 0;",
            "        h1 = h1 - x0 * 5;",
            "        h1 = h1 + x1 * 3;",
            "        h1 = h1 + x2 * 1;",
            "        if (h1 < 0) {",
            "            h1 = 0;",
            "        }",
            "        int y0 = 0;",
            "        y0 = y0 - h0 * 12;",
            "        y0 = y0 + h1 * 4;",
            "        xsSetGoal(12010, y0);",
            "        int y1 = 0 - 7;",
            "        xsSetGoal(12011, y1);",
            "        int y2 = 3;",
            "        y2 = y2 + h0 * 1;",
            "        y2 = y2 - h1 * 7;",
            "        xsSetGoal(12012, y2);",
            "        int y3 = 19;",
            "        y3 = y3 + h0 * 5;",
            "        y3 = y3 + h1 * 2;",
            "        xsSetGoal(12013, y3);",
            "        xsSetGoal(12027, 2);",
            "    }",
            "}",
        ]) + "\n"
        rendered = net_emit.render(model)
        self.assertEqual(rendered, expected)

    def test_render_all_zero_weights_keeps_reads_and_relu(self):
        model = {
            "w1": [[0, 0]],
            "b1": [-5],
            "w2": [[0], [0], [0], [0]],
            "b2": [0, 1, -1, 32767],
        }
        expected = "\n".join([
            "void abNet() {",
            "    if (xsGetGoal(12027) == 1) {",
            "        int x0 = xsGetGoal(12100);",
            "        int x1 = xsGetGoal(12101);",
            "        int h0 = 0 - 5;",
            "        if (h0 < 0) {",
            "            h0 = 0;",
            "        }",
            "        int y0 = 0;",
            "        xsSetGoal(12010, y0);",
            "        int y1 = 1;",
            "        xsSetGoal(12011, y1);",
            "        int y2 = 0 - 1;",
            "        xsSetGoal(12012, y2);",
            "        int y3 = 32767;",
            "        xsSetGoal(12013, y3);",
            "        xsSetGoal(12027, 2);",
            "    }",
            "}",
        ]) + "\n"
        self.assertEqual(net_emit.render(model), expected)

    def test_xs_guard_noop_when_12027_not_one(self):
        src = net_emit.render(_toy_model())
        for flag in (-1, 0, 2, 99):
            initial = {12027: flag, 12100: 12, 12101: 15, 12102: 1, 12010: 777}
            after, _ = _parse_and_run_xs(src, initial)
            self.assertEqual(after, initial)

    def test_random_networks_xs_matches_score(self):
        rng = random.Random(202604)
        for case_idx in range(40):
            d = rng.choice((1, 2, 5, 12, 32)) if case_idx < 10 else rng.randint(1, 32)
            h = rng.choice((1, 2, 7, 16, 32)) if case_idx < 10 else rng.randint(1, 32)
            zero_prob = 0.7 if case_idx % 2 == 0 else 0.1

            def rand_w() -> int:
                return 0 if rng.random() < zero_prob else rng.randint(-127, 127)

            model = {
                "w1": [[rand_w() for _ in range(d)] for _ in range(h)],
                "b1": [rng.randint(-32767, 32767) for _ in range(h)],
                "w2": [[rand_w() for _ in range(h)] for _ in range(4)],
                "b2": [rng.randint(-32767, 32767) for _ in range(4)],
            }
            self.assertEqual(net_emit.validate(model), (d, h))
            src = net_emit.render(model)

            for x in (
                [0] * d,
                [15] * d,
                [rng.randint(0, 15) for _ in range(d)],
            ):
                want = net_emit.score(model, x)
                goals = {12027: 1, **{12100 + j: val for j, val in enumerate(x)}}
                after, _ = _parse_and_run_xs(src, goals)
                got = [after[12010 + k] for k in range(4)]
                self.assertEqual(got, want)
                self.assertEqual(after[12027], 2)

    def test_saturation_bounds_and_intermediate_product_ceiling(self):
        d, h = 32, 32
        x_max = [15] * d

        # Maximum positive saturation on y0, maximum negative on y1, zero weights on y2,
        # alternating sign cancelation on y3.
        model_pos = {
            "w1": [[127] * d for _ in range(h)],
            "b1": [32767] * h,
            "w2": [
                [127] * h,
                [-127] * h,
                [0] * h,
                [127 if i % 2 == 0 else -127 for i in range(h)],
            ],
            "b2": [32767, -32767, 0, -32767],
        }
        src_pos = net_emit.render(model_pos)
        self.assertIn("        int x31 = xsGetGoal(12131);\n", src_pos)
        self.assertIn("        int h31 = 32767;\n", src_pos)
        self.assertNotIn("x00", src_pos)
        self.assertNotIn("h00", src_pos)

        expected_h = 32767 + 32 * 127 * 15  # 93,727
        expected_y_max = 32767 + 32 * 127 * expected_h  # 380,939,295
        self.assertEqual(expected_h, 93_727)
        self.assertEqual(expected_y_max, 380_939_295)
        self.assertLess(expected_y_max, INT32_MAX)

        want = [expected_y_max, -expected_y_max, 0, -32767]
        self.assertEqual(net_emit.score(model_pos, x_max), want)

        goals = {12027: 1, **{12100 + j: 15 for j in range(d)}}
        after, stats = _parse_and_run_xs(src_pos, goals)
        self.assertEqual([after[12010 + k] for k in range(4)], want)
        self.assertEqual(after[12027], 2)
        self.assertEqual(stats["max_l1_prod"], 15 * 127)
        self.assertEqual(stats["max_l1_acc"], 93_727)
        self.assertEqual(stats["max_l2_prod"], 93_727 * 127)
        self.assertEqual(stats["max_l2_acc"], 380_939_295)

        # Maximum negative pre-ReLU saturation: h_pre = -93,727 -> clipped to 0
        model_neg_h = {
            "w1": [[-127] * d for _ in range(h)],
            "b1": [-32767] * h,
            "w2": [[127] * h, [-127] * h, [127] * h, [-127] * h],
            "b2": [32767, -32767, 0, -1],
        }
        src_neg = net_emit.render(model_neg_h)
        want_neg = [32767, -32767, 0, -1]
        self.assertEqual(net_emit.score(model_neg_h, x_max), want_neg)
        after_neg, stats_neg = _parse_and_run_xs(src_neg, goals)
        self.assertEqual([after_neg[12010 + k] for k in range(4)], want_neg)
        self.assertEqual(after_neg[12027], 2)
        self.assertEqual(stats_neg["max_l1_prod"], 15 * 127)
        self.assertEqual(stats_neg["max_l1_acc"], 93_727)
        self.assertEqual(stats_neg["max_l2_prod"], 0)
        self.assertEqual(stats_neg["max_l2_acc"], 32_767)


if __name__ == "__main__":
    unittest.main()
