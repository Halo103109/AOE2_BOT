"""Unit tests for the pure-stdlib 0.7.3 wave reference evaluator."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
import random
import unittest

from tools.net_wave_reference import (
    HIDDEN_DIM,
    INPUT_DIM,
    INT32_MAX,
    INT32_MIN,
    OUTPUT_DIM,
    RAW_BOUNDS,
    WAVE_DIV,
    evaluate,
)

MIN_RAW = [4, 0, 0, 2, 0, 0, 125, 52, 45, 2, 4, 1]
MAX_SPEAR_RAW = [25, 12, 23, 21, 8, 0, 800, 400, 390, 25, 22, 16]
MAX_SCOUT_RAW = [25, 12, 23, 21, 0, 8, 800, 400, 390, 25, 22, 16]
MID_RAW = [20, 4, 11, 7, 0, 0, 247, 79, 188, 12, 10, 6]


class _IntSubclass(int):
    pass


def _zero_model() -> dict[str, object]:
    return {
        "w1": [[0] * INPUT_DIM for _ in range(HIDDEN_DIM)],
        "b1": [0] * HIDDEN_DIM,
        "w2": [[0] * HIDDEN_DIM for _ in range(OUTPUT_DIM)],
        "b2": [0] * OUTPUT_DIM,
    }


def _hand_model() -> dict[str, object]:
    model = _zero_model()
    w1: list[list[int]] = model["w1"]  # type: ignore[assignment]
    b1: list[int] = model["b1"]  # type: ignore[assignment]
    w2: list[list[int]] = model["w2"]  # type: ignore[assignment]
    b2: list[int] = model["b2"]  # type: ignore[assignment]
    # h0 = relu(2*x0 - 3*x1 + 5*x3 - 10)
    w1[0][0] = 2
    w1[0][1] = -3
    w1[0][3] = 5
    b1[0] = -10
    # h1 = relu(-4*x6 + 1*x7 + 2)  (often negative -> ReLU to 0)
    w1[1][6] = -4
    w1[1][7] = 1
    b1[1] = 2
    # h31 = relu(1*x11 + 7)
    w1[31][11] = 1
    b1[31] = 7
    # y3 = 3*h0 - 2*h1 + 4*h31 - 25
    w2[3][0] = 3
    w2[3][1] = -2
    w2[3][31] = 4
    b2[3] = -25
    return model


class TestIndependence(unittest.TestCase):
    def test_pure_stdlib_no_forbidden_imports(self) -> None:
        src = Path(__file__).resolve().parents[1] / "tools" / "net_wave_reference.py"
        tree = ast.parse(src.read_text(encoding="utf8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
        self.assertEqual(imported, {"__future__"})


class TestMinMaxAndSupport(unittest.TestCase):
    def test_exact_min_and_max_supported(self) -> None:
        model = _zero_model()

        low = evaluate(MIN_RAW, model)
        self.assertEqual(set(low.keys()), {"x", "scores", "supported", "positive"})
        self.assertEqual(low["x"], [2, 0, 0, 1, 0, 0, 2, 2, 1, 1, 2, 0])
        self.assertEqual(low["scores"], [0, 0, 0, 0])
        self.assertIs(low["supported"], True)
        self.assertIs(low["positive"], False)

        hi_spear = evaluate(MAX_SPEAR_RAW, model)
        self.assertEqual(hi_spear["x"], [12, 12, 11, 10, 8, 0, 15, 15, 15, 12, 11, 8])
        self.assertIs(hi_spear["supported"], True)

        hi_scout = evaluate(MAX_SCOUT_RAW, model)
        self.assertEqual(hi_scout["x"], [12, 12, 11, 10, 0, 8, 15, 15, 15, 12, 11, 8])
        self.assertIs(hi_scout["supported"], True)

    def test_each_dimension_bounds_in_and_out(self) -> None:
        model = _zero_model()
        # Base with own_arch=25 so own_skirm can reach its upper bound 12 cleanly.
        base = [25, 0, 10, 6, 0, 0, 250, 100, 100, 10, 10, 5]
        self.assertIs(evaluate(base, model)["supported"], True)

        for idx, (lo, hi) in enumerate(RAW_BOUNDS):
            at_lo = list(base)
            at_lo[idx] = lo
            self.assertIs(evaluate(at_lo, model)["supported"], True, f"idx={idx} lo={lo}")

            below = list(base)
            below[idx] = lo - 1
            self.assertIs(evaluate(below, model)["supported"], False, f"idx={idx} lo-1={lo-1}")

            at_hi = list(base)
            at_hi[idx] = hi
            self.assertIs(evaluate(at_hi, model)["supported"], True, f"idx={idx} hi={hi}")

            above = list(base)
            above[idx] = hi + 1
            self.assertIs(evaluate(above, model)["supported"], False, f"idx={idx} hi+1={hi+1}")

    def test_own_archer_skirmisher_ratio(self) -> None:
        model = _zero_model()
        cases = [
            (4, 0, True),
            (4, 1, True),
            (4, 2, False),
            (5, 2, True),
            (5, 3, False),
            (24, 11, True),
            (24, 12, False),
            (25, 12, True),
            (25, 13, False),
        ]
        for own_arch, own_skirm, expected in cases:
            raw = list(MIN_RAW)
            raw[0], raw[1] = own_arch, own_skirm
            with self.subTest(own_arch=own_arch, own_skirm=own_skirm):
                self.assertIs(evaluate(raw, model)["supported"], expected)

    def test_enemy_spear_scout_mutual_exclusion(self) -> None:
        model = _zero_model()
        cases = [
            (0, 0, True),
            (1, 0, True),
            (8, 0, True),
            (0, 1, True),
            (0, 8, True),
            (1, 1, False),
            (8, 1, False),
            (1, 8, False),
            (8, 8, False),
        ]
        for spear, scout, expected in cases:
            raw = list(MID_RAW)
            raw[4], raw[5] = spear, scout
            with self.subTest(spear=spear, scout=scout):
                self.assertIs(evaluate(raw, model)["supported"], expected)

    def test_real_match_examples_from_docs(self) -> None:
        model = _zero_model()
        # AB-NetH opportunities (20/0 vs 3/7, 21/1 vs 3/11) and AB-NetI (16/0 vs 11/6, 247/79/188)
        for raw, expected_prefix in [
            ([20, 0, 3, 7, 0, 0, 200, 100, 100, 10, 10, 4], [10, 0, 1, 3, 0, 0]),
            ([21, 1, 3, 11, 0, 0, 200, 100, 100, 10, 10, 4], [10, 1, 1, 5, 0, 0]),
            ([16, 0, 11, 6, 0, 0, 247, 79, 188, 10, 10, 4], [8, 0, 5, 3, 0, 0, 4, 3, 7]),
        ]:
            res = evaluate(raw, model)
            self.assertIs(res["supported"], True)
            self.assertEqual(res["x"][: len(expected_prefix)], expected_prefix)


class TestDivisionAndSaturation(unittest.TestCase):
    def test_wave_div_and_floor_boundaries(self) -> None:
        self.assertEqual(WAVE_DIV, (2, 1, 2, 2, 1, 1, 50, 25, 25, 2, 2, 2))
        model = _zero_model()
        for idx, div in enumerate(WAVE_DIV):
            for q in (1, 2, 7, 14, 15):
                below = list(MIN_RAW)
                below[idx] = q * div - 1
                self.assertEqual(evaluate(below, model)["x"][idx], q - 1, (idx, div, q))

                exact = list(MIN_RAW)
                exact[idx] = q * div
                self.assertEqual(evaluate(exact, model)["x"][idx], q, (idx, div, q))

                top = list(MIN_RAW)
                top[idx] = q * div + div - 1
                self.assertEqual(evaluate(top, model)["x"][idx], min(15, q), (idx, div, q))

    def test_saturation_at_fifteen_and_support_split(self) -> None:
        model = _zero_model()
        for idx, div in enumerate(WAVE_DIV):
            for val, expected_bin in [
                (15 * div - 1, 14),
                (15 * div, 15),
                (15 * div + 1, 15),
                (16 * div, 15),
                (100000, 15),
                (INT32_MAX, 15),
            ]:
                raw = list(MIN_RAW)
                raw[idx] = val
                res = evaluate(raw, model)
                self.assertEqual(res["x"][idx], expected_bin, (idx, val))
                if val > RAW_BOUNDS[idx][1]:
                    self.assertIs(res["supported"], False, (idx, val))

        # Food and wood saturate to 15 inside the supported range (750..800 and 375..400).
        for idx, val, expected_bin, expected_sup in [
            (6, 749, 14, True),
            (6, 750, 15, True),
            (6, 800, 15, True),
            (6, 801, 15, False),
            (7, 374, 14, True),
            (7, 375, 15, True),
            (7, 400, 15, True),
            (7, 401, 15, False),
            (8, 374, 14, True),
            (8, 375, 15, True),
            (8, 390, 15, True),
            (8, 391, 15, False),
        ]:
            raw = list(MIN_RAW)
            raw[idx] = val
            res = evaluate(raw, model)
            self.assertEqual(res["x"][idx], expected_bin, (idx, val))
            self.assertIs(res["supported"], expected_sup, (idx, val))

    def test_negative_diagnostic_inputs_clamp_to_zero_and_never_supported(self) -> None:
        model = _zero_model()
        model["b2"][3] = 7  # type: ignore[index]

        all_neg = evaluate([-1] * INPUT_DIM, model)
        self.assertEqual(all_neg["x"], [0] * INPUT_DIM)
        self.assertEqual(all_neg["scores"], [0, 0, 0, 7])
        self.assertIs(all_neg["supported"], False)
        self.assertIs(all_neg["positive"], True)

        no_hostile = [10, 2, -1, -1, -1, -1, 200, 100, 100, 10, 10, 4]
        res = evaluate(no_hostile, model)
        self.assertEqual(res["x"], [5, 2, 0, 0, 0, 0, 4, 4, 4, 5, 5, 2])
        self.assertIs(res["supported"], False)
        self.assertIs(res["positive"], True)

        for idx, div in enumerate(WAVE_DIV):
            for neg in (-1, -div, -1000, INT32_MIN):
                raw = list(MID_RAW)
                raw[idx] = neg
                out = evaluate(raw, model)
                self.assertEqual(out["x"][idx], 0, (idx, neg))
                self.assertIs(out["supported"], False, (idx, neg))


class TestForwardPassAndPositiveFlag(unittest.TestCase):
    def test_hand_computed_relu_forward_and_non_mutation(self) -> None:
        model = _hand_model()
        raw = list(MID_RAW)
        raw_before = list(raw)
        model_before = copy.deepcopy(model)

        # MID_RAW -> x = [10, 4, 5, 3, 0, 0, 4, 3, 7, 6, 5, 3]
        # h0 = relu(2*10 - 3*4 + 5*3 - 10) = relu(20 - 12 + 15 - 10) = 13
        # h1 = relu(-4*4 + 1*3 + 2) = relu(-11) = 0
        # h31 = relu(3 + 7) = 10
        # y3 = 3*13 - 2*0 + 4*10 - 25 = 39 + 40 - 25 = 54
        res = evaluate(raw, model)
        self.assertEqual(res["x"], [10, 4, 5, 3, 0, 0, 4, 3, 7, 6, 5, 3])
        self.assertEqual(res["scores"], [0, 0, 0, 54])
        self.assertIs(res["supported"], True)
        self.assertIs(res["positive"], True)
        self.assertEqual(raw, raw_before)
        self.assertEqual(model, model_before)
        # Tuple raw produces the exact same output.
        self.assertEqual(evaluate(tuple(raw), model), res)

    def test_positive_strictly_greater_than_zero_and_decoupled_from_supported(self) -> None:
        for bias, expected_positive in [(-1, False), (0, False), (1, True)]:
            model = _zero_model()
            model["b2"][3] = bias  # type: ignore[index]
            sup_res = evaluate(MIN_RAW, model)
            self.assertEqual(sup_res["scores"], [0, 0, 0, bias])
            self.assertIs(sup_res["supported"], True)
            self.assertIs(sup_res["positive"], expected_positive)

            unsup_res = evaluate([-1] * INPUT_DIM, model)
            self.assertEqual(unsup_res["scores"], [0, 0, 0, bias])
            self.assertIs(unsup_res["supported"], False)
            self.assertIs(unsup_res["positive"], expected_positive)

    def test_randomized_quantized_model_parity(self) -> None:
        rng = random.Random(73034)
        model = {
            "w1": [[rng.randint(-127, 127) for _ in range(INPUT_DIM)] for _ in range(HIDDEN_DIM)],
            "b1": [rng.randint(-32767, 32767) for _ in range(HIDDEN_DIM)],
            "w2": [
                [0] * HIDDEN_DIM,
                [0] * HIDDEN_DIM,
                [0] * HIDDEN_DIM,
                [rng.randint(-127, 127) for _ in range(HIDDEN_DIM)],
            ],
            "b2": [0, 0, 0, rng.randint(-32767, 32767)],
        }
        for _ in range(50):
            raw = [rng.randint(-5, 900) for _ in range(INPUT_DIM)]
            x_ref = [max(0, min(15, v // d)) for v, d in zip(raw, WAVE_DIV)]
            h_ref = [
                max(0, model["b1"][i] + sum(model["w1"][i][j] * x_ref[j] for j in range(INPUT_DIM)))
                for i in range(HIDDEN_DIM)
            ]
            y3_ref = model["b2"][3] + sum(model["w2"][3][i] * h_ref[i] for i in range(HIDDEN_DIM))
            out = evaluate(raw, model)
            self.assertEqual(out["x"], x_ref)
            self.assertEqual(out["scores"], [0, 0, 0, y3_ref])
            self.assertIs(out["positive"], y3_ref > 0)


class TestSilentHeads(unittest.TestCase):
    def test_rejects_nonzero_first_three_output_weights(self) -> None:
        for head in (0, 1, 2):
            for idx in (0, 15, HIDDEN_DIM - 1):
                for val in (1, -1, 127):
                    model = _zero_model()
                    model["w2"][head][idx] = val  # type: ignore[index]
                    with self.subTest(head=head, idx=idx, val=val):
                        with self.assertRaises(ValueError):
                            evaluate(MIN_RAW, model)

    def test_rejects_nonzero_first_three_output_biases(self) -> None:
        for head in (0, 1, 2):
            for val in (1, -1, 32767):
                model = _zero_model()
                model["b2"][head] = val  # type: ignore[index]
                with self.subTest(head=head, val=val):
                    with self.assertRaises(ValueError):
                        evaluate(MIN_RAW, model)


class TestMalformedInputs(unittest.TestCase):
    def test_rejects_malformed_raw(self) -> None:
        model = _zero_model()
        bad_raws: list[object] = [
            None,
            12,
            "012345678901",
            b"012345678901",
            bytearray(12),
            {i: 0 for i in range(12)},
            set(range(12)),
            (i for i in range(12)),
            [],
            MIN_RAW[:11],
            MIN_RAW + [0],
            [True, *MIN_RAW[1:]],
            [False, *MIN_RAW[1:]],
            [4.0, *MIN_RAW[1:]],
            ["4", *MIN_RAW[1:]],
            [None, *MIN_RAW[1:]],
            [_IntSubclass(4), *MIN_RAW[1:]],
            [*MIN_RAW[:11], True],
        ]
        for bad in bad_raws:
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    evaluate(bad, model)

    def test_rejects_malformed_model(self) -> None:
        def mutated(**overrides: object) -> dict[str, object]:
            m = _zero_model()
            m.update(overrides)
            return m

        ragged_w1 = [[0] * INPUT_DIM for _ in range(HIDDEN_DIM)]
        ragged_w1[5] = [0] * (INPUT_DIM - 1)

        ragged_w2 = [[0] * HIDDEN_DIM for _ in range(OUTPUT_DIM)]
        ragged_w2[3] = [0] * (HIDDEN_DIM + 1)

        tuple_row_w1 = [[0] * INPUT_DIM for _ in range(HIDDEN_DIM)]
        tuple_row_w1[0] = (0,) * INPUT_DIM  # type: ignore[assignment]

        tuple_row_w2 = [[0] * HIDDEN_DIM for _ in range(OUTPUT_DIM)]
        tuple_row_w2[3] = (0,) * HIDDEN_DIM  # type: ignore[assignment]

        bool_w1 = [[0] * INPUT_DIM for _ in range(HIDDEN_DIM)]
        bool_w1[2][3] = True  # type: ignore[index]

        float_b1 = [0] * HIDDEN_DIM
        float_b1[0] = 0.0  # type: ignore[call-overload]

        subclass_w2 = [[0] * HIDDEN_DIM for _ in range(OUTPUT_DIM)]
        subclass_w2[3][0] = _IntSubclass(1)

        bool_b2 = [0, 0, 0, False]

        bad_models: list[tuple[str, object]] = [
            ("none", None),
            ("list", []),
            ("missing_w1", {k: v for k, v in _zero_model().items() if k != "w1"}),
            ("missing_b2", {k: v for k, v in _zero_model().items() if k != "b2"}),
            ("extra_key", {**_zero_model(), "extra": 0}),
            ("w1_tuple", mutated(w1=tuple([0] * INPUT_DIM for _ in range(HIDDEN_DIM)))),
            ("w1_row_tuple", mutated(w1=tuple_row_w1)),
            ("w1_short", mutated(w1=[[0] * INPUT_DIM for _ in range(HIDDEN_DIM - 1)])),
            ("w1_long", mutated(w1=[[0] * INPUT_DIM for _ in range(HIDDEN_DIM + 1)])),
            ("w1_ragged", mutated(w1=ragged_w1)),
            ("w1_bool", mutated(w1=bool_w1)),
            ("b1_tuple", mutated(b1=(0,) * HIDDEN_DIM)),
            ("b1_short", mutated(b1=[0] * (HIDDEN_DIM - 1))),
            ("b1_float", mutated(b1=float_b1)),
            ("w2_tuple", mutated(w2=tuple([0] * HIDDEN_DIM for _ in range(OUTPUT_DIM)))),
            ("w2_row_tuple", mutated(w2=tuple_row_w2)),
            ("w2_short", mutated(w2=[[0] * HIDDEN_DIM for _ in range(OUTPUT_DIM - 1)])),
            ("w2_long", mutated(w2=[[0] * HIDDEN_DIM for _ in range(OUTPUT_DIM + 1)])),
            ("w2_ragged", mutated(w2=ragged_w2)),
            ("w2_int_subclass", mutated(w2=subclass_w2)),
            ("b2_tuple", mutated(b2=(0, 0, 0, 0))),
            ("b2_short", mutated(b2=[0, 0, 0])),
            ("b2_bool", mutated(b2=bool_b2)),
        ]
        for name, bad in bad_models:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    evaluate(MIN_RAW, bad)


class TestInt32Overflow(unittest.TestCase):
    def test_raw_int32_boundaries(self) -> None:
        model = _zero_model()
        for bad_val in (INT32_MAX + 1, INT32_MIN - 1):
            raw = list(MIN_RAW)
            raw[0] = bad_val
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    evaluate(raw, model)

    def test_parameter_int32_overflow(self) -> None:
        for bad_val in (INT32_MAX + 1, INT32_MIN - 1):
            m1 = _zero_model()
            m1["w1"][0][0] = bad_val  # type: ignore[index]
            with self.assertRaises(ValueError):
                evaluate(MIN_RAW, m1)

            m2 = _zero_model()
            m2["b1"][0] = bad_val  # type: ignore[index]
            with self.assertRaises(ValueError):
                evaluate(MIN_RAW, m2)

            m3 = _zero_model()
            m3["w2"][3][0] = bad_val  # type: ignore[index]
            with self.assertRaises(ValueError):
                evaluate(MIN_RAW, m3)

            m4 = _zero_model()
            m4["b2"][3] = bad_val  # type: ignore[index]
            with self.assertRaises(ValueError):
                evaluate(MIN_RAW, m4)

    def test_layer1_product_and_accumulation_overflow(self) -> None:
        # MIN_RAW has x[0] == 2.
        # Product overflow: 2 * 2**30 == 2**31 > INT32_MAX.
        m_prod = _zero_model()
        m_prod["w1"][0][0] = 1 << 30  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_prod)

        # Negative product overflow: x[0] == 3 (raw[0] == 6), 3 * (-2**30) < INT32_MIN.
        raw3 = list(MIN_RAW)
        raw3[0] = 6
        m_neg_prod = _zero_model()
        m_neg_prod["w1"][0][0] = -(1 << 30)  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(raw3, m_neg_prod)

        # Exact INT32_MAX boundary in layer 1 succeeds.
        m_ok = _zero_model()
        m_ok["b1"][0] = INT32_MAX - 2  # type: ignore[index]
        m_ok["w1"][0][0] = 1  # type: ignore[index]
        m_ok["w2"][3][0] = 1  # type: ignore[index]
        out = evaluate(MIN_RAW, m_ok)
        self.assertEqual(out["scores"][3], INT32_MAX)
        self.assertIs(out["positive"], True)

        # One past INT32_MAX in layer 1 accumulation overflows.
        m_pos_acc = _zero_model()
        m_pos_acc["b1"][0] = INT32_MAX - 1  # type: ignore[index]
        m_pos_acc["w1"][0][0] = 1  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_pos_acc)

        # Exact INT32_MIN boundary in layer 1 succeeds (ReLU clamps to 0).
        m_min_ok = _zero_model()
        m_min_ok["b1"][0] = INT32_MIN + 2  # type: ignore[index]
        m_min_ok["w1"][0][0] = -1  # type: ignore[index]
        self.assertEqual(evaluate(MIN_RAW, m_min_ok)["scores"], [0, 0, 0, 0])

        # One past INT32_MIN in layer 1 overflows even though ReLU would zero it.
        m_neg_acc = _zero_model()
        m_neg_acc["b1"][0] = INT32_MIN + 1  # type: ignore[index]
        m_neg_acc["w1"][0][0] = -1  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_neg_acc)

        # Transient mid-loop overflow in layer 1 must be rejected even if final sum fits.
        # MIN_RAW has x[0] == 2 and x[3] == 1.
        m_transient = _zero_model()
        m_transient["b1"][0] = INT32_MAX - 5  # type: ignore[index]
        m_transient["w1"][0][0] = 10  # type: ignore[index]  # acc = INT32_MAX + 15 -> overflow
        m_transient["w1"][0][3] = -20  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_transient)

    def test_layer2_product_and_accumulation_overflow(self) -> None:
        # Product overflow in layer 2: h0 = 100000, w2[3][0] = 30000 -> 3_000_000_000.
        m_prod = _zero_model()
        m_prod["b1"][0] = 100000  # type: ignore[index]
        m_prod["w2"][3][0] = 30000  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_prod)

        # Negative product overflow in layer 2.
        m_neg_prod = _zero_model()
        m_neg_prod["b1"][0] = 100000  # type: ignore[index]
        m_neg_prod["w2"][3][0] = -30000  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_neg_prod)

        # Running accumulation positive overflow in layer 2: 2**30 + 2**30 = 2**31.
        m_pos_acc = _zero_model()
        m_pos_acc["b1"][0] = 1 << 30  # type: ignore[index]
        m_pos_acc["b1"][1] = 1 << 30  # type: ignore[index]
        m_pos_acc["w2"][3][0] = 1  # type: ignore[index]
        m_pos_acc["w2"][3][1] = 1  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_pos_acc)

        # Exact INT32_MIN in layer 2 succeeds; -1 more overflows.
        m_min_ok = _zero_model()
        m_min_ok["b1"][0] = 1 << 30  # type: ignore[index]
        m_min_ok["b1"][1] = 1 << 30  # type: ignore[index]
        m_min_ok["w2"][3][0] = -1  # type: ignore[index]
        m_min_ok["w2"][3][1] = -1  # type: ignore[index]
        res = evaluate(MIN_RAW, m_min_ok)
        self.assertEqual(res["scores"], [0, 0, 0, INT32_MIN])
        self.assertIs(res["positive"], False)

        m_min_over = copy.deepcopy(m_min_ok)
        m_min_over["b2"][3] = -1  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_min_over)

        # Transient mid-loop overflow in layer 2 must be rejected even if final sum fits.
        m_transient = _zero_model()
        m_transient["b1"][0] = 1 << 30  # type: ignore[index]
        m_transient["b1"][1] = 1 << 30  # type: ignore[index]
        m_transient["b1"][2] = 1 << 30  # type: ignore[index]
        m_transient["w2"][3][0] = 1  # type: ignore[index]
        m_transient["w2"][3][1] = 1  # type: ignore[index]
        m_transient["w2"][3][2] = -1  # type: ignore[index]
        with self.assertRaises(ValueError):
            evaluate(MIN_RAW, m_transient)


if __name__ == "__main__":
    unittest.main()
