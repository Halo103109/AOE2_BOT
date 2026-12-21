"""Offline tests for tools.xs_float using synthetic 1-hidden-layer models only."""
from __future__ import annotations

import ast
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import struct
import unittest

import tools.xs_float as xs_float
from training.apprentice import batch_data, compiled, student


def _f32(value: float) -> float:
    """Round a finite float to IEEE-754 binary32 using stdlib struct only."""
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


def _scalar_f32_logits(model: dict, feat: dict[str, int]) -> list[float]:
    """Pure-Python scalar float32 oracle (no NumPy, no BLAS, no FMA)."""
    z = [
        _f32(_f32(_f32(feat[name]) - _f32(m)) / _f32(s))
        for name, m, s in zip(model["features"], model["mean"], model["scale"])
    ]
    h: list[float] = []
    for row, bias in zip(model["w1"], model["b1"]):
        acc = _f32(bias)
        for w, v in zip(row, z):
            prod = _f32(_f32(w) * v)
            acc = _f32(acc + prod)
        h.append(0.0 if acc <= 0.0 else acc)
    logits: list[float] = []
    for row, bias in zip(model["w2"], model["b2"]):
        acc = _f32(bias)
        for w, v in zip(row, h):
            prod = _f32(_f32(w) * v)
            acc = _f32(acc + prod)
        logits.append(acc)
    return logits


def _base_model(**overrides) -> dict:
    model = {
        "schema": student.SCHEMA,
        "topic": "synth",
        "features": ["a", "enemy_dist_ct", "missing_enemy_dist_ct", "can_raid"],
        "actions": ["hold", "raid", "wall"],
        "mean": [0.0, 2.0, 0.0, 0.0],
        "scale": [1.0, 2.0, 1.0, 1.0],
        "w1": [
            [1.0, 0.5, -1.0, 0.5],
            [-0.5, 1.0, 2.0, 0.0],
        ],
        "b1": [0.0, -0.5],
        "w2": [
            [1.0, 0.0],
            [0.5, 1.0],
            [-0.5, 0.5],
        ],
        "b2": [0.25, 0.0, 0.5],
    }
    model.update(overrides)
    return model


def _random_model(rng: random.Random, n_f: int, n_h: int, n_a: int) -> dict:
    actions = [f"act{i}" for i in range(n_a)]
    raw_names = [f"f{i}" for i in range(n_f)]
    features = list(raw_names) + ["enemy_dist_ct", "missing_enemy_dist_ct", f"can_{actions[0]}"]
    nf = len(features)
    vec = lambda n, lo, hi: [rng.uniform(lo, hi) for _ in range(n)]
    return {
        "schema": student.SCHEMA,
        "topic": "rand_topic",
        "features": features,
        "actions": actions,
        "mean": vec(nf, -4.0, 4.0),
        "scale": vec(nf, 0.5, 5.0),
        "w1": [vec(nf, -2.0, 2.0) for _ in range(n_h)],
        "b1": vec(n_h, -1.0, 1.0),
        "w2": [vec(n_h, -2.0, 2.0) for _ in range(n_a)],
        "b2": vec(n_a, -1.0, 1.0),
    }


class XsFloatTests(unittest.TestCase):
    def test_numpy_is_imported_inside_function_only(self):
        source = Path(xs_float.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "numpy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "numpy")
        self.assertNotIn("np", vars(xs_float))
        self.assertNotIn("numpy", vars(xs_float))

    def test_exact_powers_of_two_expansion_abstain_and_json_types(self):
        model = _base_model()
        snapshot = deepcopy(model)
        raw_samples = [
            # enemy_dist_ct=4 -> z=[1, 1, 0, 1], h=[2, 0], logits=[2.25, 1.0, -0.5] -> hold (0)
            ({"a": 1, "enemy_dist_ct": 4, "unused_raw": 7}, ["wall", "hold", "raid"]),
            # sentinel 99999 -> enemy_dist_ct=0, missing=1; legal=['raid'] -> can_raid=1
            # z=[0, -1, 1, 1], h=[0, 0.5], logits=[0.25, 0.5, 0.75]; only raid legal -> raid (1)
            ({"a": 0, "enemy_dist_ct": batch_data.SENTINEL}, ["raid", "unknown_act"]),
            # no known legal action -> abstained (255 on both sides)
            ({"a": 2, "enemy_dist_ct": 2}, ["keep", "other_unknown"]),
        ]
        # Single-pass generator input
        result = xs_float.compare(model, (item for item in raw_samples))
        self.assertEqual(model, snapshot)

        expected_codes = bytes([0, 1, 255])
        expected_hash = sha256(expected_codes).hexdigest()
        self.assertEqual(
            result,
            {
                "rows": 3,
                "matched": 2,
                "changed": 0,
                "abstained": 1,
                "max_abs_error": 0.0,
                "near_ties": 0,
                "min_margin": 1.25,
                "reference_sha256": expected_hash,
                "float32_sha256": expected_hash,
            },
        )
        # Verify strictly JSON-native Python scalar types
        for key in ("rows", "matched", "changed", "abstained", "near_ties"):
            self.assertIs(type(result[key]), int)
        self.assertIs(type(result["max_abs_error"]), float)
        self.assertIs(type(result["min_margin"]), float)
        self.assertIs(type(result["reference_sha256"]), str)
        self.assertIs(type(result["float32_sha256"]), str)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_bias_first_sequential_order_without_blas_reordering(self):
        # Accumulating from bias = 2**24:
        # (((2**24 + 1.0) + 1.0) - 2**24) == 0.0 in float32, whereas float64/pairwise/bias-last gives 2.0.
        big = float(1 << 24)
        model_absorb = {
            "schema": student.SCHEMA,
            "topic": "order",
            "features": ["f0", "f1", "f2"],
            "actions": ["a0", "a1"],
            "mean": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "w1": [[1.0, 1.0, 1.0]],
            "b1": [big],
            "w2": [[0.0], [1.0]],
            "b2": [1.0, 0.0],
        }
        # f0=1, f1=1, f2=-2**24 -> float64 h=2.0 (a1=2.0 > a0=1.0), float32 h=0.0 (a0=1.0 > a1=0.0)
        sample = ({"f0": 1, "f1": 1, "f2": -(1 << 24)}, ["a0", "a1"])
        res_absorb = xs_float.compare(model_absorb, [sample])
        self.assertEqual((res_absorb["rows"], res_absorb["matched"], res_absorb["changed"], res_absorb["abstained"]), (1, 0, 1, 0))
        self.assertEqual(res_absorb["max_abs_error"], 2.0)
        self.assertEqual(res_absorb["reference_sha256"], sha256(bytes([1])).hexdigest())
        self.assertEqual(res_absorb["float32_sha256"], sha256(bytes([0])).hexdigest())

        # Reordering features so -2**24 cancels bias first gives 2.0 in both float32 and float64.
        model_cancel = deepcopy(model_absorb)
        model_cancel["features"] = ["f2", "f0", "f1"]
        res_cancel = xs_float.compare(model_cancel, [sample])
        self.assertEqual((res_cancel["rows"], res_cancel["matched"], res_cancel["changed"], res_cancel["abstained"]), (1, 1, 0, 0))
        self.assertEqual(res_cancel["max_abs_error"], 0.0)
        self.assertEqual(res_cancel["reference_sha256"], sha256(bytes([1])).hexdigest())
        self.assertEqual(res_cancel["float32_sha256"], sha256(bytes([1])).hexdigest())

    def test_separate_multiply_then_add_no_fma(self):
        # a = b = 1 + 2**-23, c = -(1 + 2**-22).
        # Exact / FMA: a*b + c = 2**-46 > 0 -> picks a1 (index 1).
        # Separate float32 mul then add: f32(a*b) = 1 + 2**-22, + c = 0.0 -> ties a0 (0.0) -> model order picks a0 (index 0).
        a = 1.0 + 2.0**-23
        c = -(1.0 + 2.0**-22)
        model = {
            "schema": student.SCHEMA,
            "topic": "nofma",
            "features": ["x"],
            "actions": ["a0", "a1"],
            "mean": [0.0],
            "scale": [1.0],
            "w1": [[a]],
            "b1": [0.0],
            "w2": [[0.0], [a]],
            "b2": [0.0, c],
        }
        res = xs_float.compare(model, [({"x": 1}, ["a1", "a0"])])
        self.assertEqual((res["rows"], res["matched"], res["changed"], res["abstained"]), (1, 0, 1, 0))
        self.assertAlmostEqual(res["max_abs_error"], 2.0**-46, places=20)
        self.assertEqual(res["near_ties"], 1)
        self.assertAlmostEqual(res["min_margin"], 2.0**-46, places=20)
        self.assertEqual(res["reference_sha256"], sha256(bytes([1])).hexdigest())
        self.assertEqual(res["float32_sha256"], sha256(bytes([0])).hexdigest())

    def test_tie_breaking_legal_mask_near_ties_and_empty_samples(self):
        # w2 rows make: a0 = 0.0, a1 = x * 1e-4, a2 = 10.0 (always highest, often masked out)
        model = {
            "schema": student.SCHEMA,
            "topic": "ties",
            "features": ["x"],
            "actions": ["a0", "a1", "a2"],
            "mean": [0.0],
            "scale": [1.0],
            "w1": [[1.0]],
            "b1": [0.0],
            "w2": [[0.0], [1e-4], [1.0]],
            "b2": [0.0, 0.0, 10.0],
        }
        samples = [
            ({"x": 0}, ["a1", "a0"]),          # exact tie 0.0 vs 0.0 -> model order picks a0 (0); margin=0 <= 1e-4
            ({"x": 1}, ["a0", "a1"]),          # margin = 1e-4 <= 1e-4 (near tie), picks a1 (1)
            ({"x": 2}, ["a0", "a1"]),          # margin = 2e-4 > 1e-4 (not near tie), picks a1 (1)
            ({"x": -5}, ["a1", "a0"]),         # ReLU clamps h to 0 -> exact tie 0.0 vs 0.0 -> picks a0 (0); margin=0
            ({"x": 1}, ["a2"]),                # single legal -> picks a2 (2), excluded from margin/near_ties
            ({"x": 1}, ["unseen"]),            # abstained -> 255
        ]
        res = xs_float.compare(model, samples)
        self.assertEqual(res["rows"], 6)
        self.assertEqual(res["matched"], 5)
        self.assertEqual(res["changed"], 0)
        self.assertEqual(res["abstained"], 1)
        self.assertEqual(res["near_ties"], 3)
        self.assertEqual(res["min_margin"], 0.0)
        expected_hash = sha256(bytes([0, 1, 1, 0, 2, 255])).hexdigest()
        self.assertEqual(res["reference_sha256"], expected_hash)
        self.assertEqual(res["float32_sha256"], expected_hash)

        # Single-legal and abstained-only -> min_margin is None
        res_no_pair = xs_float.compare(model, [({"x": 1}, ["a0"]), ({"x": 1}, ["unseen"])])
        self.assertIsNone(res_no_pair["min_margin"])
        self.assertEqual(res_no_pair["near_ties"], 0)
        self.assertEqual((res_no_pair["matched"], res_no_pair["changed"], res_no_pair["abstained"]), (1, 0, 1))
        self.assertGreater(res_no_pair["max_abs_error"], 0.0)

        # Empty samples -> all zeros, min_margin is None, sha256 of empty bytes
        res_empty = xs_float.compare(model, [])
        empty_hash = sha256(b"").hexdigest()
        self.assertEqual(
            res_empty,
            {
                "rows": 0,
                "matched": 0,
                "changed": 0,
                "abstained": 0,
                "max_abs_error": 0.0,
                "near_ties": 0,
                "min_margin": None,
                "reference_sha256": empty_hash,
                "float32_sha256": empty_hash,
            },
        )

    def test_abstained_row_still_contributes_to_max_abs_error(self):
        big = float(1 << 24)
        model = {
            "schema": student.SCHEMA,
            "topic": "abstain_err",
            "features": ["f0", "f1", "f2"],
            "actions": ["a0"],
            "mean": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "w1": [[1.0, 1.0, 1.0]],
            "b1": [big],
            "w2": [[1.0]],
            "b2": [0.0],
        }
        res = xs_float.compare(model, [({"f0": 1, "f1": 1, "f2": -(1 << 24)}, ["unseen"])])
        self.assertEqual((res["rows"], res["matched"], res["changed"], res["abstained"]), (1, 0, 0, 1))
        self.assertEqual(res["max_abs_error"], 2.0)
        self.assertIsNone(res["min_margin"])
        self.assertEqual(res["reference_sha256"], sha256(bytes([255])).hexdigest())
        self.assertEqual(res["float32_sha256"], sha256(bytes([255])).hexdigest())

    def test_random_models_match_scalar_oracle_and_compiled_predict(self):
        for seed in range(5):
            rng = random.Random(100 + seed)
            n_f = rng.randint(1, 5)
            n_h = rng.randint(1, 6)
            n_a = rng.randint(2, 6)
            model = _random_model(rng, n_f, n_h, n_a)
            if seed % 2 == 0:
                # Force exact ties between first and last action
                model["w2"][-1] = list(model["w2"][0])
                model["b2"][-1] = model["b2"][0]
            frozen = compiled.compile_model(model)
            actions = model["actions"]
            action_idx = {a: i for i, a in enumerate(actions)}

            samples = []
            for row_i in range(40):
                raw_x = {f"f{j}": rng.randint(-30, 30) for j in range(n_f)}
                raw_x["enemy_dist_ct"] = batch_data.SENTINEL if row_i % 5 == 0 else rng.randint(0, 50)
                raw_x["extra_unused"] = rng.randint(-10, 10)
                if row_i % 13 == 0:
                    legal = ["keep"]
                else:
                    legal = rng.sample(actions, rng.randint(1, n_a))
                    if row_i % 7 == 0:
                        legal.insert(0, "unseen_opt")
                samples.append((raw_x, legal))

            got = xs_float.compare(model, samples)

            # Independent scalar oracle verification
            ref_codes = bytearray()
            f32_codes = bytearray()
            matched = changed = abstained = near_ties = 0
            max_err = 0.0
            min_margin = None
            for raw_x, legal in samples:
                feat = batch_data.transformed(model, raw_x, legal)
                ref_scores_map = frozen.scores(feat)
                ref_logits = [ref_scores_map[a] for a in actions]
                f32_logits = _scalar_f32_logits(model, feat)
                for r, f in zip(ref_logits, f32_logits):
                    max_err = max(max_err, abs(r - f))
                known = [a for a in legal if a in action_idx]
                if not known:
                    abstained += 1
                    ref_codes.append(255)
                    f32_codes.append(255)
                    continue
                ref_pick = action_idx[frozen.predict(feat, known)]
                allowed = set(known)
                f32_pick = None
                for i, a in enumerate(actions):
                    if a in allowed and (f32_pick is None or f32_logits[i] > f32_logits[f32_pick]):
                        f32_pick = i
                assert f32_pick is not None
                ref_codes.append(ref_pick)
                f32_codes.append(f32_pick)
                if ref_pick == f32_pick:
                    matched += 1
                else:
                    changed += 1
                if len(known) >= 2:
                    vals = sorted((ref_scores_map[a] for a in known), reverse=True)
                    margin = vals[0] - vals[1]
                    if margin <= 1e-4:
                        near_ties += 1
                    if min_margin is None or margin < min_margin:
                        min_margin = margin

            self.assertEqual(got["rows"], len(samples))
            self.assertEqual(got["matched"], matched)
            self.assertEqual(got["changed"], changed)
            self.assertEqual(got["abstained"], abstained)
            self.assertEqual(got["near_ties"], near_ties)
            self.assertEqual(got["min_margin"], min_margin)
            self.assertEqual(got["max_abs_error"], max_err)
            self.assertEqual(got["reference_sha256"], sha256(ref_codes).hexdigest())
            self.assertEqual(got["float32_sha256"], sha256(f32_codes).hexdigest())

    def test_validates_models_finiteness_shapes_and_illegal_data(self):
        good_x = {"a": 1, "enemy_dist_ct": 2}
        good_samples = [(good_x, ["hold", "raid"])]

        # Malformed models (shape, schema, non-finite float64, scale <= 0)
        bad_models = [
            None,
            [],
            _base_model(schema="wrong"),
            _base_model(scale=[1.0, 0.0, 1.0, 1.0]),
            _base_model(mean=[0.0, math.nan, 0.0, 0.0]),
            _base_model(b2=[0.0, math.inf, 0.0]),
            _base_model(w1=[[1.0, 0.0]]),  # shape mismatch
            _base_model(b1=[0.0]),         # shape mismatch
            _base_model(w2=[[1.0, 0.0]]),  # shape mismatch
            _base_model(features=["label", "enemy_dist_ct", "missing_enemy_dist_ct", "can_raid"]),
        ]
        for bad in bad_models:
            with self.subTest(bad_model=type(bad).__name__):
                with self.assertRaises((TypeError, ValueError)):
                    xs_float.compare(bad, [])

        # Float32 parameter overflow & scale underflow caught even on empty samples
        with self.assertRaises(OverflowError):
            xs_float.compare(_base_model(w1=[[1e40, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), [])
        with self.assertRaises(ValueError):
            xs_float.compare(_base_model(scale=[1e-50, 1.0, 1.0, 1.0]), [])

        # Float32 forward overflows: x, z, hidden (+inf and -inf before ReLU!), logits
        m1 = {
            "schema": student.SCHEMA,
            "topic": "ovf",
            "features": ["x"],
            "actions": ["a0"],
            "mean": [0.0],
            "scale": [1.0],
            "w1": [[1.0]],
            "b1": [0.0],
            "w2": [[1.0]],
            "b2": [0.0],
        }
        with self.assertRaises(OverflowError):
            xs_float.compare(m1, [({"x": 10**39}, ["a0"])])
        with self.assertRaises(OverflowError):
            xs_float.compare(dict(m1, scale=[1e-35]), [({"x": 10**6}, ["a0"])])
        with self.assertRaises(OverflowError):
            xs_float.compare(dict(m1, w1=[[1e25]]), [({"x": 10**20}, ["a0"])])
        # Negative overflow in hidden (-inf) must NOT be silently clamped to 0 by ReLU
        with self.assertRaises(OverflowError):
            xs_float.compare(dict(m1, w1=[[-1e25]]), [({"x": 10**20}, ["a0"])])
        with self.assertRaises(OverflowError):
            xs_float.compare(dict(m1, w2=[[1e25]]), [({"x": 10**20}, ["a0"])])

        # Illegal samples containers
        model = _base_model()
        for bad_samples in (None, 42, "abc", b"abc", bytearray(b"a"), {"x": good_x}):
            with self.subTest(bad_samples=bad_samples):
                with self.assertRaises(TypeError):
                    xs_float.compare(model, bad_samples)

        # Illegal sample rows, labels, x, and legal
        bad_rows = [
            [{"x": good_x, "legal": ["hold"], "label": "hold"}],        # dict row with label
            [(good_x, ["hold"], "hold")],                               # 3-tuple with label
            [(good_x,)],                                                # 1-tuple
            [(dict(good_x, label=0), ["hold"])],                        # reserved key 'label' in x
            [(dict(good_x, topic=0), ["hold"])],                        # reserved key 'topic' in x
            [(dict(good_x, group=0), ["hold"])],                        # reserved key 'group' in x
            [(dict(good_x, legal=0), ["hold"])],                        # reserved key 'legal' in x
            [(None, ["hold"])],                                         # x not dict
            [({1: 0, "a": 1, "enemy_dist_ct": 2}, ["hold"])],           # non-str key in x
            [({"": 0, "a": 1, "enemy_dist_ct": 2}, ["hold"])],          # empty key in x
            [({"a": True, "enemy_dist_ct": 2}, ["hold"])],              # bool in x
            [({"a": 1.0, "enemy_dist_ct": 2}, ["hold"])],               # float in x
            [({"a": 1}, ["hold"])],                                     # missing feature enemy_dist_ct
            [(good_x, None)],                                           # legal not list
            [(good_x, ("hold",))],                                      # legal tuple
            [(good_x, "hold")],                                         # legal str
            [(good_x, [])],                                             # empty legal
            [(good_x, [""])],                                           # empty action name
            [(good_x, [1])],                                            # non-str action name
            [(good_x, ["hold", "hold"])],                               # duplicate legal
            [(good_x, [f"u{i}" for i in range(student.MAX_A + 1)])],    # too many legal entries
        ]
        for bad_row in bad_rows:
            with self.subTest(bad_row=bad_row):
                with self.assertRaises((TypeError, ValueError)):
                    xs_float.compare(model, bad_row)
        # Sanity check that good_samples still succeeds
        self.assertEqual(xs_float.compare(model, good_samples)["rows"], 1)


if __name__ == "__main__":
    unittest.main()
