from copy import deepcopy
import json
import unittest

from training.apprentice import student


def toy():
    # F=3, H=2, A=4: w1 is 2x3 and w2 is 4x2, so a transposed layer cannot pass.
    return {
        "schema": "apprentice.mlp.v1",
        "topic": "scout",
        "features": ["a", "b", "c"],
        "actions": ["hold", "raid", "boom", "wall"],
        "mean": [1, 2.0, 0],
        "scale": [2, 1, 4.0],
        "w1": [[1, 0, 1], [0.5, 1, -1]],
        "b1": [-0.5, -1],
        "w2": [[1, 1], [2, 0.5], [-1, 1], [3, -1]],
        "b2": [0, 1, 0.25, 0],
    }


X = {"a": 5, "b": 2, "c": -8}  # z = [2, 0, -2]
ALL = ["hold", "raid", "boom", "wall"]


class HandComputedTests(unittest.TestCase):
    def test_check_returns_none_and_leaves_model_untouched(self):
        model = toy()
        self.assertIsNone(student.check(model))
        student.predict(model, dict(X), list(ALL))
        self.assertEqual(model, toy())

    def test_non_square_layers_normalisation_and_relu(self):
        # pre = [2-2-0.5, 1+0+2-1] = [-0.5, 2] -> h = [0, 2].
        # Without relu hold would be 1.5 and raid 1.0.
        got = student.scores(toy(), X)
        self.assertEqual(got, {"hold": 2.0, "raid": 2.0, "boom": 2.25, "wall": -2.0})
        self.assertEqual(list(got), ALL)
        self.assertTrue(all(type(v) is float for v in got.values()))

    def test_input_at_mean_gives_output_bias(self):
        # z = 0 -> pre = b1 = [-0.5, -1] -> h = 0 -> logits = b2.
        x = {"a": 1, "b": 2, "c": 0}
        self.assertEqual(student.scores(toy(), x), dict(zip(ALL, [0.0, 1.0, 0.25, 0.0])))
        self.assertEqual(student.predict(toy(), x, ALL), "raid")

    def test_scale_divides_after_centering(self):
        model = toy()
        model["scale"] = [4, 1, 4]  # z = [1, 0, -2] -> pre = [-1.5, 1.5] -> h = [0, 1.5]
        self.assertEqual(student.scores(model, X), {"hold": 1.5, "raid": 1.75, "boom": 1.75, "wall": -1.5})
        self.assertEqual(student.predict(model, X, ["boom", "raid"]), "raid")

    def test_mask_and_tie_break_follow_model_order(self):
        model = toy()
        self.assertEqual(student.predict(model, X, ALL), "boom")
        self.assertEqual(student.predict(model, X, ["wall"]), "wall")
        self.assertEqual(student.predict(model, X, ["raid", "hold"]), "hold")
        self.assertEqual(student.predict(model, X, ["wall", "raid"]), "raid")

    def test_reordered_features_keys_and_actions(self):
        model = toy()
        model["features"] = ["c", "a", "b"]
        model["mean"], model["scale"] = [0, 1, 2.0], [4.0, 2, 1]
        model["w1"] = [[1, 1, 0], [-1, 0.5, 1]]
        order = [1, 0, 3, 2]
        model["actions"] = [ALL[i] for i in order]
        model["w2"] = [toy()["w2"][i] for i in order]
        model["b2"] = [toy()["b2"][i] for i in order]
        x = {"c": -8, "b": 2, "a": 5}
        self.assertEqual(student.scores(model, x), student.scores(toy(), X))
        self.assertEqual(student.predict(model, x, ["hold", "raid"]), "raid")
        self.assertEqual(student.predict(toy(), x, ["raid", "hold"]), "hold")

    def test_json_round_trip_and_size_limits(self):
        model = json.loads(json.dumps(toy()))
        self.assertEqual(student.scores(model, X), student.scores(toy(), X))
        for f, h, a in ((256, 256, 64), (1, 1, 1)):
            big = {
                "schema": "apprentice.mlp.v1", "topic": "t",
                "features": [f"f{i}" for i in range(f)], "actions": [f"a{i}" for i in range(a)],
                "mean": [0] * f, "scale": [1] * f, "w1": [[0.0] * f for _ in range(h)],
                "b1": [0.0] * h, "w2": [[0.0] * h for _ in range(a)], "b2": [0.0] * a,
            }
            self.assertIsNone(student.check(big))
            x = {name: 3 for name in big["features"]}
            self.assertEqual(student.predict(big, x, list(reversed(big["actions"]))), "a0")


class ModelRejectionTests(unittest.TestCase):
    def bad(self, error, pattern, **changes):
        model = toy()
        for key, value in changes.items():
            if value is KeyError:
                del model[key]
            else:
                model[key] = value
        with self.assertRaisesRegex(error, pattern):
            student.check(model)
        with self.assertRaisesRegex(error, pattern):
            student.predict(model, X, ALL)

    def test_structure(self):
        self.assertRaisesRegex(TypeError, "model must be a dict", student.check, list(toy().items()))
        self.bad(ValueError, r"missing \['b2'\]", b2=KeyError)
        self.bad(ValueError, r"unexpected \['batch'\]", batch=8)
        self.bad(ValueError, "schema", schema="apprentice.mlp.v2")
        self.bad(ValueError, "topic", topic="")
        self.bad(ValueError, "topic", topic=7)

    def test_names(self):
        self.bad(ValueError, "features repeats 'a'", features=["a", "b", "a"])
        self.bad(ValueError, r"actions\[1\] must be a non-empty string", actions=["hold", "", "boom", "wall"])
        self.bad(ValueError, r"features\[0\]", features=[1, "b", "c"])
        self.bad(TypeError, "features must be a list", features=("a", "b", "c"))
        self.bad(ValueError, r"must not include row keys \['group'\]", features=["a", "group", "c"])
        self.bad(ValueError, "features needs 1..256", features=[])
        self.bad(ValueError, "actions needs 1..64", actions=[f"x{i}" for i in range(65)])
        self.bad(ValueError, "features needs 1..256", features=[f"f{i}" for i in range(257)])

    def test_dimensions(self):
        self.bad(ValueError, "mean has length 2, expected 3", mean=[0, 0])
        self.bad(ValueError, r"w1\[1\] has length 2, expected 3", w1=[[1, 0, 1], [0.5, 1]])
        self.bad(ValueError, "b1 has length 3, expected 2", b1=[0, 0, 0])
        self.bad(ValueError, "w2 has 5 rows, expected 4", w2=toy()["w2"] + [[0, 0]])
        self.bad(ValueError, r"w2 has 2 rows", w2=[[1, 2, -1, 3], [1, 0.5, 1, -1]])  # transposed
        self.bad(ValueError, "b2 has length 5", b2=[0, 1, 0.25, 0, 0])  # padded action slot
        self.bad(ValueError, "w1 needs 1..256 rows, got 0", w1=[])
        self.bad(ValueError, "w1 needs 1..256 rows, got 257", w1=[[0, 0, 0]] * 257)
        self.bad(TypeError, r"w1\[0\] must be a list", w1=[(1, 0, 1), [0.5, 1, -1]])

    def test_numbers(self):
        self.bad(TypeError, r"w1\[0\]\[1\] must be int or float, got bool", w1=[[1, True, 1], [0.5, 1, -1]])
        self.bad(TypeError, r"b2\[0\] must be int or float, got str", b2=["0", 1, 0.25, 0])
        self.bad(ValueError, r"b2\[3\] must be a finite number", b2=[0, 1, 0.25, float("nan")])
        self.bad(ValueError, r"mean\[0\] must be a finite number", mean=[float("inf"), 2, 0])
        self.bad(ValueError, r"b1\[0\] must be a finite number", b1=[10 ** 400, 0])
        self.bad(ValueError, r"scale\[1\] must be positive", scale=[2, 0, 4])
        self.bad(ValueError, r"scale\[2\] must be positive", scale=[2, 1, -4])


class InputRejectionTests(unittest.TestCase):
    def bad_x(self, error, pattern, x):
        with self.assertRaisesRegex(error, pattern):
            student.scores(toy(), x)

    def test_feature_keys_are_exact(self):
        self.bad_x(ValueError, r"missing \['c'\]", {"a": 5, "b": 2})
        self.bad_x(ValueError, r"unexpected \['seed'\]", dict(X, seed=3))
        self.bad_x(TypeError, "x key 0 must be a string", {**X, 0: 1})
        self.bad_x(TypeError, "x must be a dict", [5, 2, -8])

    def test_feature_values_are_plain_ints(self):
        self.bad_x(TypeError, r"x\['a'\] must be a plain int, got bool", dict(X, a=True))
        self.bad_x(TypeError, r"x\['b'\] must be a plain int, got float", dict(X, b=2.0))
        self.bad_x(TypeError, "got NoneType", dict(X, c=None))
        self.bad_x(ValueError, r"x\['a'\] must be a finite number", dict(X, a=10 ** 400))

    def test_legal_mask(self):
        cases = [
            (ValueError, "legal needs 1..64", []),
            (ValueError, "legal repeats 'raid'", ["raid", "raid"]),
            (ValueError, r"legal actions not in model: \['scout'\]", ["raid", "scout"]),
            (ValueError, r"legal\[0\] must be a non-empty string", [None]),
            (TypeError, "legal must be a list", ("raid",)),
            (TypeError, "legal must be a list", "raid"),
        ]
        for error, pattern, legal in cases:
            with self.subTest(legal=legal), self.assertRaisesRegex(error, pattern):
                student.predict(toy(), X, legal)

    def test_overflow_is_reported_not_returned(self):
        model = toy()
        model["scale"] = [1e-308, 1, 4]  # z0 = 4 / 1e-308 -> inf
        with self.assertRaisesRegex(OverflowError, r"overflow in z\[0\]"):
            student.scores(model, X)
        model = toy()
        model["w2"][2] = [0, 1e308]
        with self.assertRaisesRegex(OverflowError, r"overflow in logits\[2\]"):
            student.scores(model, X)
        model = toy()
        model["w1"][1] = [1e308, 1e308, 0]
        model["mean"] = [-1e308, 0, 0]
        model["scale"] = [1, 1, 1]
        with self.assertRaisesRegex(OverflowError, r"overflow in hidden\[1\]"):
            student.scores(model, X)

    def test_large_finite_logits_pass_but_sums_past_max_raise(self):
        model = toy()
        model["w1"] = [[0, 0, 0], [0, 0, 0]]
        model["w2"][0] = [1e308, 1e308]
        model["b2"] = [0, 0, 0, 0]
        model["b1"] = [1, 0]  # h = [1, 0]
        self.assertEqual(student.scores(model, X)["hold"], 1e308)
        model["b1"] = [1, 1]  # h = [1, 1] -> 2e308
        with self.assertRaisesRegex(OverflowError, r"overflow in logits\[0\]"):
            student.scores(model, X)


if __name__ == "__main__":
    unittest.main()
