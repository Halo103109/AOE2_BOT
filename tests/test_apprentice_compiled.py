from copy import deepcopy
import random
import unittest
from unittest import mock

from training.apprentice import compiled, student

ALL, X = ["hold", "raid", "boom", "wall"], {"a": 5, "b": 2, "c": -8}


def toy():  # same hand-checked model as tests/test_apprentice_student.py
    return {"schema": student.SCHEMA, "topic": "scout", "features": ["a", "b", "c"], "actions": list(ALL),
            "mean": [1, 2.0, 0], "scale": [2, 1, 4.0], "w1": [[1, 0, 1], [0.5, 1, -1]], "b1": [-0.5, -1],
            "w2": [[1, 1], [2, 0.5], [-1, 1], [3, -1]], "b2": [0, 1, 0.25, 0]}


def outcome(fn, *args):
    try:
        out = fn(*args)
        return "ok", out, list(out) if isinstance(out, dict) else None
    except Exception as exc:  # compare type and message exactly
        return type(exc), str(exc)


def random_model(rng, f, h, a):
    vec = lambda n, lo, hi: [rng.choice([rng.randint(lo, hi), rng.uniform(lo, hi)]) for _ in range(n)]
    return {"schema": student.SCHEMA, "topic": "t", "features": [f"f{i}" for i in range(f)],
            "actions": [f"a{i}" for i in range(a)], "mean": vec(f, -3, 3), "scale": vec(f, 1, 4),
            "w1": [vec(f, -2, 2) for _ in range(h)], "b1": vec(h, -1, 1),
            "w2": [vec(h, -2, 2) for _ in range(a)], "b2": vec(a, -1, 1)}


class CompiledTests(unittest.TestCase):
    def assertSame(self, model, fast, x, legal):
        self.assertEqual(outcome(fast.scores, x), outcome(student.scores, model, x))
        self.assertEqual(outcome(fast.predict, x, legal), outcome(student.predict, model, x, legal))

    def test_hand_model_scores_and_tie_order(self):
        fast = compiled.compile_model(toy())
        self.assertEqual(list(fast.scores(X).items()),
                         [("hold", 2.0), ("raid", 2.0), ("boom", 2.25), ("wall", -2.0)])
        self.assertEqual(fast.predict(X, ["raid", "hold"]), "hold")  # exact tie -> model order
        self.assertEqual(fast.predict(X, ["wall", "raid"]), "raid")
        self.assertEqual(fast.predict(X, ALL), "boom")

    def test_random_models_match_student_bit_for_bit(self):
        for seed in range(6):
            rng = random.Random(seed)
            model = random_model(rng, rng.randint(1, 6), rng.randint(1, 5), rng.randint(1, 6))
            if seed % 2:  # duplicate rows force exact ties
                model["w2"][-1], model["b2"][-1] = list(model["w2"][0]), model["b2"][0]
            fast = compiled.compile_model(model)
            for _ in range(60):
                x = {k: rng.randint(-50, 50) for k in model["features"]}
                legal = rng.sample(model["actions"], rng.randint(1, len(model["actions"])))
                self.assertSame(model, fast, x, legal)
                got, want = fast.scores(x), student.scores(model, x)
                self.assertEqual([v.hex() for v in got.values()], [v.hex() for v in want.values()])

    def test_source_mutation_after_compile_has_no_effect(self):
        model, original = toy(), toy()
        fast = compiled.compile_model(model)
        model["features"][0] = "zz"
        model["actions"].reverse()
        model["mean"][0] = 99
        model["w1"][0][0] = -7.5
        model["w2"].append([0, 0])
        model["b2"] = [9, 9, 9, 9]
        del model["scale"]
        for legal in (ALL, ["raid", "hold"], ["wall"]):
            self.assertSame(original, fast, dict(X), list(legal))
        with self.assertRaises(AttributeError):
            fast._w1 = ()
        with self.assertRaises(AttributeError):
            del fast._b2
        with self.assertRaises(TypeError):
            fast._w1[0][0] = 1.0  # stored rows are tuples

    def test_reuse_across_games_and_caller_mutation(self):
        model = toy()
        fast = compiled.compile_model(model)
        rng = random.Random(7)
        for game in range(5):
            for _ in range(20):
                x = {k: rng.randint(-20, 20) for k in ("c", "a", "b")}
                legal = rng.sample(ALL, rng.randint(1, 4))
                table = fast.scores(x)
                table["hold"] = 1e9  # caller edits its own result only
                legal_copy = list(legal)
                self.assertSame(model, fast, x, legal)
                self.assertEqual(legal, legal_copy)
        self.assertEqual(model, toy())

    def test_invalid_inputs_raise_like_student(self):
        model, fast = toy(), compiled.compile_model(toy())
        bad_x = [None, [], {1: 2, "a": 1, "b": 2, "c": 3}, {"a": 1, "b": 2},
                 dict(X, d=0), dict(X, a=True), dict(X, a=1.0), dict(X, a=10 ** 400)]
        for x in bad_x:
            with self.subTest(x=x):
                self.assertNotEqual(outcome(fast.scores, x)[0], "ok")
                self.assertSame(model, fast, x, ALL)
        bad_legal = [None, (), [], ["hold", "hold"], ["hold", ""], ["hold", 3], ["nope"],
                     ["hold"] * 65, "hold"]
        for legal in bad_legal:
            with self.subTest(legal=legal):
                self.assertNotEqual(outcome(fast.predict, X, legal)[0], "ok")
                self.assertSame(model, fast, X, legal)
        self.assertSame(model, fast, {"a": 1}, ["nope"])  # x is checked before legal

    def test_invalid_models_and_overflow_match_student(self):
        cases = [[], dict(toy(), schema="v0"), dict(toy(), scale=[1, 0, 1]),
                 dict(toy(), w1=[[1, 0, 1]] * 3), dict(toy(), extra=1)]
        for model in cases:
            self.assertEqual(outcome(compiled.compile_model, model)[:2], outcome(student.check, model))
        for edit in ({"scale": [1e-308, 1, 4]}, {"w2": [[1, 1], [2, 0.5], [0, 1e308], [3, -1]]},
                     {"w1": [[1, 0, 1], [1e308, 1e308, 0]], "mean": [-1e308, 0, 0], "scale": [1, 1, 1]}):
            model = dict(toy(), **edit)
            fast = compiled.compile_model(model)
            self.assertEqual(outcome(fast.scores, X)[0], OverflowError)
            self.assertSame(model, fast, X, ALL)

    def test_parse_runs_exactly_once(self):
        with mock.patch.object(student, "_parse", wraps=student._parse) as parse:
            fast = compiled.compile_model(deepcopy(toy()))
            for i in range(200):
                fast.predict({"a": i, "b": -i, "c": i % 7}, ALL)
                fast.scores(X)
            self.assertEqual(parse.call_count, 1)
            student.scores(toy(), X)  # control: the reference path parses per call
            self.assertEqual(parse.call_count, 2)


if __name__ == "__main__":
    unittest.main()
