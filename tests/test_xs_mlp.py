from copy import deepcopy
import random
import re
import struct
import unittest

from tools import xs_mlp
from training.apprentice import student


def toy():
    return {
        "schema": "apprentice.mlp.v1", "topic": "Secret Topic", "features": ["a", "b", "c"],
        "actions": ["hold", "raid", "boom", "wall"], "mean": [1, 2.0, -3], "scale": [2, 1, 4.0],
        "w1": [[1, 0, 1], [0.5, 1, -1]], "b1": [-0.5, -1],
        "w2": [[1, 1], [2, 0.5], [-1, 1], [3, -1]], "b2": [0, 1, 0.25, 0],
    }


def run(source, x, legal):
    """Translate the regular XS output to Python and run abPredict with stub goals."""
    py, depth = [], 0
    for line in source.split("\n"):
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        if s == "}":
            depth -= 1
            continue
        head = re.fullmatch(r"(?:float|void) (\w+)\(\) \{", s) or re.fullmatch(r"if \((.*)\) \{", s)
        if head:
            py.append("    " * depth + (f"def {head[1]}():" if s[0] in "fv" else f"if {head[1]}:"))
            depth += 1
            continue
        s = re.sub(r"^(?:float|int) ", "", s.rstrip(";"))
        py.append("    " * depth + s.replace("return(a)", "return a"))
    goals = {xs_mlp.FEATURE + i: v for i, v in enumerate(x)}
    goals.update({xs_mlp.LEGAL + j: int(j in legal) for j in range(64)})
    env = {"xsGetGoal": goals.__getitem__, "xsSetGoal": goals.__setitem__}
    exec("\n".join(py), env)
    env["abPredict"]()
    return goals[xs_mlp.OUT]


class RenderTests(unittest.TestCase):
    def test_matches_student_and_masks(self):
        model = toy()
        src = xs_mlp.render(model)
        acts = model["actions"]
        for x in ([5, 2, -8], [0, 0, 0], [-7, 9, 3], [2, -4, 11]):
            for legal in (range(4), [0, 2], [3], [1, 2]):
                want = student.predict(model, dict(zip("abc", x)), [acts[j] for j in legal])
                self.assertEqual(run(src, x, set(legal)), acts.index(want), (x, legal))
            self.assertEqual(run(src, x, set()), -1)
        self.assertEqual(model, toy())

    def test_tie_keeps_earliest_and_relu_applies(self):
        model = toy()
        model["w2"] = [[0, 1], [0, 1], [0, 1], [0, 1]]
        model["b2"] = [0, 0, 0, 0]
        self.assertEqual(run(xs_mlp.render(model), [5, 2, -8], {1, 2, 3}), 1)
        model["w1"], model["b1"] = [[1, 0, 0], [-1, 0, 0]], [0, 0]
        model["w2"] = [[1, 0], [0, 1], [0, 0], [0, 0]]
        self.assertEqual(run(xs_mlp.render(model), [9, 0, 0], {0, 1}), 0)  # h1 clipped to 0
        self.assertEqual(run(xs_mlp.render(model), [-9, 0, 0], {0, 1}), 1)

    def test_random_networks_agree(self):
        rng = random.Random(7)
        for _ in range(20):
            f, h, a = rng.randint(1, 6), rng.randint(1, 5), rng.randint(1, 6)
            q = lambda: rng.randint(-16, 16) / 8  # exact in float32, so float64 replay is exact
            m = {"schema": "apprentice.mlp.v1", "topic": "t", "features": [f"f{i}" for i in range(f)],
                 "actions": [f"a{i}" for i in range(a)], "mean": [q() for _ in range(f)],
                 "scale": [rng.randint(1, 8) / 4 for _ in range(f)],
                 "w1": [[q() for _ in range(f)] for _ in range(h)], "b1": [q() for _ in range(h)],
                 "w2": [[q() for _ in range(h)] for _ in range(a)], "b2": [q() for _ in range(a)]}
            src = xs_mlp.render(m)
            x = [rng.randint(-20, 20) for _ in range(f)]
            legal = {j for j in range(a) if rng.random() < 0.7}
            want = student.predict(m, dict(zip(m["features"], x)), [m["actions"][j] for j in sorted(legal)]) \
                if legal else None
            self.assertEqual(run(src, x, legal), m["actions"].index(want) if want else -1)

    def test_text_shape(self):
        model = toy()
        model["w1"][1][0] = 1e-7
        model["mean"][0] = 123456789.0
        src = xs_mlp.render(model)
        self.assertTrue(src.isascii() and "\r" not in src and src.endswith("}\n"))
        self.assertNotIn("Secret", src)
        self.assertNotIn("hold", src)
        self.assertTrue(all(len(line) < 200 for line in src.split("\n")))
        self.assertNotRegex(src, r"[eE][+-]?\d|&&|\|\||else|\[|\bbool\b|- -|\+ -")
        self.assertEqual(src.count("float abH"), 2)
        self.assertEqual(src.count("h = abH"), 2)
        self.assertIn("1.0 * z", src)  # zero and unit weights are never skipped
        self.assertIn("0.0 * z", src)
        self.assertIn("0.0000001 * z", src)
        self.assertIn("s2 = s2 - h * 1.0;", src)
        self.assertLess(src.index("float abH1()"), src.index("void abPredict()"))
        names = set(re.findall(r"\b(?:float|int|void) (\w+)", src))
        self.assertTrue(all(re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", n) for n in names))

    def test_literals_restore_float32(self):
        for v in (0.1, -1e-7, 3.4e38, 1.17549435e-38, 123456789.0, 2.0, -0.0, 1 / 3):
            lit = xs_mlp._lit(v)
            self.assertRegex(lit, r"^-?\d+\.\d+$")
            f32 = struct.unpack("<f", struct.pack("<f", v))[0]
            self.assertEqual(struct.unpack("<f", struct.pack("<f", float(lit)))[0], f32)
        self.assertEqual(xs_mlp._lit(0.1), "0.1")
        self.assertEqual(xs_mlp._lit(-2), "-2.0")

    def test_rejects(self):
        for path, value in ((("w1", 0, 0), float("nan")), (("b2", 1), float("inf")),
                            (("w2", 0, 0), 1e39), (("mean", 0), 1e-50), (("scale", 0), 1e-46),
                            (("b1", 0), True)):
            model = deepcopy(toy())
            target = model
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises((TypeError, ValueError), msg=path):
                xs_mlp.render(model)
        with self.assertRaises(ValueError):
            xs_mlp.render({**toy(), "extra": 1})


if __name__ == "__main__":
    unittest.main()
