from pathlib import Path
import random
import re
import struct
import unittest
from unittest import mock

from tools import xs_mlp, xs_readback
from tools.xs_readback import decode
from training.apprentice import student


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def toy():
    return {
        "schema": "apprentice.mlp.v1", "topic": "t", "features": ["a", "b", "c"],
        "actions": ["hold", "raid", "boom", "wall"], "mean": [1, 0, -3.25], "scale": [2, 0.1, 4.0],
        "w1": [[1, 0, -1e-7], [0.5, 1 / 3, -1]], "b1": [-0.5, 0],
        "w2": [[1, 0], [2, -0.5], [-1, 1e30], [3, -1]], "b2": [0, 1, -0.25, 123456789],
    }


def expected(model):
    _, _, mean, scale, w1, b1, w2, b2 = student._parse(model)
    vec = lambda v: [f32(x) for x in v]
    return {"mean": vec(mean), "scale": vec(scale), "w1": [vec(r) for r in w1], "b1": vec(b1),
            "w2": [vec(r) for r in w2], "b2": vec(b2)}


class DecodeTests(unittest.TestCase):
    def test_constants_match_generator_and_student(self):
        self.assertEqual((xs_readback.FEATURE, xs_readback.LEGAL, xs_readback.OUT),
                         (xs_mlp.FEATURE, xs_mlp.LEGAL, xs_mlp.OUT))
        self.assertEqual((xs_readback.MAX_F, xs_readback.MAX_H, xs_readback.MAX_A),
                         (student.MAX_F, student.MAX_H, student.MAX_A))

    def test_round_trip_toy_and_crlf(self):
        src = xs_mlp.render(toy())
        got = decode(src)
        self.assertEqual(list(got), ["mean", "scale", "w1", "b1", "w2", "b2"])
        self.assertEqual(got, expected(toy()))
        self.assertTrue(all(type(x) is float for v in got.values() for r in v
                            for x in (r if type(r) is list else [r])))
        self.assertEqual(got["w1"][0][2], f32(-1e-7))  # negative weight survives
        self.assertEqual(got["mean"][2], -3.25)  # negative mean is written as "z + 3.25"
        self.assertEqual(decode(src.replace("\n", "\r\n")), got)

    def test_weight_signs_follow_operators(self):
        src = xs_mlp.render(toy())
        flips = ((("a = a + 1.0 * z", "a = a - 1.0 * z"), lambda w: w["w1"][0].__setitem__(0, -1.0)),
                 (("s3 = s3 - h * 1.0", "s3 = s3 + h * 1.0"), lambda w: w["w2"][3].__setitem__(1, 1.0)),
                 (("float a = -0.5", "float a = 0.5"), lambda w: w["b1"].__setitem__(0, 0.5)),
                 (("float s2 = -0.25", "float s2 = 0.25"), lambda w: w["b2"].__setitem__(2, 0.25)))
        for (old, new), change in flips:
            want = expected(toy())
            change(want)
            self.assertEqual(decode(src.replace(old, new, 1)), want, old)
        want = expected(toy())
        want["mean"][0] = -1.0  # a mean flip must be applied in every hidden unit
        self.assertEqual(src.count("(z - 1.0)"), 2)
        self.assertEqual(decode(src.replace("(z - 1.0)", "(z + 1.0)")), want)
        with self.assertRaises(ValueError):
            decode(src.replace("(z - 1.0)", "(z + 1.0)", 1))

    def test_random_round_trip(self):
        rng = random.Random(13)
        pick = lambda: rng.choice((0.0, 1.0, -2.0, rng.gauss(0, 1), rng.uniform(-1e6, 1e6),
                                   rng.uniform(-1e-30, 1e-30), 1e-45, -3.4e38))
        for _ in range(25):
            f, h, a = rng.randint(1, 5), rng.randint(1, 4), rng.randint(1, 5)
            m = {"schema": "apprentice.mlp.v1", "topic": "t", "features": [f"f{i}" for i in range(f)],
                 "actions": [f"a{i}" for i in range(a)], "mean": [pick() for _ in range(f)],
                 "scale": [abs(pick()) or 0.5 for _ in range(f)],
                 "w1": [[pick() for _ in range(f)] for _ in range(h)], "b1": [pick() for _ in range(h)],
                 "w2": [[pick() for _ in range(h)] for _ in range(a)], "b2": [pick() for _ in range(a)]}
            self.assertEqual(decode(xs_mlp.render(m)), expected(m))

    def test_size_limits(self):
        src = xs_mlp.render(toy())  # 3 features, 2 hidden, 4 actions
        for name, value in (("MAX_F", 2), ("MAX_H", 1), ("MAX_A", 3)):
            with mock.patch.object(xs_readback, name, value), self.assertRaises(ValueError, msg=name):
                decode(src)
        with mock.patch.multiple(xs_readback, MAX_F=3, MAX_H=2, MAX_A=4):
            self.assertEqual(decode(src), expected(toy()))

    def test_rejects_tampering(self):
        src = xs_mlp.render(toy())
        last = src.rindex("z = (z - 1.0) / 2.0;")
        cases = [
            ("// apprentice", "// Apprentice"), ("float abH1() {", "float abH2() {"),
            ("h = abH1();", "h = abH0();"), ("xsGetGoal(12301);", "xsGetGoal(12302);"),
            ("xsGetGoal(12601)", "xsGetGoal(12602)"), ("xsSetGoal(12700, best)", "xsSetGoal(12701, best)"),
            ("a < 0.0", "a > 0.0"), ("        a = 0.0;", "        a = 0.1;"), ("return(a)", "return(z)"),
            ("s1 > top", "s1 >= top"), ("best < 0", "best <= 0"), ("int best = -1;", "int best = 0;"),
            ("top = s2;", "top = s3;"), ("best = 3;", "best = 2;"), ("s0 = s0 + h", "s0 = s1 + h"),
            ("z - 0.0", "z + 0.0"), ("a + 0.0 * z", "a - 0.0 * z"), ("float s0 = 0.0", "float s0 = -0.0"),
            ("/ 2.0", "/ 0.0"), ("/ 2.0", "/ 2.00"), ("/ 2.0", "/ 2"), ("/ 2.0", "/ 2e0"), ("/ 2.0", "/ +2.0"),
            ("/ 2.0", "/ 02.0"), ("/ 2.0", "/ 1_0.0"), ("/ 2.0", "/ 1.99999999"), ("/ 2.0", "/ " + "9" * 40 + ".0"),
            ("float s0 = 0.0", "float s0 = 0.00000000000000000000000000000000000000000000001"),
            ("    float z = 0.0;", "\tfloat z = 0.0;"), ("    float top", "  float top"),
            ("    xsSetGoal", "    xsSetGoal(12700, 0);\n    xsSetGoal"),
            ("    h = abH1();\n", "    h = abH1();\n    h = abH1();\n"),
            ("void abPredict", "float abX() {\n}\n\nvoid abPredict"), ("}\n", "} \n"), ("hold", "höld"),
        ]
        lines = src.split("\n")
        i, j = lines.index("    h = abH0();") + 1, lines.index("    h = abH0();") + 2
        swapped = lines[:]
        swapped[i], swapped[j] = lines[j], lines[i]
        variants = [src.replace(old, new, 1) for old, new in cases if old in src]
        self.assertEqual(len(variants), len(cases) - 1)  # only "hold" is absent from the source
        variants += [src[:last] + "z = (z - 1.5) / 2.0;" + src[last + 20:],  # normalization differs
                     "\n".join(swapped), src + "\n", src + "xsSetGoal(12700, 0);", src[:-1],
                     src.replace("\n", "\r\n", 1), src.replace("\n", "\r"), "", src.split("void")[0]]
        for n, bad in enumerate(variants):
            self.assertNotEqual(bad, src)
            with self.assertRaises(ValueError, msg=f"variant {n}"):
                decode(bad)
        for bad in (src.encode(), None, ["x"]):
            with self.assertRaises(ValueError):
                decode(bad)

    def test_no_dynamic_execution_in_reader(self):
        text = Path(xs_readback.__file__).read_text(encoding="utf-8")
        imports = re.findall(r"^(?:from|import) .*$", text, re.M)
        self.assertEqual(imports, ["from decimal import Decimal", "import math", "import re", "import struct"])
        self.assertIsNone(re.search(r"\b(exec|eval|compile|__import__|getattr|globals|open)\(", text))
        self.assertLessEqual(len(text.splitlines()), 150)


if __name__ == "__main__":
    unittest.main()
