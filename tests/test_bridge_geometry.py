"""Offline checks for the XS/C++17 geometry kernel; nothing external is compiled or run.

The rendered text is translated by a strict line grammar into Python and compared
with ``_sep``/``_seg_sep`` lifted verbatim from the tracked ``local_view.py``.
"""
import ast
import math
import random
import re
import unittest
from collections import namedtuple
from pathlib import Path

from tools import bridge_geometry

ROOT = Path(__file__).resolve().parents[1]
Spec = namedtuple("Spec", "footprint radius")
NAME = r"[A-Za-z_]\w*"
LIT = r"-?\d+\.\d+|-?\d+"
TYPE = r"int|float|bool"
FUNC = re.compile(rf"({TYPE}) ({NAME})\((.*)\) \{{")
PARAM = re.compile(rf"({TYPE}) ({NAME}) = ({LIT})")
DECL = re.compile(rf"({TYPE}) ({NAME}) = ({LIT});")
ASSIGN = re.compile(rf"({NAME}) = (.+);")
IF = re.compile(r"if \((.+)\) \{")
RETURN = re.compile(r"return \((.+)\);")
TOKEN = re.compile(rf"\s*({NAME}|\d+\.\d+|\d+|==|!=|<=|>=|[-+*/(),<>])")
BUILTINS = {"sqrt": "_sqrt", "floor": "_floor", "xsCeilToInt": "_ceil"}


def tokens(expr):
    pos, out = 0, []
    while pos < len(expr):
        m = TOKEN.match(expr, pos)
        if not m:
            raise ValueError(f"bad token in {expr!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


def transpile(src):
    """Translate the restricted subset; raise on anything outside it."""
    out, types, funcs, depth, ret = [], {}, [], 0, None

    def expr(text):
        parts = []
        for tok in tokens(text):
            if re.fullmatch(NAME, tok):
                if tok in BUILTINS:
                    tok = BUILTINS[tok]
                elif tok not in types and tok not in funcs:
                    raise ValueError(f"undeclared or forward name {tok}")
            parts.append(tok)
        return " ".join(parts)

    def conv(kind, text):
        return f"_int({text})" if kind == "int" else f"_float({text})"

    for line in src.split("\n"):
        s, pad = line.strip(), "    " * depth
        if not s or s.startswith("//"):
            continue
        if depth == 0:
            m = FUNC.fullmatch(s)
            if not m or not m.group(2).startswith("ab"):
                raise ValueError(f"bad function header {s!r}")
            ret, name = m.group(1), m.group(2)
            params = [PARAM.fullmatch(p) for p in m.group(3).split(", ")]
            if not all(params):
                raise ValueError(f"untyped or defaultless parameter in {s!r}")
            types = {p.group(2): p.group(1) for p in params}
            out.append(f"def {name}(" + ", ".join(f"{p.group(2)}={p.group(3)}" for p in params) + "):")
            funcs.append(name)
            depth = 1
        elif s == "}":
            depth -= 1
        elif m := DECL.fullmatch(s):
            if m.group(2) in types or m.group(2) in funcs or m.group(2) in BUILTINS:
                raise ValueError(f"redeclared {m.group(2)}")
            types[m.group(2)] = m.group(1)
            out.append(f"{pad}{m.group(2)} = {conv(m.group(1), m.group(3))}")
        elif m := IF.fullmatch(s):
            out.append(f"{pad}if {expr(m.group(1))}:")
            depth += 1
        elif m := RETURN.fullmatch(s):
            out.append(f"{pad}return {conv(ret, expr(m.group(1)))}")
        elif (m := ASSIGN.fullmatch(s)) and m.group(1) in types:
            out.append(f"{pad}{m.group(1)} = {conv(types[m.group(1)], expr(m.group(2)))}")
        else:
            raise ValueError(f"outside the subset: {s!r}")
    if depth:
        raise ValueError("unbalanced braces")
    env = {"__builtins__": {}, "_ceil": math.ceil, "_sqrt": math.sqrt, "_floor": lambda v: float(math.floor(v)),
           "_float": float, "_int": lambda v: int(math.trunc(v))}
    exec("\n".join(out), env)  # in-process translation of our own text, no subprocess
    return env, funcs


def reference():
    """Lift _sep/_seg_sep from local_view.py without importing the sim package."""
    path = ROOT / "training" / "apprentice" / "local_view.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_sep", "_seg_sep")]
    env = {"__builtins__": {}, "float": float, "abs": abs, "min": min, "max": max, "hypot": math.hypot, "Point": tuple, "Spec": Spec}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), env)
    return env["_sep"], env["_seg_sep"]


KERNEL, DEFINED = transpile(bridge_geometry.render())
GAP, SEGMENT, ROUND = KERNEL["abGap"], KERNEL["abSegment"], KERNEL["abRound"]
SEP, SEG_SEP = reference()


def brute(ax, ay, bx, by, cx, cy, w, r, n=4000):
    """Dense sampling plus golden-section search on the convex gap profile."""
    f = lambda t: GAP(ax + t * (bx - ax) - cx, ay + t * (by - ay) - cy, w, r)
    lo, hi = 0.0, 1.0
    for _ in range(200):
        m1, m2 = lo + (hi - lo) * 0.382, hi - (hi - lo) * 0.382
        lo, hi = (lo, m2) if f(m1) <= f(m2) else (m1, hi)
    return min(f(i / n) for i in range(n + 1)), f((lo + hi) / 2)


class SourceTests(unittest.TestCase):
    def test_text_form_and_subset(self):
        src = bridge_geometry.render()
        self.assertEqual(src, bridge_geometry.render())
        self.assertTrue(src.isascii())
        self.assertNotIn("\r", src)
        self.assertNotIn("\t", src)
        self.assertTrue(src.endswith("}\n") and not src.endswith("\n\n"))
        self.assertEqual(DEFINED, ["abGap", "abSegTry", "abSegment", "abRound"])
        self.assertTrue(set(bridge_geometry.FUNCTIONS) <= set(DEFINED))
        code = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("//"))
        for banned in ("?", "[", "#", "static", "const", "Goal", "rule ", "extern",
                       "(int)", "(float)", "&&", "||", "++", "--", "+=", "-=", "else"):
            self.assertNotIn(banned, code, banned)
        calls = set(re.findall(r"([A-Za-z_]\w*)\(", code)) - {"if", "return"}
        self.assertEqual(calls - set(DEFINED), {"sqrt", "floor", "xsCeilToInt"})

    def test_signatures(self):
        src = bridge_geometry.render()
        self.assertIn("float abGap(float dx = 0.0, float dy = 0.0, float halfSide = 0.0, "
                      "float radii = 0.0) {", src)
        self.assertIn("float abSegment(float ax = 0.0, float ay = 0.0, float bx = 0.0, "
                      "float by = 0.0, float cx = 0.0, float cy = 0.0, float halfSide = 0.0, "
                      "float radii = 0.0) {", src)
        self.assertIn("int abRound(float v = 0.0) {", src)

    def test_translator_rejects_outside_subset(self):
        for bad in ("float abX(float a) {\n}\n", "float x(float a = 0.0) {\n}\n",
                    "float abX(float a = 0.0) {\n    float b = a;\n}\n",
                    "float abX(float a = 0.0) {\n    return (a > 0.0 ? a : 0.0);\n}\n",
                    "float abX(float a = 0.0) {\n    return (abY(a));\n}\n"):
            with self.assertRaises(ValueError):
                transpile(bad)


class RoundTests(unittest.TestCase):
    def test_ties_to_even_both_signs(self):
        cases = {0.0: 0, 0.5: 0, 1.5: 2, 2.5: 2, 3.5: 4, -0.5: 0, -1.5: -2, -2.5: -2,
                 -3.5: -4, 2.4999: 2, 2.5001: 3, -2.4999: -2, -2.5001: -3, -0.2: 0,
                 -0.7: -1, 7.0: 7, -7.0: -7, 1000000.5: 1000000, -1000001.5: -1000002}
        for v, want in cases.items():
            self.assertEqual(ROUND(v), want, v)
            self.assertIs(type(ROUND(v)), int)

    def test_matches_python_round_on_quarter_grid(self):
        for k in range(-400, 401):
            self.assertEqual(ROUND(k / 4), round(k / 4), k)
        self.assertEqual(ROUND(), 0)


class GapTests(unittest.TestCase):
    def test_numeric_cases(self):
        cases = [((0, 0, 0, 0), 0.0), ((300, 0, 100, 0), 200.0), ((-300, 0, 100, 0), 200.0),
                 ((300, 400, 0, 0), 500.0), ((-300, -400, 0, 50), 450.0),
                 ((250, -250, 100, 0), math.hypot(150, 150)), ((120, 30, 100, 0), 20.0),
                 ((50, 50, 100, 25), 0.0), ((300, 0, 100, 250), 0.0)]
        for args, want in cases:
            self.assertAlmostEqual(GAP(*args), want, places=9, msg=args)

    def test_negative_size_and_radius_clamped(self):
        self.assertAlmostEqual(GAP(300, 0, -50, -20), 300.0)
        self.assertAlmostEqual(SEGMENT(0, 300, 0, 300, 0, 0, -50, -20), 300.0)

    def test_matches_local_view_sep_in_hundredths(self):
        rng = random.Random(63)
        for _ in range(3000):
            sa = Spec(rng.choice((0, 0, 1, 2)), rng.choice((0.0, 0.2, 0.35, 0.6)))
            sb = Spec(rng.choice((0, 1, 2, 3, 4)), rng.choice((0.0, 0.3, 0.5)))
            a = (rng.uniform(-10, 10), rng.uniform(-10, 10))
            b = (rng.uniform(-10, 10), rng.uniform(-10, 10))
            half = (sa.footprint + sb.footprint) / 2
            radii = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
            got = GAP(100 * (a[0] - b[0]), 100 * (a[1] - b[1]), 100 * half, 100 * radii)
            self.assertAlmostEqual(got, 100 * SEP(a, b, sa, sb), places=7)


class SegmentTests(unittest.TestCase):
    def test_numeric_cases(self):
        corner = math.hypot(50, 50)
        cases = [((-500, 300, 500, 300, 0, 0, 100, 0), 200.0),
                 ((300, 0, 0, 300, 0, 0, 100, 0), corner),
                 ((300, 0, 0, 300, 0, 0, 100, 20), corner - 20),
                 ((-500, 0, 500, 0, 0, 0, 100, 0), 0.0),
                 ((0, 300, 0, 300, 0, 0, 100, 0), 200.0),  # point segment
                 ((-500, 300, 500, 300, 0, 0, 0, 0), 300.0),  # square shrinks to a point
                 ((-500, 300, 500, 300, 0, 0, 0, 120), 180.0),  # circle
                 ((200, 500, 600, 900, 100, 100, 50, 0), math.hypot(50, 350)),
                 ((1000, 1000, 1001, 1003, 1100, 900, 0, 0), None)]
        for args, want in cases:
            if want is None:
                want = min(brute(*args))
            self.assertAlmostEqual(SEGMENT(*args), want, places=7, msg=args)
        self.assertEqual(SEGMENT(), 0.0)

    def test_short_segment_grazing_a_corner_is_exact(self):
        # The closest approach to the corner (100, 100) lies strictly inside the
        # segment between two coarse samples; exact candidates must still find it.
        got = SEGMENT(99, 103, 103, 99, 0, 0, 100, 0)
        self.assertAlmostEqual(got, math.hypot(1, 1), places=9)
        samples = min(GAP(99 + 4 * t / 3, 103 - 4 * t / 3, 100, 0) for t in range(4))
        self.assertGreater(samples, got + 0.2)

    def test_point_and_reversal_symmetry(self):
        rng = random.Random(14)
        for _ in range(500):
            ax, ay, bx, by, cx, cy = (rng.uniform(-900, 900) for _ in range(6))
            w, r = rng.uniform(0, 200), rng.uniform(0, 60)
            self.assertAlmostEqual(SEGMENT(ax, ay, ax, ay, cx, cy, w, r),
                                   GAP(ax - cx, ay - cy, w, r), places=9)
            self.assertAlmostEqual(SEGMENT(ax, ay, bx, by, cx, cy, w, r),
                                   SEGMENT(bx, by, ax, ay, cx, cy, w, r), places=7)
            k = 3.5
            self.assertAlmostEqual(SEGMENT(k * ax, k * ay, k * bx, k * by, k * cx, k * cy, k * w, k * r),
                                   k * SEGMENT(ax, ay, bx, by, cx, cy, w, r), places=6)

    def test_matches_local_view_seg_sep_for_units(self):
        rng = random.Random(633)
        for _ in range(2000):
            sa = Spec(0, rng.choice((0.0, 0.2, 0.4)))
            sb = Spec(rng.choice((0, 1, 2, 4)), rng.choice((0.0, 0.5)))
            a, b, c = ((rng.uniform(-8, 8), rng.uniform(-8, 8)) for _ in range(3))
            if rng.random() < 0.1:
                b = (a[0], b[1])  # axis-parallel paths exercise the zero-slope branch
            half = sb.footprint / 2
            radii = sa.radius + (0.0 if sb.footprint else sb.radius)
            got = SEGMENT(*(100 * v for v in (*a, *b, *c)), 100 * half, 100 * radii)
            self.assertAlmostEqual(got, 100 * SEG_SEP(a, b, c, sa, sb), places=6)

    def test_never_above_sampling_and_equals_convex_minimum(self):
        rng = random.Random(6)
        for _ in range(150):
            args = [rng.uniform(-800, 800) for _ in range(6)] + [rng.uniform(0, 250), rng.uniform(0, 80)]
            got = SEGMENT(*args)
            sampled, convex = brute(*args)
            self.assertLessEqual(got, sampled + 1e-9)
            self.assertAlmostEqual(got, convex, places=5)


if __name__ == "__main__":
    unittest.main()
