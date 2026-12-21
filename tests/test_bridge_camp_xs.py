"""Static tests for tools.bridge_camp_xs: the XS text is transpiled to Python and
run on synthetic Goals, then compared with camp_teacher.features (sim not imported)."""
import ast
import math
import random
import re
from pathlib import Path
import types
import unittest

from tools import bridge_camp_xs as B

def teacher():
    """Extract the actual pure function without changing global sim/package imports."""
    path = Path(__file__).resolve().parents[1] / "training/apprentice/camp_teacher.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    items = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "features"]
    env = {"__builtins__": {}, "dist": math.dist, "round": round, "str": str, "int": int,
           "sum": sum, "min": min, "max": max, "sorted": sorted, "len": len, "dict": dict,
           "zip": zip, "ValueError": ValueError}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and getattr(stmt.targets[0], "id", None) in ("CAMP", "TOPIC"):
            env[stmt.targets[0].id] = ast.literal_eval(stmt.value)
    exec(compile(ast.Module(body=items, type_ignores=[]), str(path), "exec"), env)
    return types.SimpleNamespace(**env)


T = teacher()


class I(int):
    """XS int: the left operand fixes the result type; int division truncates."""

    def _x(self, v):
        return I(math.trunc(v))

    def __add__(self, o):
        return self._x(int(self) + o)

    def __sub__(self, o):
        return self._x(int(self) - o)

    def __mul__(self, o):
        return self._x(int(self) * o)

    def __truediv__(self, o):
        if isinstance(o, float):
            return self._x(int(self) / o)
        q = abs(int(self)) // abs(int(o))
        return I(q if (self < 0) == (o < 0) else -q)


def transpile(code):
    out, depth, kinds = [], 0, {}

    def expr(e):
        e = re.sub(r"(?<![\w.])(\d+)(?![\w.])", r"I(\1)", e)
        return e.replace("&&", " and ").replace("||", " or ")

    for raw in code.split("\n"):
        s = raw.strip()
        if not s:
            continue
        pad = "    " * depth
        if s == "}":
            depth -= 1
        elif m := re.fullmatch(r"int (ab\w+)\(\) \{", s):
            out.append(f"def {m[1]}():")
            depth += 1
        elif m := re.fullmatch(r"(if|while) \((.*)\) \{", s):
            out.append(f"{pad}{m[1]} {expr(m[2])}:")
            depth += 1
        elif m := re.fullmatch(r"(int|float) (\w+) = (0|0\.0);", s):
            kinds[m[2]] = m[1]
            out.append(f"{pad}{m[2]} = {'I(0)' if m[1] == 'int' else '0.0'}")
        elif m := re.fullmatch(r"(\w+) = (.+);", s):
            conv = "I" if kinds[m[1]] == "int" else "float"
            out.append(f"{pad}{m[1]} = {conv}({expr(m[2])})")
        elif m := re.fullmatch(r"return \((\d)\);", s):
            out.append(f"{pad}return I({m[1]})")
        elif m := re.fullmatch(r"(xsSetGoal\(.+\));", s):
            out.append(pad + expr(m[1]))
        else:
            raise AssertionError(f"unexpected XS line {s!r}")
    assert depth == 0
    return "\n".join(out) + "\n"


def run(goals):
    goals = dict(goals)
    writes = []

    def set_goal(n, v):
        assert type(n) is I and type(v) is I, (n, v)
        writes.append(int(n))
        goals[int(n)] = int(v)

    ns = {
        "I": I, "__builtins__": {}, "float": float,
        "sqrt": math.sqrt,
        "abRound": lambda v: I(round(v)),
        "xsGetGoal": lambda n: I(goals.get(int(n), 0)),
        "xsSetGoal": set_goal,
    }
    exec(transpile(B.render()), ns)
    ok = ns["abCampView"]()
    return int(ok), goals, writes


RES = {1: "wood", 2: "stone", 3: "gold"}


def table(topic, res, objs, wood=150, cost=100):
    g = {12204: topic, 12221: res, 12220: len(objs), 12222: wood, 12223: cost}
    for i, (role, x, y, amount) in enumerate(objs):
        b = 13000 + 24 * i
        g.update({b: role, b + 1: 500 + i, b + 2: 1, b + 3: x, b + 4: y, b + 14: amount, b + 15: res})
    return g


def reference(res, objs, wood, cost):
    resource = RES[res]
    ns = types.SimpleNamespace
    own, nodes = [], []
    for k, (role, x, y, amount) in enumerate(objs):
        pos = (x / 100, y / 100)
        if role == 1:
            own.append(ns(kind="villager", inside=False, finished=True, pos=pos))
        elif role == 2:
            own.append(ns(kind="drop", inside=False, finished=True, pos=pos))
        elif role == 3:
            nodes.append((k, resource, pos, amount))
    kinds = {"villager": ns(accepts=()), "drop": ns(accepts=(resource,)),
             T.CAMP[resource]: ns(cost=(0, cost, 0, 0))}
    view = ns(own=own, resources=nodes, stock=(7, wood, 9, 11))
    return T.features(resource, view, kinds)


def random_case(rng, topic):
    res = 1 if topic == 1 else rng.choice((2, 3))
    ox, oy = rng.randint(0, 50000), rng.randint(0, 50000)

    def pt():
        return ox + rng.randint(0, 10000), oy + rng.randint(0, 10000)

    objs = [(1, *pt(), 0) for _ in range(rng.randint(1, 8))]
    objs += [(2, *pt(), 0) for _ in range(rng.randint(1, 4))]
    objs += [(3, *pt(), rng.randint(1, 800)) for _ in range(rng.randint(1, 6))]
    objs += [(rng.choice((0, 4, 5, 6, 7)), -7, 99999, -3) for _ in range(rng.randint(0, 4))]
    rng.shuffle(objs)
    return res, objs[:40], rng.randint(0, 400), rng.choice((0, 100, 100, 175))


class StaticTextTests(unittest.TestCase):
    def test_ascii_lf_single_function(self):
        code = B.render()
        self.assertTrue(code.isascii() and code.endswith("}\n") and "\r" not in code and "\t" not in code)
        self.assertTrue(code.startswith("int abCampView() {\n"))
        self.assertEqual(code, B.render())

    def test_only_allowed_syntax(self):
        code = B.render()
        for bad in ("[", "]", "#", "?", "++", "--", "break", "continue", "else", "const", "static",
                    "string", "vector", "(int)", "(float)", "<<", ">>", "~", "^", "%", "for ", "-1"):
            self.assertNotIn(bad, code)
        self.assertIsNone(re.search(r"(?<![&|])[&|](?![&|])", code))
        calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", code)) - {"if", "while", "return"}
        self.assertEqual(calls, {"abCampView", "xsGetGoal", "xsSetGoal", "sqrt", "abRound"})
        self.assertEqual(code.count("return"), 6)  # five input checks + success

    def test_written_goals_are_declared(self):
        written = {int(g) for g in re.findall(r"xsSetGoal\((\d+),", B.render())}
        self.assertEqual(written, set(range(12800, 12812)) | {12224, 12225})

    def test_order_matches_teacher_features(self):
        objs = [(1, 100, 100, 0), (2, 200, 100, 0), (3, 900, 900, 50)]
        for res, topic in ((1, 1), (2, 2), (3, 2)):
            keys = sorted(set(reference(res, objs, 150, 100)) - {"cost_wood"})
            self.assertEqual(list(B.RAW_ORDER[topic]), keys)


class EquivalenceTests(unittest.TestCase):
    def check(self, topic, res, objs, wood, cost):
        ok, goals, writes = run(table(topic, res, objs, wood, cost))
        self.assertEqual(ok, 1)
        order = B.RAW_ORDER[topic]
        self.assertEqual(writes, list(range(12800, 12800 + len(order))) + [12224, 12225])
        x = reference(res, objs, wood, cost)
        got = {k: goals[12800 + i] for i, k in enumerate(order)}
        self.assertEqual(got, {k: x[k] for k in order})
        patch = [(o[1], o[2]) for o in objs if o[0] == 3]
        self.assertEqual(goals[12224], round(sum(p[0] for p in patch) / len(patch)))
        self.assertEqual(goals[12225], round(sum(p[1] for p in patch) / len(patch)))
        return got

    def test_hand_case(self):
        objs = [(1, 1000, 1000, 0), (1, 1200, 1000, 0), (2, 1000, 1400, 0), (2, 5000, 5000, 0),
                (3, 1600, 1000, 100), (3, 1800, 1300, 50), (6, 0, 0, 0)]
        got = self.check(1, 1, objs, 130, 100)
        self.assertEqual(got["workers"], 2)
        self.assertEqual(got["accepting_depots"], 2)
        self.assertEqual(got["patch_amount"], 150)
        self.assertEqual(got["amount_per_worker"], 75)
        self.assertEqual(got["bank_margin"], 30)
        self.assertEqual(got["depots_within_8"], 1)

    def test_zero_cost_and_negative_margin(self):
        objs = [(1, 0, 0, 0), (2, 60000, 60000, 0), (3, 60000, 0, 3)]
        self.assertEqual(self.check(2, 3, objs, 0, 0)["bank_margin"], 0)
        got = self.check(2, 2, objs, 20, 100)
        self.assertEqual((got["bank_margin"], got["stone"], got["amount_per_worker"]), (-80, 1, 3))

    def test_random_cases_match_teacher(self):
        rng = random.Random(14)
        for k in range(300):
            topic = 1 + k % 2
            with self.subTest(k=k):
                self.check(topic, *random_case(rng, topic))


class RejectionTests(unittest.TestCase):
    OBJS = [(1, 1000, 1000, 0), (2, 1200, 1000, 0), (3, 1500, 1500, 200)]

    def assert_rejected(self, g):
        ok, _, writes = run(g)
        self.assertEqual((ok, writes), (0, []))

    def test_header(self):
        for topic, res in ((0, 1), (3, 1), (5, 1), (1, 2), (1, 3), (2, 1), (2, 0), (2, 4)):
            with self.subTest(topic=topic, res=res):
                self.assert_rejected(table(topic, res, self.OBJS))
        for change in ({12220: 0}, {12220: 41}, {12220: -1}, {12222: -1}, {12223: -1}):
            with self.subTest(change=change):
                self.assert_rejected({**table(1, 1, self.OBJS), **change})

    def test_bad_coordinates_and_amounts(self):
        for idx in range(3):
            for field, value in ((3, -1), (3, 60001), (4, -1), (4, 60001)):
                g = table(1, 1, self.OBJS)
                g[13000 + 24 * idx + field] = value
                with self.subTest(idx=idx, field=field, value=value):
                    self.assert_rejected(g)
        for amount in (0, -5, 1000001):
            g = table(1, 1, self.OBJS)
            g[13000 + 48 + 14] = amount
            self.assert_rejected(g)
        big = self.OBJS + [(3, 1500, 1600, 600000), (3, 1500, 1700, 400000)]
        self.assert_rejected(table(1, 1, big))
        ok, goals, _ = run(table(1, 1, big[:-1] + [(3, 1500, 1700, 399800)]))
        self.assertEqual((ok, goals[12807]), (1, 1000000))

    def test_missing_role_sets(self):
        for drop in (1, 2, 3):
            with self.subTest(drop=drop):
                self.assert_rejected(table(1, 1, [o for o in self.OBJS if o[0] != drop] + [(4, 1, 1, 1)]))


if __name__ == "__main__":
    unittest.main()
