import random
import re
import unittest
from math import sqrt

from tools import bridge_flank as bf


def goals(*ships, topic=5, extra=()):
    """Goal bank with enemy ships (x, y) flagged threats, then extra (role, flag, x, y)."""
    rows = [(6, 1, x, y) for x, y in ships] + list(extra)
    g = {bf.TOPIC: topic, bf.COUNT: len(rows), bf.OUT_X: 7, bf.OUT_Y: 7}
    for i, (role, flag, x, y) in enumerate(rows):
        b = 13000 + 24 * i
        g.update({b: role, b + 1: 900 + i, b + 2: 2, b + 3: x, b + 4: y, b + 16: flag})
    return g


def transliterate():
    """Line-by-line transliteration of the generated XS subset into Python."""
    out = []
    for line in bf.render().split("\n"):
        body, pad = line.strip(), line[:len(line) - len(line.lstrip())]
        if body in ("", "}"):
            continue
        body = re.sub(r"\b(int|float|bool) ", "", body)
        body = re.sub(r"^(if|while) \((.*)\) \{$", r"\1 \2:", body)
        body = body.replace(") {", "):").replace("abFlank", "def abFlank")
        body = body.replace("&&", "and").replace("||", "or").rstrip(";")
        out.append(pad + body.replace("true", "True").replace("false", "False"))
    return compile("\n".join(out), "abFlank.xs", "exec")


CODE = transliterate()


def run_xs(g, *args):
    env = {"sqrt": sqrt, "abRound": round, "xsGetGoal": lambda n: g.get(n, 0),
           "xsSetGoal": g.__setitem__}
    exec(CODE, env)
    return env["abFlank"](*args)


def both(g, *args):
    """Run XS and Python twin on copies; they must agree on the result and every Goal."""
    a, b = dict(g), dict(g)
    ra, rb = run_xs(a, *args), bf.flank(b, *args)
    assert (ra, a) == (rb, b), (args, ra, rb)
    return ra, (a[bf.OUT_X], a[bf.OUT_Y])


EAST = (1000, 1000, 0, 1000, 4000, 4000)


class HandSamples(unittest.TestCase):
    def test_east_mirror_pair(self):
        # Heading +x; ships at +y (across 200, 300) send the detour to -y, and vice versa.
        self.assertEqual(both(goals((1500, 1200), (1600, 1300)), *EAST), (1, (1600, 600)))
        self.assertEqual(both(goals((1500, 800), (1600, 700)), *EAST), (1, (1600, 1400)))

    def test_north_rotation(self):
        args = (1000, 1000, 1000, 0, 4000, 4000)
        self.assertEqual(both(goals((800, 1500), (700, 1600)), *args), (1, (1400, 1600)))
        self.assertEqual(both(goals((1200, 1500), (1300, 1600)), *args), (1, (600, 1600)))

    def test_diagonal_mirror_pair(self):
        # u = (0.6, 0.8); ships at along 500, across +-200/+-300.
        args = (3000, 4000, 0, 0, 8000, 8000)
        self.assertEqual(both(goals((3140, 4520), (3060, 4580)), *args), (1, (3680, 4240)))
        self.assertEqual(both(goals((3460, 4280), (3540, 4220)), *args), (1, (3040, 4720)))

    def test_no_clear_wing(self):
        none = (0, (-1, -1))
        self.assertEqual(both(goals((1500, 1200), (1600, 800)), *EAST), none)   # both wings
        self.assertEqual(both(goals((1500, 1200)), *EAST), none)                # one ship
        self.assertEqual(both(goals((1500, 1050), (1600, 1060)), *EAST), none)  # mean 55 < 60
        self.assertEqual(both(goals((1500, 1200), (2100, 1300)), *EAST), none)  # along 1100
        self.assertEqual(both(goals((1500, 1200), (1600, 1700)), *EAST), none)  # across 700
        self.assertEqual(both(goals((1050, 1200), (1600, 1300)), *EAST), none)  # along 50
        ships = goals((1500, 1200), (1600, 1300))
        self.assertEqual(both(ships, 1000, 1000, 901, 1000, 4000, 4000), none)  # home 99 away
        self.assertEqual(both(ships, 1000, 1000, 900, 1000, 4000, 4000), (1, (1600, 600)))

    def test_exact_bounds(self):
        hit, none = (1, (1600, 600)), (0, (-1, -1))
        self.assertEqual(both(goals((2000, 1200), (1600, 1300)), *EAST), hit)   # along 1000 in
        self.assertEqual(both(goals((1100, 1200), (1600, 1300)), *EAST), none)  # along 100 out
        self.assertEqual(both(goals((1500, 1600), (1600, 1300)), *EAST), hit)   # across 600 in
        self.assertEqual(both(goals((1500, 1200), (1600, 935)), *EAST), none)   # -65 is a wing
        self.assertEqual(both(goals((1500, 1200), (1600, 940)), *EAST), hit)    # -60 is not

    def test_filters_and_topic(self):
        ships = ((1500, 1200), (1600, 1300))
        self.assertEqual(both(goals(*ships, topic=3), *EAST), (0, (-1, -1)))
        unflagged = goals((1500, 1200), extra=[(6, 0, 1600, 1300), (4, 1, 1600, 1300)])
        self.assertEqual(both(unflagged, *EAST), (0, (-1, -1)))
        # A third far ship counts as a threat but not as a lateral picket.
        self.assertEqual(both(goals(*ships, (9000, 9000)), *EAST), (1, (1600, 600)))
        g = goals(*ships)
        g[bf.COUNT] = 41
        self.assertEqual(both(g, *EAST), (0, (-1, -1)))

    def test_map_edge(self):
        ships = goals((1500, 1200), (1600, 1300))
        self.assertEqual(both(ships, 1000, 1000, 0, 1000, 1200, 4000), (1, (1125, 600)))
        mirror = goals((1500, 800), (1600, 700))
        self.assertEqual(both(mirror, 1000, 1000, 0, 1000, 1100, 1300), (0, (-1, -1)))

    def test_bad_arguments(self):
        for args in ((-1, 1000, 0, 1000, 4000, 4000), (1000, 1000, 0, 60001, 4000, 4000),
                     (1000, 1000, 0, 1000, 149, 4000), (1000, 1000, 0, 1000, 4000, 60001)):
            self.assertEqual(both(goals((1500, 1200), (1600, 1300)), *args), (0, (-1, -1)))

    def test_random_agreement(self):
        rng = random.Random(14)
        hits = 0
        for _ in range(2000):
            ax, ay = rng.randrange(0, 6001), rng.randrange(0, 6001)
            ships = [(ax + rng.randrange(-1200, 1201), ay + rng.randrange(-1200, 1201))
                     for _ in range(rng.randrange(0, 5))]
            args = (ax, ay, rng.randrange(0, 6001), rng.randrange(0, 6001), 6000, 6000)
            hits += both(goals(*ships), *args)[0]
        self.assertGreater(hits, 20)


class XsText(unittest.TestCase):
    src = bf.render()

    def test_shape(self):
        self.assertTrue(self.src.isascii() and "\r" not in self.src and self.src.endswith("}\n"))
        self.assertTrue(self.src.startswith(
            "int abFlank(int ax=0,int ay=0,int hx=0,int hy=0,int width=0,int height=0) {\n"))

    def test_subset(self):
        code = self.src
        for bad in ("[", "]", "#", "?", "%", "^", "~", "++", "--", "+=", "-=", "<<", ">>",
                    "break", "continue", "else", "(int)", "(float)", "//", "/*"):
            self.assertNotIn(bad, code)
        self.assertIsNone(re.search(r"(?<![&|])[&|](?![&|])|!(?!=)", code))
        calls = set(re.findall(r"\b([A-Za-z_]\w*)\(", code)) - {"if", "while", "return"}
        self.assertEqual(calls, {"abFlank", "xsGetGoal", "xsSetGoal", "sqrt", "abRound"})
        self.assertEqual(set(re.findall(r"xsSetGoal\((\d+),", code)), {"12226", "12227"})
        decls = re.findall(r"^\s+(?:int|float|bool) \w+ = (.*);$", code, re.M)
        self.assertTrue(decls and all(re.fullmatch(r"-?\d+(\.\d+)?|true|false", v) for v in decls))
        self.assertEqual(code.count("return("), 2)
        self.assertEqual(code.count("while (i < n) {"), 1)
        self.assertIn("        i = i + 1;\n    }\n", code)


if __name__ == "__main__":
    unittest.main()
