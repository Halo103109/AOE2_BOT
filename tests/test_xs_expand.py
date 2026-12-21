import random
import unittest

from tools import xs_expand, xs_mlp


def toy():
    return {
        "schema": "apprentice.mlp.v1", "topic": "t", "features": ["a", "b", "c"],
        "actions": ["hold", "raid", "boom", "wall"], "mean": [1, 0.0, -3], "scale": [2, 1, 4.0],
        "w1": [[1, 0, -1e-30], [0.5, 1, -1]], "b1": [-0.5, 3e38],
        "w2": [[1, 1], [2, 0.5], [-1, 1], [3, -1]], "b2": [0, 1, -0.25, 0],
    }


def signed(v):
    lit = xs_mlp._lit(v)
    return ("- " + lit[1:]) if lit.startswith("-") else ("+ " + lit)


def compact(m):
    """Synthetic compact single-function form, written from the protocol (not from expand)."""
    f, a = len(m["features"]), len(m["actions"])
    src = xs_mlp.render(m).split("\n")
    start = src.index("void abPredict() {")
    lines = src[:2] + src[start:start + 4 + a] + [f"    float z{j} = 0.0;" for j in range(f)]
    for j, (mu, s) in enumerate(zip(m["mean"], m["scale"])):
        op = signed(-mu) if mu else "- 0.0"
        lines += [f"    z{j} = xsGetGoal({12300 + j});", f"    z{j} = (z{j} {op}) / {xs_mlp._lit(s)};"]
    for i, (row, b) in enumerate(zip(m["w1"], m["b1"])):
        lines.append(f"    h = {xs_mlp._lit(b)};")
        lines += [f"    h = h {signed(w)} * z{j};" for j, w in enumerate(row)]
        lines += ["    if (h < 0.0) {", "        h = 0.0;", "    }"]
        lines += [f"    s{k} = s{k} + h * {xs_mlp._lit(m['w2'][k][i])};".replace("+ h * -", "- h * ")
                  for k in range(a)]
    return "\n".join(lines + src[src.index("    if (xsGetGoal(12600) == 1) {"):])


def rand_model(rng):
    f, h, a = rng.randint(1, 6), rng.randint(1, 5), rng.randint(1, 6)
    q = lambda: rng.choice([rng.randint(-16, 16) / 8, rng.uniform(-1e3, 1e3), rng.uniform(-1e-6, 1e-6)])
    return {"schema": "apprentice.mlp.v1", "topic": "t", "features": [f"f{i}" for i in range(f)],
            "actions": [f"a{i}" for i in range(a)], "mean": [q() for _ in range(f)],
            "scale": [rng.uniform(1e-3, 50) for _ in range(f)],
            "w1": [[q() for _ in range(f)] for _ in range(h)], "b1": [q() for _ in range(h)],
            "w2": [[q() for _ in range(h)] for _ in range(a)], "b2": [q() for _ in range(a)]}


class ExpandTests(unittest.TestCase):
    def test_toy_round_trip_bytes(self):
        m = toy()
        text = compact(m)
        self.assertEqual(text.count("xsGetGoal(123"), 3)  # each input loaded once, not per neuron
        self.assertIn("    z2 = (z2 + 3.0) / 4.0;", text)
        self.assertIn("    h = h - 0.000000000000000000000000000001 * z2;", text)
        self.assertEqual(xs_expand.expand(text), xs_mlp.render(m))

    def test_random_round_trip_bytes(self):
        rng = random.Random(13)
        for _ in range(60):
            m = rand_model(rng)
            self.assertEqual(xs_expand.expand(compact(m)), xs_mlp.render(m))

    def test_rejects_malformed(self):
        good = compact(toy())
        lines = good.split("\n")
        z0 = lines.index("    z0 = xsGetGoal(12300);")
        h0 = lines.index("    h = -0.5;")
        bad = [
            good.replace("\n", "\r\n"), good[:-1], good + "\n", good.replace("int best", "int b\u00e9st"),
            good.replace("// apprentice", "// other"), good.replace("12301", "12302"),
            good.replace("(z0 - 1.0)", "(z0 - -1.0)"), good.replace("h = -0.5;", "h = - 0.5;"),
            good.replace("float z2 = 0.0;", "float z3 = 0.0;"), good.replace("        h = 0.0;", "        h = 1.0;"),
            good.replace(" * z1;", " * z0;", 1), good.replace("s1 = s1 + h * 2.0;", "s1 = s1 + h * -2.0;"),
            good.replace("best = 3;", "best = 2;"), good.replace("xsSetGoal(12700", "xsSetGoal(12701"),
            "\n".join(lines[:z0] + [lines[z0 + 2], lines[z0 + 3], lines[z0], lines[z0 + 1]] + lines[z0 + 4:]),
            "\n".join(lines[:h0] + ["    h = h;"] + lines[h0:]),
            "\n".join(lines[:h0] + [""] + lines[h0:]),
            "\n".join(lines[:h0] + lines[h0 + 1:]),
            "\n".join(lines[:-3] + lines[-2:]),
            "\n".join(lines[:h0]) + "\n" + "\n".join(lines[lines.index("    if (xsGetGoal(12600) == 1) {"):]),
            xs_mlp.render(toy()),
        ]
        for i, text in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                xs_expand.expand(text)
        with self.assertRaises(TypeError):
            xs_expand.expand(good.encode())


if __name__ == "__main__":
    unittest.main()
