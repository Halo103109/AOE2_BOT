"""Render one apprentice.mlp.v1 model into a single XS function with local zJ cache.

Hoists feature normalization zJ = (xsGetGoal(12300+J) - mean) / scale once per call
into abPredict() locals so hidden units reuse zJ without globals, arrays, or cross-tick
state, while preserving float32 literals and accumulation order from tools.xs_mlp.
"""
from tools import xs_mlp
from training.apprentice import student


def _norm(j: int, mean: float, scale: float) -> list[str]:
    lm, ls = xs_mlp._lit(mean), xs_mlp._lit(scale)
    op, lm = ("+", lm[1:]) if lm.startswith("-") else ("-", lm)
    return [
        f"    z{j} = xsGetGoal({xs_mlp.FEATURE + j});",
        f"    z{j} = (z{j} {op} {lm}) / {ls};",
    ]


def render(model: dict) -> str:
    """Return ASCII LF single-function XS text; raise TypeError/ValueError on bad models."""
    _, actions, mean, scale, w1, b1, w2, b2 = student._parse(model)
    lines = [
        "// apprentice.mlp.v1 offline research scorer (not part of the mod)",
        "",
        "void abPredict() {",
        "    float h = 0.0;",
        "    float top = 0.0;",
        "    int best = -1;",
    ]
    lines += [f"    float s{k} = {xs_mlp._lit(b)};" for k, b in enumerate(b2)]
    lines += [f"    float z{j} = 0.0;" for j in range(len(mean))]
    for j, (m, s) in enumerate(zip(mean, scale)):
        lines += _norm(j, m, s)
    for i, (row, bias) in enumerate(zip(w1, b1)):
        lines.append(f"    h = {xs_mlp._lit(bias)};")
        lines += [xs_mlp._term("h", w, f"z{j}") for j, w in enumerate(row)]
        lines += ["    if (h < 0.0) {", "        h = 0.0;", "    }"]
        lines += [xs_mlp._term(f"s{k}", w2[k][i], "h", True) for k in range(len(actions))]
    for k in range(len(actions)):
        lines += [
            f"    if (xsGetGoal({xs_mlp.LEGAL + k}) == 1) {{",
            "        if (best < 0) {",
            f"            best = {k};",
            f"            top = s{k};",
            "        }",
            f"        if (s{k} > top) {{",
            f"            best = {k};",
            f"            top = s{k};",
            "        }",
            "    }",
        ]
    lines += [f"    xsSetGoal({xs_mlp.OUT}, best);", "}", ""]
    return "\n".join(lines)
