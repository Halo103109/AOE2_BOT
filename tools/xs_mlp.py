"""Render one apprentice.mlp.v1 model as a standalone offline XS source (research only).

Contract: goal 12300+i holds feature i (model order, batch_data.transformed integer),
goal 12600+j is 1 when action j is legal, abPredict() sets goal 12700 to the best
legal action index (strictly greater wins, so ties keep the earliest) or -1.
Float literals are the shortest positional decimal that restores the float32 value.
"""
from decimal import Decimal
import math
import struct

from training.apprentice import student

FEATURE, LEGAL, OUT = 12300, 12600, 12700


def _f32(value):
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        result = math.inf
    if not math.isfinite(result):
        raise ValueError(f"{value!r} overflows float32")
    return result


def _lit(value):
    f = _f32(value)
    if f == 0.0:
        if value != 0.0:
            raise ValueError(f"{value!r} underflows float32")
        return "0.0"
    for precision in range(1, 10):
        text = f"{abs(f):.{precision}g}"
        try:
            if _f32(float(text)) == abs(f):
                break
        except ValueError:
            # Coarse rounding near FLT_MAX can itself exceed float32.
            continue
    else:
        raise ValueError(f"cannot represent {value!r} as a float32 literal")
    text = format(Decimal(text), "f")
    return ("-" if f < 0 else "") + (text if "." in text else text + ".0")


def _term(var, weight, factor, first=False):
    lit = _lit(weight)
    op, lit = ("-", lit[1:]) if lit.startswith("-") else ("+", lit)
    return f"    {var} = {var} {op} " + (f"{factor} * {lit};" if first else f"{lit} * {factor};")


def _hidden(i, mean, scale, row, bias):
    out = [f"float abH{i}() {{", f"    float a = {_lit(bias)};", "    float z = 0.0;"]
    for j, (m, s, w) in enumerate(zip(mean, scale, row)):
        lm, ls = _lit(m), _lit(s)
        op, lm = ("+", lm[1:]) if lm.startswith("-") else ("-", lm)
        # Assign the int goal to the float first, so int/float operand order cannot truncate.
        out += [f"    z = xsGetGoal({FEATURE + j});", f"    z = (z {op} {lm}) / {ls};",
                _term("a", w, "z")]
    return out + ["    if (a < 0.0) {", "        a = 0.0;", "    }", "    return(a);", "}", ""]


def render(model):
    """Return ASCII LF XS text; raise TypeError/ValueError for invalid or non-float32 models."""
    _, actions, mean, scale, w1, b1, w2, b2 = student._parse(model)
    lines = ["// apprentice.mlp.v1 offline research scorer (not part of the mod)", ""]
    for i, (row, bias) in enumerate(zip(w1, b1)):
        lines += _hidden(i, mean, scale, row, bias)
    lines += ["void abPredict() {", "    float h = 0.0;", "    float top = 0.0;", "    int best = -1;"]
    lines += [f"    float s{k} = {_lit(b)};" for k, b in enumerate(b2)]
    for i in range(len(w1)):
        lines.append(f"    h = abH{i}();")
        lines += [_term(f"s{k}", w2[k][i], "h", True) for k in range(len(actions))]
    for k in range(len(actions)):
        lines += [f"    if (xsGetGoal({LEGAL + k}) == 1) {{",
                  "        if (best < 0) {", f"            best = {k};", f"            top = s{k};", "        }",
                  f"        if (s{k} > top) {{", f"            best = {k};", f"            top = s{k};", "        }",
                  "    }"]
    lines += [f"    xsSetGoal({OUT}, best);", "}", ""]
    return "\n".join(lines)
