"""Strictly read back the XS text of tools/xs_mlp.render (research only, never executes it).

decode(source) matches the one template line by line and returns the float32 parameters
{mean, scale, w1, b1, w2, b2} in student._parse layout (w1 hidden x features, w2 actions x
hidden) as plain Python floats. Anything else, including any extra or reordered statement,
raises ValueError. LF or uniform CRLF line endings are accepted.
"""
from decimal import Decimal
import math
import re
import struct

FEATURE, LEGAL, OUT = 12300, 12600, 12700
MAX_F, MAX_H, MAX_A = 256, 256, 64
HEADER = "// apprentice.mlp.v1 offline research scorer (not part of the mod)"
NUM = r"((?:0|[1-9][0-9]*)\.[0-9]+)"
SNUM = r"(-?(?:0|[1-9][0-9]*)\.[0-9]+)"
RELU = ("    if (a < 0.0) {", "        a = 0.0;", "    }", "    return(a);", "}", "")


def _f32(value):
    try:
        out = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        out = math.inf
    if not math.isfinite(out):
        raise ValueError(f"{value!r} is not a finite float32")
    return out


def _num(text):
    """Float32 value of a literal that must be the shortest positional form of that value."""
    value = _f32(float(text))
    canon = "0.0"
    if value != 0.0:
        mag = abs(value)
        for precision in range(1, 10):
            short = f"{mag:.{precision}g}"
            try:
                if struct.pack("<f", float(short)) == struct.pack("<f", mag):
                    break
            except OverflowError:
                continue
        else:
            raise ValueError("no canonical float32 literal")
        canon = format(Decimal(short), "f")
        canon = ("-" if value < 0 else "") + (canon if "." in canon else canon + ".0")
    if text != canon:
        raise ValueError(f"float literal {text!r} is not the standard form {canon!r}")
    return value


def _signed(op, text):
    value = _num(text)
    if op == "-" and value == 0.0:
        raise ValueError("zero must be written with '+'")
    return -value if op == "-" else value


def decode(source: str) -> dict:
    """Return the parameters of a rendered model; raise ValueError for any other text."""
    if type(source) is not str or not source.isascii():
        raise ValueError("source must be an ASCII str")
    if "\r" in source:
        if not source.count("\r") == source.count("\r\n") == source.count("\n"):
            raise ValueError("mixed or bare CR line endings")
        source = source.replace("\r\n", "\n")
    lines, pos = source.split("\n"), 0

    def peek():
        return lines[pos] if pos < len(lines) else None

    def eat(*texts):
        nonlocal pos
        for text in texts:
            if peek() != text:
                raise ValueError(f"line {pos + 1}: expected {text!r}, got {peek()!r}")
            pos += 1

    def grab(pattern):
        nonlocal pos
        match = re.fullmatch(pattern, peek() or "\n")
        if not match:
            raise ValueError(f"line {pos + 1}: unexpected {peek()!r}")
        pos += 1
        return match.groups()

    eat(HEADER, "")
    mean = scale = None
    w1, b1 = [], []
    while peek() == f"float abH{len(w1)}() {{":
        if len(w1) == MAX_H:
            raise ValueError(f"more than {MAX_H} hidden units")
        eat(f"float abH{len(w1)}() {{")
        b1.append(_num(grab(rf"    float a = {SNUM};")[0]))
        eat("    float z = 0.0;")
        m, s, row = [], [], []
        while peek() == f"    z = xsGetGoal({FEATURE + len(row)});":
            if len(row) == MAX_F:
                raise ValueError(f"more than {MAX_F} features")
            eat(f"    z = xsGetGoal({FEATURE + len(row)});")
            op, lit, div = grab(rf"    z = \(z ([+-]) {NUM}\) / {NUM};")
            m.append(_signed("-" if op == "+" else "+", lit))
            s.append(_num(div))
            if s[-1] <= 0.0:
                raise ValueError("scale must be positive")
            row.append(_signed(*grab(rf"    a = a ([+-]) {NUM} \* z;")))
        if not row:
            raise ValueError(f"line {pos + 1}: hidden unit without features")
        if mean is None:
            mean, scale = m, s
        elif (m, s) != (mean, scale):
            raise ValueError(f"abH{len(w1)} normalizes differently from abH0")
        eat(*RELU)
        w1.append(row)
    if not w1:
        raise ValueError("no hidden units")
    eat("void abPredict() {", "    float h = 0.0;", "    float top = 0.0;", "    int best = -1;")
    b2 = []
    while (peek() or "").startswith(f"    float s{len(b2)} = "):
        if len(b2) == MAX_A:
            raise ValueError(f"more than {MAX_A} actions")
        b2.append(_num(grab(rf"    float s{len(b2)} = {SNUM};")[0]))
    if not b2:
        raise ValueError("no actions")
    w2 = [[] for _ in b2]
    for i in range(len(w1)):
        eat(f"    h = abH{i}();")
        for k, out in enumerate(w2):
            out.append(_signed(*grab(rf"    s{k} = s{k} ([+-]) h \* {NUM};")))
    for k in range(len(b2)):
        eat(f"    if (xsGetGoal({LEGAL + k}) == 1) {{", "        if (best < 0) {",
            f"            best = {k};", f"            top = s{k};", "        }",
            f"        if (s{k} > top) {{", f"            best = {k};", f"            top = s{k};",
            "        }", "    }")
    eat(f"    xsSetGoal({OUT}, best);", "}", "")
    if pos != len(lines):
        raise ValueError(f"line {pos + 1}: text after the end of abPredict")
    return {"mean": mean, "scale": scale, "w1": w1, "b1": b1, "w2": w2, "b2": b2}
