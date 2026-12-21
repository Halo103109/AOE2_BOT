"""Expand the compact single-function abPredict() XS back into tools/xs_mlp.render output.

The compact form normalises each input once into a local zJ and reuses it in every hidden
unit. expand() statically checks every rewritten line (order, indices, operators, literal
shape) and moves the zJ load and normalisation back into one abH<i>() per hidden unit.
Float literals and the legal-mask tail are copied verbatim for the strict readback parser.
Pure text work: it never calls the generator or executes source.
"""
import re

FEATURE, LEGAL, OUT = 12300, 12600, 12700
HEAD = ["// apprentice.mlp.v1 offline research scorer (not part of the mod)", "",
        "void abPredict() {", "    float h = 0.0;", "    float top = 0.0;", "    int best = -1;"]
ABS = r"\d+\.\d+"
SIGNED = r"-?\d+\.\d+"


def _tail(actions):
    out = []
    for k in range(actions):
        out += [f"    if (xsGetGoal({LEGAL + k}) == 1) {{",
                "        if (best < 0) {", f"            best = {k};", f"            top = s{k};", "        }",
                f"        if (s{k} > top) {{", f"            best = {k};", f"            top = s{k};", "        }",
                "    }"]
    return out + [f"    xsSetGoal({OUT}, best);", "}", ""]


class _Lines:
    def __init__(self, lines):
        self.lines, self.pos = lines, 0

    def take(self, pattern, what):
        line = self.lines[self.pos] if self.pos < len(self.lines) else "<end of text>"
        m = re.fullmatch(pattern, line)
        if not m:
            raise ValueError(f"line {self.pos + 1}: expected {what}, got {line!r}")
        self.pos += 1
        return m

    def peek(self, pattern):
        return self.pos < len(self.lines) and re.fullmatch(pattern, self.lines[self.pos]) is not None

    def run(self, pattern):
        """Take consecutive lines matching pattern % index for index 0, 1, ... (at least one)."""
        found = [self.take(pattern % 0, "index 0")]
        while self.peek(pattern % len(found)):
            found.append(self.take(pattern % len(found), ""))
        return found


def expand(source):
    """Return xs_mlp.render-identical XS text; raise ValueError if source is not the compact form."""
    if type(source) is not str:
        raise TypeError(f"source must be str, got {type(source).__name__}")
    if not source.isascii() or "\r" in source or not source.endswith("}\n"):
        raise ValueError("source must be ASCII with LF line ends and exactly one final LF")
    src = _Lines(source.split("\n"))
    for want in HEAD:
        src.take(re.escape(want), repr(want))
    decls = [m[0] for m in src.run(rf"    float s%d = {SIGNED};")]
    n_in = len(src.run(r"    float z%d = 0\.0;"))
    norms = []
    for j in range(n_in):
        src.take(rf"    z{j} = xsGetGoal\({FEATURE + j}\);", f"load of z{j}")
        norms.append(src.take(rf"    z{j} = \(z{j} ([-+]) ({ABS})\) / ({ABS});", f"normalisation of z{j}").groups())
    hidden = []
    while src.peek(rf"    h = {SIGNED};"):
        bias = src.take(rf"    h = ({SIGNED});", "")[1]
        terms = [src.take(rf"    h = h ([-+]) ({ABS}) \* z{j};", f"h term for z{j}").groups() for j in range(n_in)]
        for want in ("    if (h < 0.0) {", "        h = 0.0;", "    }"):
            src.take(re.escape(want), repr(want))
        outs = [src.take(rf"    s{k} = s{k} [-+] h \* {ABS};", f"s{k} update")[0] for k in range(len(decls))]
        hidden.append((bias, terms, outs))
    if not hidden:
        src.take(rf"    h = {SIGNED};", "first hidden bias")
    for want in _tail(len(decls)):
        src.take(re.escape(want), repr(want))
    if src.pos != len(src.lines):
        raise ValueError(f"line {src.pos + 1}: unexpected text after the final LF")
    out, body = HEAD[:2], HEAD[2:] + decls
    for i, (bias, terms, outs) in enumerate(hidden):
        out += [f"float abH{i}() {{", f"    float a = {bias};", "    float z = 0.0;"]
        for j, ((op, mean, scale), (wop, w)) in enumerate(zip(norms, terms)):
            out += [f"    z = xsGetGoal({FEATURE + j});", f"    z = (z {op} {mean}) / {scale};",
                    f"    a = a {wop} {w} * z;"]
        out += ["    if (a < 0.0) {", "        a = 0.0;", "    }", "    return(a);", "}", ""]
        body += [f"    h = abH{i}();"] + outs
    return "\n".join(out + body + _tail(len(decls)))
