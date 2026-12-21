"""Pure lexical structure check for a single locally generated AoE2 DE .per file.

Standard library only, no IO. This checks lexical balance and counts static form
heads across all branches without preprocessing or executing scripts. It does
not replace the AoE2 DE script interpreter and cannot statically establish the
engine's 10,000 active-rule runtime limit.
"""
from __future__ import annotations

from hashlib import sha256
import re

TAGS = (
    "defrule",
    "load",
    "load-random",
    "xs-script-call",
    "up-target-objects",
    "up-target-point",
)

_TOKEN_RE = re.compile(
    r'(?P<ws>\s+)'
    r'|(?P<comment>;[^\n]*)'
    r'|(?P<string>"(?:[^"\\\n]++|\\[^\n])*+")'
    r'|(?P<bad_string>")'
    r'|(?P<lparen>\()'
    r'|(?P<rparen>\))'
    r'|(?P<atom>[^\s();"]+)'
)


def inspect_per(raw: bytes) -> dict:
    """Inspect one raw .per byte payload and return static lexical counts.

    Rejects non-bytes input, empty payloads, NUL bytes, unclosed strings,
    unbalanced parentheses, and files with zero lexical defrule forms.
    """
    if not isinstance(raw, bytes):
        raise TypeError("raw must be bytes")
    if not raw:
        raise ValueError("empty PER payload")
    if b"\x00" in raw:
        raise ValueError("PER payload contains NUL byte")

    text = raw.decode("utf-8-sig", errors="replace")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        raise ValueError("empty PER payload")

    counts = {tag: 0 for tag in TAGS}
    open_lines: list[int] = []
    expect_head = False
    line = 1
    pos = 0

    for match in _TOKEN_RE.finditer(normalized):
        if match.start() != pos:
            raise ValueError(f"unexpected syntax at line {line}")
        pos = match.end()
        kind = match.lastgroup
        token = match.group()

        if kind == "ws":
            line += token.count("\n")
        elif kind == "comment":
            continue
        elif kind == "bad_string":
            raise ValueError(f"unclosed string at line {line}")
        elif kind == "lparen":
            open_lines.append(line)
            expect_head = True
        elif kind == "rparen":
            if not open_lines:
                raise ValueError(f"extra closing parenthesis at line {line}")
            open_lines.pop()
            expect_head = False
        elif kind == "atom":
            if expect_head:
                key = token.lower()
                if key in counts:
                    counts[key] += 1
                expect_head = False
        elif kind == "string":
            expect_head = False

    if pos != len(normalized):
        raise ValueError(f"unexpected trailing syntax at line {line}")
    if open_lines:
        raise ValueError(f"unclosed parenthesis opened at line {open_lines[-1]}")
    if counts["defrule"] == 0:
        raise ValueError("PER payload contains no defrule")

    return {
        "rules": counts["defrule"],
        "loads": counts["load"] + counts["load-random"],
        "xs": counts["xs-script-call"],
        "direct": counts["up-target-objects"] + counts["up-target-point"],
        "tags": counts,
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "lines": len(normalized.splitlines()),
    }
