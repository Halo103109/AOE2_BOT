"""Offline interpreter for the XS observation bridge: abObservationReset() then abObserve().

``Program(source)`` parses the fixed subset once; the text is matched line by line and
never run as code. ``run(name, goals, predict)`` executes one function on a copy of goals.
Format: ASCII, LF, 4-space indent per level, no blank lines or comments, one final LF.
  abObservationReset: only ``xsSetGoal(N, V);``
  abObserve: first ``int ok = 1;``, then ``xsSetGoal(N, V);``, ``xsSetGoal(N, xsGetGoal(K));``
    and ``if (xsGetGoal(N) OP V) {`` (OP in != == < >) whose body is one line, ``ok = 0;``
    or ``xsSetGoal(N, V);``. It ends with ``if (ok == 1) {`` holding the same statements
    (if-bodies there: ``xsSetGoal(N, V);`` only) plus ``abPredict();``.
Only Goals 12300..13055 are writable; xsGetGoal reads an absent Goal as 0.
"""
from __future__ import annotations

import operator
import re

FUNCTIONS = ("abObservationReset", "abObserve")
WRITABLE = range(12300, 13056)
RESULT_GOAL = 12700
_N = r"(0|[1-9][0-9]*)"
_V = r"(0|-?[1-9][0-9]*)"
_SET = rf"xsSetGoal\({_N}, {_V}\);"
_COPY = rf"xsSetGoal\({_N}, xsGetGoal\({_N}\)\);"
_IF = rf"if \(xsGetGoal\({_N}\) (!=|==|<|>) {_V}\) \{{"
OPS = {"!=": operator.ne, "==": operator.eq, "<": operator.lt, ">": operator.gt}
PAD = "    "


class Program:
    def __init__(self, source: str):
        if type(source) is not str or not source.isascii():
            raise ValueError("source must be ASCII text")
        if "\r" in source or not source.endswith("\n"):
            raise ValueError("source must use LF line ends and end with one LF")
        self._lines, self._at, self.functions = source[:-1].split("\n"), 0, {}
        for name in FUNCTIONS:
            self._expect(0, f"void {name}() {{")
            if name == "abObserve":
                self._expect(1, "int ok = 1;")
            body = self._block(1, name)
            if name == "abObserve" and (not body or body[-1][0] != "ok"):
                raise ValueError("abObserve must end with an if (ok == 1) block")
            self.functions[name] = body
        if self._at != len(self._lines):
            raise self._error("text after abObserve", self._lines[self._at])

    def _error(self, why, line):
        return ValueError(f"line {self._at}: {why}: {line!r}")

    def _take(self, depth):
        if self._at >= len(self._lines):
            raise ValueError("unexpected end of source")
        line = self._lines[self._at]
        self._at += 1
        pad = PAD * depth
        if not line.startswith(pad) or line[len(pad):][:1] in ("", " "):
            raise self._error("bad indentation or blank line", line)
        return line[len(pad):]

    def _expect(self, depth, text):
        line = self._take(depth)
        if line != text:
            raise self._error(f"expected {text!r}", line)

    def _goal(self, text):
        if int(text) not in WRITABLE:
            raise ValueError(f"line {self._at}: Goal {text} is outside 12300..13055")
        return int(text)

    def _block(self, depth, mode):
        body, end = [], PAD * (depth - 1) + "}"
        while self._lines[self._at:self._at + 1] != [end]:
            if self._at == len(self._lines):
                raise ValueError("unclosed XS block")
            if body and body[-1][0] == "ok":
                raise self._error("if (ok == 1) block must be last", self._lines[self._at])
            body.append(self._statement(self._take(depth), depth, mode))
        self._at += 1
        return body

    def _statement(self, text, depth, mode):
        if m := re.fullmatch(_SET, text):
            return ("set", self._goal(m[1]), int(m[2]))
        if mode == "abObservationReset":
            raise self._error("not xsSetGoal(N, V); (reset writes constants only)", text)
        if m := re.fullmatch(_COPY, text):
            return ("copy", self._goal(m[1]), int(m[2]))
        if m := re.fullmatch(_IF, text):
            inner = self._take(depth + 1)
            if inner == "ok = 0;" and mode == "abObserve":
                then = ("ok0",)
            elif s := re.fullmatch(_SET, inner):
                then = ("set", self._goal(s[1]), int(s[2]))
            else:
                raise self._error("if body must be one ok = 0; or xsSetGoal(N, V);", inner)
            self._expect(depth, "}")
            return ("if", int(m[1]), OPS[m[2]], int(m[3]), then)
        if text == "if (ok == 1) {" and mode == "abObserve":
            return ("ok", self._block(depth + 1, "ok"))
        if text == "abPredict();" and mode == "ok":
            return ("predict",)
        raise self._error("statement outside the XS subset", text)

    def run(self, name: str, goals: dict[int, int], predict=None) -> dict[int, int]:
        if name not in self.functions:
            raise KeyError(f"unknown function {name!r}")
        if type(goals) is not dict or any(type(k) is not int or type(v) is not int
                                          for k, v in goals.items()):
            raise TypeError("goals must be a dict of int -> int")
        if predict is not None and not callable(predict):
            raise TypeError("predict must be callable or None")
        out = dict(goals)
        self._exec(self.functions[name], out, predict, {"ok": 1})
        return out

    def _exec(self, body, g, predict, state):
        for s in body:
            if s[0] == "set":
                g[s[1]] = s[2]
            elif s[0] == "copy":
                g[s[1]] = g.get(s[2], 0)
            elif s[0] == "if":
                if s[2](g.get(s[1], 0), s[3]):
                    self._exec([s[4]], g, predict, state)
            elif s[0] == "ok0":
                state["ok"] = 0
            elif s[0] == "ok":
                if state["ok"] == 1:
                    self._exec(s[1], g, predict, state)
            else:
                if predict is None:
                    raise RuntimeError("abPredict() reached without a predict callback")
                action = predict(dict(g))
                if type(action) is not int:
                    raise TypeError("predict must return an int action")
                g[RESULT_GOAL] = action
