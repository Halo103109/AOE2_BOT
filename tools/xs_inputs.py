"""XS Goal inputs for one apprentice.mlp.v1 network (E03, E04, cavalry, siege, naval).

Feature i of the model goes to Goal 12300+i, the legal bit of action j to Goal 12600+j.
Goal 12700 is reserved for the result and is never written here.

Input contract for ``encode``:
- ``x`` is a dict of str -> plain int (bool is refused). Every raw input the model reads
  must be present: an absent key is an error, never a zero. Extra keys are allowed and are
  checked the same way, because the training transform reads them too.
- Each value lies in [-2**24, 2**24]: inside int32 and exactly representable in float32.
- Raw names may not start with ``can_`` or ``missing_`` (those are generated features).
- Missing distances are passed as their training sentinels (99_999, or -1 for
  ``eco_path_in_fire``); ``batch_data.transformed`` turns them into 0 plus a flag.
- ``legal`` is a list of distinct non-empty str. Actions unknown to the model get no slot;
  an empty or all-unknown menu yields an all-zero mask.
Pure stdlib, no disk or network access.
"""
from __future__ import annotations

from training.apprentice import batch_data, student

FEATURE_GOALS, LEGAL_GOALS, RESULT_GOAL = 12300, 12600, 12700
LIMIT = 1 << 24  # float32 holds every integer of magnitude <= 2**24 exactly
MISSING, LEGAL = "missing_", "can_"
DISTANCE = ("_dist_ct", "_margin_ct", "_path_margin", "_spear_gap")
FLAG = "eco_path_in_fire"


def _sentinel(name):
    """Kind of a raw input, mirroring batch_data.expand."""
    if name == FLAG:
        return "flag_sentinel_-1"
    if name.endswith(DISTANCE):
        return f"distance_sentinel_{batch_data.SENTINEL}"
    return "int"


def _feature(name, actions):
    if name.startswith(LEGAL):
        if name[len(LEGAL):] not in actions:
            raise ValueError(f"menu feature {name!r} names no model action")
        return "legal", name[len(LEGAL):]
    if name.startswith(MISSING):
        raw = name[len(MISSING):]
        if _sentinel(raw) == "int":
            raise ValueError(f"indicator {name!r} has no sentinel input")
        return "missing", raw
    return "raw", name


def describe(model: dict) -> dict:
    features, actions = student._parse(model)[:2]
    if FEATURE_GOALS + len(features) > LEGAL_GOALS or LEGAL_GOALS + len(actions) > RESULT_GOAL:
        raise ValueError("model does not fit the Goal layout")
    rows, raw = [], {}
    for i, name in enumerate(features):
        kind, source = _feature(name, actions)
        rows.append(dict(goal=FEATURE_GOALS + i, name=name, kind=kind, source=source))
        if kind != "legal":
            raw.setdefault(source, _sentinel(source))
    counts = {k: sum(r["kind"] == k for r in rows) for k in ("raw", "missing", "legal")}
    kinds = sorted(set(raw.values()))
    return dict(schema=student.SCHEMA, topic=model["topic"],
                feature_goals=FEATURE_GOALS, legal_goals=LEGAL_GOALS, result_goal=RESULT_GOAL,
                features=rows,
                actions=[dict(goal=LEGAL_GOALS + j, name=a) for j, a in enumerate(actions)],
                counts=counts,
                raw_inputs=[dict(name=n, kind=raw[n]) for n in sorted(raw)],
                raw_input_kinds={k: sum(v == k for v in raw.values()) for k in kinds})


def _value(value, where):
    if type(value) is not int:
        raise TypeError(f"{where} must be a plain int, got {type(value).__name__}")
    if not -LIMIT <= value <= LIMIT:
        raise ValueError(f"{where}={value} is outside +-2**24 (int32 and exact float32)")
    return value


class Encoder:
    """Parse and check a model once, then encode many observations."""

    def __init__(self, model: dict):
        self.description = describe(model)
        self._shape = dict(features=[r["name"] for r in self.description["features"]],
                           actions=[a["name"] for a in self.description["actions"]])
        self._needed = [r["name"] for r in self.description["raw_inputs"]]

    def encode(self, x: dict, legal: list[str]) -> dict[int, int]:
        if type(x) is not dict:
            raise TypeError(f"x must be a dict, got {type(x).__name__}")
        for key, value in x.items():
            if type(key) is not str or not key or key.startswith((LEGAL, MISSING)):
                raise ValueError(f"x key {key!r} must be a raw name without can_/missing_")
            _value(value, f"x[{key!r}]")
        absent = [k for k in self._needed if k not in x]
        if absent:
            raise ValueError(f"x lacks raw inputs {absent}; missing data is never zero")
        if type(legal) is not list or any(type(a) is not str or not a for a in legal):
            raise TypeError("legal must be a list of non-empty str")
        if len(set(legal)) != len(legal):
            raise ValueError("legal repeats an action")
        data = batch_data.transformed(self._shape, x, legal)
        out = {FEATURE_GOALS + i: _value(data[k], f"feature {k!r}")
               for i, k in enumerate(self._shape["features"])}
        for j, action in enumerate(self._shape["actions"]):
            out[LEGAL_GOALS + j] = int(action in legal)
        return out


def encode(model: dict, x: dict, legal: list[str]) -> dict[int, int]:
    return Encoder(model).encode(x, legal)
