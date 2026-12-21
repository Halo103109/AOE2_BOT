"""Majority and legal-action-mask baselines for one apprentice topic.

Pure-JSON model fit per topic on training rows (five-key dicts: topic, group,
x -> plain ints, legal -> distinct actions, label in legal).  Each group weighs
1 total, split equally across its rows.  predict(model, legal, *, mask_only=False)
ignores input/menu order; ties (including unseen menus) take earliest str.
"""
from collections import Counter
from fractions import Fraction
from math import lcm
import re

KIND, VERSION = "apprentice-baselines", 1
ROW = frozenset(("topic", "group", "x", "legal", "label"))
MODEL = frozenset(("kind", "version", "topic", "groups", "global", "by_mask"))
FORBIDDEN = frozenset(("group", "map", "seed", "seat", "slot", "object", "obj",
                       "id", "uid", "label", "action", "legal", "topic"))
_TOKEN = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|[0-9]+")
_CACHE = {}


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _text(v):
    return isinstance(v, str) and bool(v.strip())


def _legal(legal):
    _need(isinstance(legal, list) and bool(legal) and all(map(_text, legal))
          and len(set(legal)) == len(legal), "legal must list distinct non-empty action strings")


def _support(items, allowed=None):
    _need(isinstance(items, list) and bool(items), "malformed model")
    seen, ranked = {}, []
    for entry in items:
        _need(isinstance(entry, list) and len(entry) == 2 and _text(entry[0])
              and isinstance(entry[1], str), "malformed model")
        try:
            w = Fraction(entry[1])
        except (ValueError, ZeroDivisionError):
            raise ValueError("malformed model") from None
        a = entry[0]
        _need(w > 0 and str(w) == entry[1] and a not in seen and (allowed is None or a in allowed),
              "malformed model")
        seen[a] = w
        ranked.append((w, a))
    _need(ranked == sorted(ranked, key=lambda t: (-t[0], t[1])), "malformed model")
    return seen


def fit(rows):
    """Return a JSON-serializable majority and legal-mask baseline for one topic."""
    _need(isinstance(rows, list) and bool(rows), "need a non-empty list of rows")
    topic, features, sizes = None, None, Counter()
    for r in rows:
        _need(isinstance(r, dict) and r.keys() == ROW, "row needs exactly five keys")
        _need(_text(r["topic"]) and _text(r["group"]), "topic and group must be non-empty strings")
        x = r["x"]
        _need(isinstance(x, dict) and bool(x) and all(_text(k) and type(v) is int for k, v in x.items()),
              "x must map feature names to plain ints")
        for k in x:
            _need(not FORBIDDEN.intersection(t.lower() for t in _TOKEN.findall(k)), f"forbidden feature: {k!r}")
        _legal(r["legal"])
        _need(isinstance(r["label"], str) and r["label"] in r["legal"], "label must be legal")
        if topic is None:
            topic, features = r["topic"], set(x)
        _need(r["topic"] == topic and x.keys() == features, "topic or feature set mismatch")
        sizes[r["group"]] += 1
    unit, glob, by_mask = lcm(*sizes.values()), Counter(), {}
    for r in rows:
        w = unit // sizes[r["group"]]
        glob[r["label"]] += w
        by_mask.setdefault(tuple(sorted(r["legal"])), Counter())[r["label"]] += w
    rank = lambda c: [[a, str(Fraction(w, unit))] for a, w in sorted(c.items(), key=lambda t: (-t[1], t[0]))]
    return {"kind": KIND, "version": VERSION, "topic": topic, "groups": len(sizes), "global": rank(glob),
            "by_mask": [{"legal": list(m), "support": rank(by_mask[m])} for m in sorted(by_mask)]}


def check(model):
    """Raise ValueError unless model is a well-formed baseline from fit; return it."""
    _need(isinstance(model, dict) and model.keys() == MODEL and model["kind"] == KIND
          and type(model["version"]) is int and model["version"] == VERSION and _text(model["topic"])
          and type(model["groups"]) is int and model["groups"] >= 1, "malformed model")
    glob = _support(model["global"])
    _need(sum(glob.values(), Fraction(0)) == model["groups"], "malformed model")
    _need(isinstance(model["by_mask"], list) and bool(model["by_mask"]), "malformed model")
    prev, pooled = None, {}
    for e in model["by_mask"]:
        _need(isinstance(e, dict) and e.keys() == {"legal", "support"}, "malformed model")
        _legal(e["legal"])
        _need(e["legal"] == sorted(e["legal"]) and (prev is None or prev < e["legal"]), "malformed model")
        prev = e["legal"]
        for a, w in _support(e["support"], set(prev)).items():
            pooled[a] = pooled.get(a, Fraction(0)) + w
    _need(pooled == glob, "malformed model")
    return model


def predict(model, legal, *, mask_only=False):
    """Pick one legal action from global or same-mask frequency; ties take earliest str."""
    _need(type(mask_only) is bool, "mask_only must be a bool")
    _legal(legal)
    _need(isinstance(model, dict) and type(model.get("version")) is int and type(model.get("groups")) is int, "malformed model")
    key = repr(model)
    if (cached := _CACHE.get(key)) is None:
        check(model)
        cached = (tuple(a for a, _ in model["global"]),
                  {tuple(e["legal"]): e["support"][0][0] for e in model["by_mask"]})
        if len(_CACHE) >= 16:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = cached
    if mask_only and (hit := cached[1].get(tuple(sorted(legal)))) is not None:
        return hit
    allowed = set(legal)
    return next((a for a in cached[0] if a in allowed), min(legal))
