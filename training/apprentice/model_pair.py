"""Compare two same-spec apprentice MLPs (apprentice.mlp.v1) on the same teaching rows.

Built for checking that a model trained alone and one trained in a parallel batch are
interchangeable. Pure stdlib, no disk access. Row labels are validated, never used:
actions come from the models, groups from the rows, and there is no pass/fail verdict.
Differences are exact (Fraction) before conversion to float.
"""
from fractions import Fraction

from training.apprentice import student

SCHEMA = "apprentice.model_pair.v1"
META = ("schema", "topic", "features", "actions")
LAYERS = ("mean", "scale", "w1", "b1", "w2", "b2")
ROW_KEYS = frozenset(("topic", "group", "x", "legal", "label"))
CLOSE = 1e-5  # a disagreement is "close" when either model ranks the two picks within this


def _gap(a, b, where):
    try:
        return float(abs(Fraction(a) - Fraction(b)))
    except OverflowError:
        raise OverflowError(f"{where} difference does not fit in a float") from None


def _flat(value, name):
    return [v for row in value for v in row] if name in ("w1", "w2") else value


def _check_pair(left, right):
    student.check(left)
    student.check(right)
    for key in META:
        if left[key] != right[key]:
            raise ValueError(f"models differ in {key}: {left[key]!r} vs {right[key]!r}")
    if len(left["w1"]) != len(right["w1"]):
        raise ValueError(f"hidden sizes differ: {len(left['w1'])} vs {len(right['w1'])}")


def _check_row(row, i, topic):
    if type(row) is not dict:
        raise TypeError(f"rows[{i}] must be a dict, got {type(row).__name__}")
    if set(row) != ROW_KEYS:
        raise ValueError(f"rows[{i}] keys must be exactly {sorted(ROW_KEYS)}")
    if type(row["topic"]) is not str or row["topic"] != topic:
        raise ValueError(f"rows[{i}] topic must be {topic!r}")
    if type(row["group"]) is not str or not row["group"]:
        raise ValueError(f"rows[{i}] group must be a non-empty string")
    if type(row["legal"]) is not list:
        raise TypeError(f"rows[{i}] legal must be a list")
    if type(row["label"]) is not str or row["label"] not in row["legal"]:
        raise ValueError(f"rows[{i}] label must be one of its legal actions")


def compare(left, right, rows):
    """Return a JSON-ready dict describing how far apart two models are on rows."""
    _check_pair(left, right)
    if type(rows) is not list:
        raise TypeError(f"rows must be a list, got {type(rows).__name__}")
    if not rows:
        raise ValueError("rows must not be empty")
    layers = {
        name: max(_gap(a, b, name) for a, b in zip(_flat(left[name], name), _flat(right[name], name)))
        for name in LAYERS
    }
    groups, split, worst = set(), set(), 0.0
    count = dict.fromkeys(("disagree", "close", "tie", "wide", "single"), 0)
    for i, row in enumerate(rows):
        _check_row(row, i, left["topic"])
        x, legal = row["x"], row["legal"]
        pick_l, pick_r = student.predict(left, x, legal), student.predict(right, x, legal)
        sl, sr = student.scores(left, x), student.scores(right, x)
        worst = max([worst] + [_gap(sl[a], sr[a], "logit") for a in legal])
        groups.add(row["group"])
        count["single"] += len(legal) == 1
        if pick_l == pick_r:
            continue
        split.add(row["group"])
        count["disagree"] += 1
        margin = min(Fraction(sl[pick_l]) - Fraction(sl[pick_r]),
                     Fraction(sr[pick_r]) - Fraction(sr[pick_l]))
        count["tie"] += margin == 0
        count["close" if margin <= CLOSE else "wide"] += 1
    return {
        "schema": SCHEMA,
        "topic": left["topic"],
        "hidden": len(left["w1"]),
        "rows": len(rows),
        "groups": len(groups),
        "identical": all(v == 0 for v in layers.values()),
        "max_param_diff": layers,
        "max_legal_logit_diff": worst,
        "disagree_rows": count["disagree"],
        "disagree_groups": len(split),
        "close_margin": CLOSE,
        "close_disagreements": count["close"],
        "tie_disagreements": count["tie"],
        "wide_disagreements": count["wide"],
        "single_legal_rows": count["single"],
    }
