"""Score pre-committed E03/E04 camp choices against frozen three-arm evidence.

``summarize(items, choices)`` never calls a policy and never returns evidence to one:
``choices`` (one legal action per item, fixed before evidence is seen) is frozen
first, then every item's ``evidence.original`` is checked and replayed.  Each
group weighs the same; samples weigh the same inside a group.  Values are
``weights . net_vs_none`` in food/wood/gold/stone order with food and wood at 1
and the ore (gold, stone) weight at 0.5, 1 or 2; weight 1 is the teacher's 1:1
score.  Labels are the most conservative arm within ``tie_margin`` of the best
1:1 score, so a label can lose to another arm: ``label_*`` fields report that gap.
Only the standard library is used; nothing here asserts real game strength.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

SCHEMA = "apprentice.camp_score.v1"
ARMS = ("none", "immediate", "delayed")  # camp_teacher.LEGAL
PREFERENCE = ("none", "delayed", "immediate")  # camp_teacher.PREFERENCE
KEYS = ("food", "wood", "gold", "stone")
TOPIC = {"wood": "E03", "gold": "E04", "stone": "E04"}
ORE_WEIGHTS = {"0.5": Fraction(1, 2), "1": Fraction(1), "2": Fraction(2)}
ROW_KEYS = {"topic", "group", "x", "legal", "label"}


def _int(v):
    return type(v) is int


def _bad(why):
    raise ValueError(why)


def _sample(item):
    if not isinstance(item, dict) or not isinstance(item.get("evidence"), dict):
        _bad("item needs row and evidence")
    row, outer = item.get("row"), item["evidence"]
    if not isinstance(row, dict) or set(row) != ROW_KEYS:
        _bad("invalid row; rows that are None must be filtered out first")
    if (row["topic"] not in ("E03", "E04") or row["legal"] != list(ARMS) or row["label"] not in ARMS
            or not isinstance(row["group"], str) or not row["group"]):
        _bad("invalid row fields")
    ev = outer.get("original")
    if (outer.get("failure") is not None or not isinstance(ev, dict) or ev.get("trainable") is not True
            or ev.get("failure") is not None or ev.get("mirror") is not False or not _int(ev.get("i"))):
        _bad("untrainable or malformed evidence")
    res = ev.get("resource")
    if (TOPIC.get(res) != row["topic"] or ev.get("topic") != row["topic"]
            or ev.get("label") != row["label"] or ev.get("features") != row["x"]):
        _bad("evidence does not match row")
    mirrored = outer.get("mirrored")
    if mirrored is not None and (not isinstance(mirrored, dict) or mirrored.get("label") != row["label"]
                                 or mirrored.get("features") != row["x"]):
        _bad("mirrored evidence does not match row")
    arms = ev.get("arms")
    if not isinstance(arms, dict) or set(arms) != set(ARMS) or not all(isinstance(arms[a], dict) for a in ARMS):
        _bad("evidence needs exactly the three arms")
    net = {}
    for a in ARMS:
        n, s = arms[a].get("net_vs_none"), arms[a].get("score")
        if not isinstance(n, list) or len(n) != 4 or not all(map(_int, n)) or not _int(s):
            _bad(f"{a}: net_vs_none must be four ints and score an int")
        if s != sum(n):
            _bad(f"{a}: score != sum(net_vs_none)")
        net[a] = tuple(n)
    if net["none"] != (0, 0, 0, 0):
        _bad("baseline arm none must have zero net change")
    touched = {KEYS.index("wood"), KEYS.index(res)}
    if any(v for a in ARMS for k, v in enumerate(net[a]) if k not in touched):
        _bad("net change outside wood and the target resource")
    tie = ev.get("tie_margin")
    if not _int(tie) or tie < 0:
        _bad("tie_margin must be a nonnegative int")
    scores = {a: sum(net[a]) for a in ARMS}
    best = max(scores.values())
    label = next(a for a in PREFERENCE if scores[a] >= best - tie)
    dominates = all(all(x >= y for x, y in zip(net[label], net[a])) for a in ARMS)
    if label != row["label"] or ev.get("tie_broken") is not (scores[label] != best) \
            or ev.get("dominates_all") is not dominates:
        _bad("label, tie_broken or dominates_all disagree with net_vs_none")
    return dict(topic=row["topic"], group=row["group"], key=(res, ev["i"]), label=label, net=net, tie=tie)


def _num(f):
    return round(float(f), 6)


def summarize(items, choices):
    """Return a JSON-ready dict scoring ``choices`` (aligned with ``items``) by group."""
    if not isinstance(items, list) or not isinstance(choices, list):
        _bad("items and choices must be lists")
    choices = tuple(choices)  # frozen before any evidence is read
    if not items or len(choices) != len(items):
        _bad("need a nonempty item list and exactly one choice per item")
    if any(type(c) is not str or c not in ARMS for c in choices):
        _bad(f"every choice must be one of {ARMS}")
    samples = [_sample(item) for item in items]
    topics = {s["topic"] for s in samples}
    if len(topics) != 1:
        _bad("items must share one topic (E03 or E04)")
    groups, seen, cases = {}, set(), {}
    for s, c in zip(samples, choices):
        if s["key"] in seen or cases.setdefault(s["key"][1], s["group"]) != s["group"]:
            _bad("duplicate item, or one case split across groups")
        seen.add(s["key"])
        groups.setdefault(s["group"], []).append(dict(s, choice=c))

    def mean(f):
        return sum(Fraction(sum(f(s) for s in ss), len(ss)) for ss in groups.values()) / len(groups)

    def valued(w):
        weights = (1, 1, w, w)

        def val(s, a):
            return sum(x * y for x, y in zip(weights, s["net"][a]))

        def best(s):
            return max(val(s, a) for a in ARMS)

        return dict(
            opportunity_loss=_num(mean(lambda s: best(s) - val(s, s["choice"]))),
            gain_vs_none=_num(mean(lambda s: val(s, s["choice"]) - val(s, "none"))),
            gain_vs_immediate=_num(mean(lambda s: val(s, s["choice"]) - val(s, "immediate"))),
            strict_loss_rate=_num(mean(lambda s: val(s, s["choice"]) < val(s, "none"))),
            suboptimal_rate=_num(mean(lambda s: val(s, s["choice"]) < best(s))),
            label_opportunity_loss=_num(mean(lambda s: best(s) - val(s, s["label"]))),
            label_not_best_rate=_num(mean(lambda s: val(s, s["label"]) < best(s))),
        )

    by_weight = {k: valued(w) for k, w in ORE_WEIGHTS.items()}
    flat = [s for ss in groups.values() for s in ss]
    return dict(
        schema=SCHEMA, topic=topics.pop(), groups=len(groups), samples=len(flat),
        weighting="groups equal; samples equal within a group", resources=list(KEYS),
        action_counts={a: sum(c == a for c in choices) for a in ARMS},
        action_share={a: _num(mean(lambda s, a=a: s["choice"] == a)) for a in ARMS},
        label_counts={a: sum(s["label"] == a for s in flat) for a in ARMS},
        confusion={l: {a: n for a, n in sorted(Counter(s["choice"] for s in flat if s["label"] == l).items())}
                   for l in ARMS},
        label_agreement=_num(mean(lambda s: s["choice"] == s["label"])),
        mean_net=dict(zip(KEYS, (_num(mean(lambda s, k=k: s["net"][s["choice"]][k])) for k in range(4)))),
        equal_value=by_weight["1"],
        by_ore_weight=by_weight,
        label_tolerance=dict(
            tie_margins=sorted({s["tie"] for s in flat}),
            note="label = most conservative arm (none>delayed>immediate) within tie_margin of the best 1:1 "
                 "score, so it is not guaranteed optimal; see label_opportunity_loss and label_not_best_rate",
        ),
    )
