"""Portable, training-only preprocessing shared by the Colab run and local evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

from . import student

HERE = Path(__file__).resolve().parents[2]
PLAN = HERE / "experiments" / "apprentice-parallel-v1.json"
PANELS = ("train", "validation")
KINDS = {"camp": ("E03", "E04"), "battle": ("cavalry", "siege", "naval")}
SENTINEL = 99_999


def raw(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf8")


def digest(value):
    return sha256(raw(value)).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plan():
    cfg = json.loads(PLAN.read_bytes())
    require(cfg["schema"] == "apprentice.parallel.v1" and
            cfg["topics"] == [s for names in KINDS.values() for s in names] and
            len(set(cfg["seeds"])) == len(cfg["seeds"]) > 0 and
            cfg["restart_step"] < cfg["pilot_steps"] < cfg["steps"] and
            cfg["steps"] % cfg["checkpoint"] == cfg["checkpoint"] % cfg["interval"] == 0
            and cfg["compute"] == "float64", "unsupported experiment settings")
    return cfg


def development(root, kind, split, cfg):
    """A deliberately narrow reader. No discovery, no final data, no evidence files."""
    require(kind in KINDS and split in PANELS, "only development data may be used")
    path = Path(root) / (split + ".json")
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 80 << 20,
            "invalid development panel")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == cfg["development"][kind][split], "panel fingerprint mismatch")
    rows = json.loads(data)
    require({r["topic"] for r in rows} == set(KINDS[kind]), "wrong curriculum")
    return rows


def expand(x, legal, actions):
    """Replace missing distances by zero plus a flag. The flag never uses a label."""
    out = {}
    for name, value in x.items():
        require(type(value) is int, "features must be integers")
        if (name.endswith(("_dist_ct", "_margin_ct", "_path_margin", "_spear_gap"))
                or name == "eco_path_in_fire"):
            absent = value == (-1 if name == "eco_path_in_fire" else SENTINEL)
            out["missing_" + name] = int(absent)
            value = 0 if absent else value
        out[name] = value
    out.update(("can_" + a, int(a in legal)) for a in actions)
    return out


def _stats(rows, actions):
    first = set(rows[0]["x"])
    data = []
    for row in rows:
        require(set(row["x"]) == first, "inconsistent training fields")
        data.append(expand(row["x"], row["legal"], actions))
    cols, means, scales = [], [], []
    for key in sorted(data[0]):
        col = [x[key] for x in data]
        if min(col) == max(col):
            continue
        avg = math.fsum(col) / len(col)
        sd = math.sqrt(math.fsum((a-avg)**2 for a in col) / len(col))
        cols.append(key)
        means.append(avg)
        scales.append(max(sd, 0.05))
    require(cols, "no varying features")
    return cols, means, scales


def transformed(model, x, legal):
    expanded = expand(x, legal, model["actions"])
    return {k: expanded[k] for k in model["features"]}


def choose(model, x, legal):
    """Use the intersection on a new menu. With no known action preserve current order."""
    known = [a for a in legal if a in model["actions"]]
    if not known:
        require("keep" in legal, "no trained or safe action")
        return "keep"
    return student.predict(model, transformed(model, x, legal), known)


def _pack(rows, header):
    actions, cols = header["actions"], header["features"]
    xv, y, mask, groups = [], [], [], []
    gmap = {g: i for i, g in enumerate(sorted({r["group"] for r in rows}))}
    for row in rows:
        menu, target = row["legal"], row["label"]
        require(row["topic"] == header["topic"] and sorted(row["x"]) == header["raw_fields"]
                and target in menu and len(menu) == len(set(menu)) and set(menu) <= set(actions),
                "incompatible row, menu or label")
        data = transformed(header, row["x"], menu)
        xv.append([data[k] for k in cols])
        y.append(actions.index(target))
        mask.append(sum(1 << actions.index(a) for a in menu))
        groups.append(gmap[row["group"]])
    return dict(x=xv, y=y, mask=mask, groups=groups)


def pack_topic(train, validation):
    require(train and validation, "empty topic")
    require({r["group"] for r in train}.isdisjoint(r["group"] for r in validation), "group leakage")
    actions = sorted({a for row in train for a in row["legal"]})
    cols, means, scales = _stats(train, actions)
    require(len(cols) <= student.MAX_F and len(actions) <= 31, "topic exceeds portable dimensions")
    header = dict(topic=train[0]["topic"], features=cols, mean=means, scale=scales,
                  actions=actions, raw_fields=sorted(train[0]["x"]))
    return dict(header, train=_pack(train, header), validation=_pack(validation, header))


def pack(camp, battle):
    cfg, topics = plan(), {}
    for name, root in (("camp", camp), ("battle", battle)):
        tr, va = [development(root, name, k, cfg) for k in PANELS]
        require({r["group"] for r in tr}.isdisjoint(r["group"] for r in va), "shared layout")
        for topic in KINDS[name]:
            topics[topic] = pack_topic(*[[r for r in p if r["topic"] == topic] for p in (tr, va)])
    return dict(plan=digest(cfg), topics=topics)


def probabilities(panel, cap):
    """A layout has fixed mass. Give rare labels extra weight only within each layout."""
    labels = Counter(panel["y"])
    weights = [min(cap, math.sqrt(max(labels.values()) / labels[y])) for y in panel["y"]]
    sums = defaultdict(float)
    for g, w in zip(panel["groups"], weights, strict=True):
        sums[g] += w
    return [w / sums[g] / len(sums) for g, w in zip(panel["groups"], weights, strict=True)]


def scores(panel, pred, losses, minimum):
    """Group accuracy and pooled recall. Selection excludes labels with very little support."""
    label, correct, sizes, hits = Counter(), Counter(), Counter(), Counter()
    for g, y, m, p in zip(panel["groups"], panel["y"], panel["mask"], pred, strict=True):
        require(p >= 0 and m & (1 << p), "unmasked prediction")
        sizes[g] += 1
        hits[g] += int(y == p)
        label[y] += 1
        correct[y] += int(y == p)
    recall = [correct[a] / n for a, n in label.items() if n >= minimum]
    require(recall and len(losses) == len(pred) and all(math.isfinite(z) for z in losses),
            "invalid validation support or loss")
    accuracy = math.fsum(hits[g] / n for g, n in sizes.items()) / len(sizes)
    macro = math.fsum(recall) / len(recall)
    return dict(group_accuracy=accuracy, recall=macro, qualified=len(recall),
                all_recall=math.fsum(correct[a]/n for a, n in label.items()) / len(label),
                loss=math.fsum(losses) / len(pred), objective=0.5*(accuracy + macro))


def rank(rec):
    return rec["objective"], rec["group_accuracy"], -rec["loss"], -rec["step"], -rec["seed"]
