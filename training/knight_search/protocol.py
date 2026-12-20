"""Fixed external inputs and a reproducible, split-specific case inventory."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from sim import Rules
from training.tactical_clone import frozen_policy as fp, search_layouts as layouts
from training.tactical_clone import search_policy as policy
from training.tactical_clone.archive import ROOT, encoded, stamp

PLAN = ROOT / "experiments/knight-search/plan-v1.json"
PLAN_HASH = "8b1ba07bcbecc7422bfd0d97601466f7742369efd599b94142b3dca070746faf"
ENGINE = "c46dce3bb30f85e087fafcfbdc06113034508c64cab78e5586a37f1f1797e3a1"
RUN = ROOT / "build/study-inputs/knight-search-01"
PURPOSE = dict(train="train", validation="tune", final="final")


def require(condition, what):
    if not condition:
        raise ValueError(what)


def plan():
    p = json.loads(PLAN.read_bytes())
    require(stamp(encoded(p)) == PLAN_HASH, "unregistered plan")
    for key, value in (
        ("warmstart_plan_sha256", fp.PINS["plan"]),
        ("warmstart_examples_sha256", fp.PINS["examples"]),
        ("rules_sha256", fp.PINS["rules"]), ("action_order", list(fp.ACTIONS)),
        ("buckets", policy.NAMES), ("prior_score", policy.BASE), ("delta_bound", policy.LIMIT),
        ("action_tie", ["prior", *policy.TIE]),
    ):
        require(p[key] == value, f"protocol changed at {key}")
    return p


def source_id(base, paths):
    return stamp(encoded({p.relative_to(base).as_posix(): stamp(p.read_text(encoding="utf8").encode())
                          for p in paths}))


def verify_engine():
    # The digest is line-ending independent, and does not require .git on a training host.
    paths = [f for f in (ROOT / "sim").rglob("*.py")
             if "tests" not in f.relative_to(ROOT).parts]
    require(source_id(ROOT, paths) == ENGINE, "use the preregistered simulator source")
    require(Rules.load().fingerprint == plan()["rules_sha256"], "wrong unit data")


def generator_id():
    """Bind data to the files that actually produced the counterfactuals."""
    base = Path(__file__).parent
    sources = [base / name for name in ("protocol.py", "corpus.py", "tree.py", "shards.py")]
    sources += [base.parent / "tactical_clone" / (name + ".py") for name in
                ("battle", "tactics", "search_layouts", "frozen_policy", "archive")]
    return stamp(encoded([PLAN_HASH, ENGINE, source_id(ROOT, sources)]))


def groups(split, *, final_lock=None):
    p = plan()
    if split == "smoke":
        # Neither train nor validation uses any of these historical pilot layouts.
        rows = layouts.legacy()[1]["pilot"]
        require([r[0] for r in rows] == p["smoke"]["layouts"], "unknown pilot layouts")
        return [dict(family=r[0], rows=[r], split=split) for r in rows]
    require(split in PURPOSE, "unknown split")
    if split == "final":
        require(final_lock == p["layouts_sha256"], "final needs a committed selection")
    panel = layouts.generate()
    require(panel["fingerprint"] == p["layouts_sha256"], "unregistered layouts")
    allowed = layouts.rows(panel, PURPOSE[split], commit=final_lock)
    selected = [f for f in panel["families"] if f["split"] == split]
    require(len(selected) == p["groups"][split] and all(
        len(f["rows"]) == p["rows_per_family"] for f in selected), "layout grouping")
    require([r for f in selected for r in f["rows"]] == allowed, "split leak")
    return selected


def scenarios(group):
    """The two signed variants of a family stay in one statistical unit."""
    p = plan()
    cfg = p["smoke"] if group["split"] == "smoke" else p
    conditions = cfg.get("conditions") or list(product(p["guards"], p["forts"]))
    for (i, row), riders, cond, reverse in product(enumerate(group["rows"]), cfg["riders"],
                                                  conditions, p["orientations"]):
        yield dict(layout=group["family"], row=row, riders=riders, condition=list(cond),
                   variant=f"{i}-{cond[0]}-{cond[1]}", reverse=reverse)
