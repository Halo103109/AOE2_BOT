"""Read-only access to the sealed knight study policies for later multi-step search.

Verifies pinned digests before parsing anything, never executes saved code, never
reads training examples, branch logs or world state, and refuses to fall back to
other weights. Rule baselines work without weights; the trees need the local run.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys

from .archive import PLANS, ROOT, encoded, stamp, validate
from .learner import predict

# Digests of the sealed study (study-v1.json, verification-v1.json). Code and
# manifests must agree, so editing either one alone cannot redirect the loader.
PINS = dict(
    plan="46e10b0edd1e4bebdee01c17c9dcc5c08793886f7a1a72861cdf5680748704be",
    summary="c9813c945e6ae252feeac793a97a1113e5357690cbd2564ae0349ed49964c88b",
    model="6b494deeb60327aa46a087a937f84af1dd1322d5266c19d7b26df15a8d5d02bb",
    shuffled="ca7c7801eb52c99a970f0be31f9e325bf34604759fa27f34f675cbef9b3376aa",
    lock="f9b74f5f2bd1f970e0d5e42653b200770424b3998cd185ea0527185e5c017f1e",
    examples="8b237b181d5d11f99ce91291c9449b6e95ed8ef9d289c96c48a292a0c2e2b5fc",
    environment="1d9014859a26e7240e0d6a49f64b0db3f00d5c8e648fa76e421da9d4d717dff8",
    rules="f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4",
    engine="052711ba72f876b55f5848a875ba20e8b5c508d6",
)
ACTIONS = ("front", "raid", "withdraw")
TREES = ("clone", "shuffled")
RULES = ("manual", "blind", "withdraw")
POLICIES = TREES + RULES
DEFAULT_RUN = ROOT / "build/study-inputs/tactical-clone-study-01"
FILES = dict(lock="fit/lock.json", environment="environment.json",
             model="fit/model.json", shuffled="fit/shuffled.json")
FAR = 512  # tactics.vector reports 128 tiles, in quarter tiles, when nothing is known
COUNTS = ("riders", "workers", "spears", "pikes", "worker_range", "spear_range",
          "tc_range")
MAX_BYTES = 1 << 20


class Unavailable(RuntimeError):
    """The sealed weights are not on this machine. Never substitute others."""


def _json(raw):
    def reject(token):
        raise ValueError(f"non-finite JSON constant {token}")
    return json.loads(raw, parse_constant=reject)


def _pinned(path, digest):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular file: {path.name}")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"oversized file: {path.name}")
    raw = path.read_bytes()
    if stamp(raw) != digest:
        raise ValueError(f"digest mismatch for {path.name}")
    return _json(raw)


def study(root=ROOT):
    """Load the preregistered plan after checking it against both sealed manifests."""
    base = Path(root) / PLANS
    plan = _json((base / "study-plan-v1.json").read_bytes())
    summary = _json((base / "study-v1.json").read_bytes())
    proof = _json((base / "verification-v1.json").read_bytes())
    cli = proof["cli"]["before_holdout"]
    observed = dict(
        plan=[stamp(encoded(plan)), summary["plan_sha256"], proof["preregistration"]],
        summary=[stamp(encoded(summary)), proof["public_summary_logical_sha256"]],
        model=[summary["model_sha256"], cli["model_sha256"]],
        shuffled=[summary["training"]["shuffled_weights"], cli["control_sha256"]],
        lock=[cli["lock_sha256"]],
        examples=[summary["examples_sha256"], cli["train_examples_sha256"]],
        environment=[summary["environment"]],
        rules=[summary["rules"]],
        engine=[summary["engine"]],
    )
    for key, values in observed.items():
        if any(v != PINS[key] for v in values):
            raise ValueError(f"sealed manifest drift: {key}")
    validate(plan)
    if plan["phase"] != "study" or tuple(plan["actions"]) != ACTIONS:
        raise ValueError("unexpected phase or action order")
    if not set(POLICIES) <= set(plan["policies"]):
        raise ValueError("plan lacks a frozen policy")
    return plan


def _tree(model, plan):
    if set(model) != {"features", "actions", "root"}:
        raise ValueError("unexpected model fields")
    if model["actions"] != list(ACTIONS):
        raise ValueError("model action order differs from the plan")
    if model["features"] != plan["features"]:
        raise ValueError("model feature order differs from the plan")
    learner = plan["learner"]
    leaf_keys = {"predict", "samples", "counts"}
    split_keys = leaf_keys | {"split", "threshold", "gain", "left", "right"}

    def walk(node, depth):
        if set(node) not in (leaf_keys, split_keys):
            raise ValueError("unexpected tree node fields")
        counts, n = node["counts"], node["samples"]
        if (type(n) is not int or n < learner["min_leaf"] or not set(counts) <= set(ACTIONS)
                or any(type(c) is not int or c < 1 for c in counts.values())
                or sum(counts.values()) != n
                or node["predict"] != max(ACTIONS, key=lambda a: counts.get(a, 0))):
            raise ValueError("inconsistent tree node")
        if "split" not in node:
            return
        t = node["threshold"]
        if (depth >= learner["max_depth"] or node["split"] not in plan["features"]
                or type(t) not in (int, float) or not isfinite(t)):
            raise ValueError("invalid tree split")
        walk(node["left"], depth + 1)
        walk(node["right"], depth + 1)
        if node["left"]["samples"] + node["right"]["samples"] != n:
            raise ValueError("children do not partition their parent")

    walk(model["root"], 0)


@dataclass(frozen=True)
class Frozen:
    plan: dict
    models: dict
    digests: dict
    run: str
    official: bool


def load(run=DEFAULT_RUN, *, pins=None, root=ROOT):
    """Verify and load both trees. Tests may pass other pins; the result says so."""
    plan = study(root)
    official = pins is None
    pins = PINS if official else pins
    run = Path(run)
    missing = [p for p in FILES.values() if not (run / p).exists()]
    if missing:
        raise Unavailable(f"sealed study weights are not on this machine: {run} lacks "
                          + ", ".join(missing))
    got = {k: _pinned(run / p, pins[k]) for k, p in FILES.items()}
    lock, env = got["lock"], got["environment"]
    if (lock.get("weights") != pins["model"] or lock.get("inputs") != pins["examples"]
            or lock.get("environment") != pins["environment"]
            or lock.get("train", {}).get("shuffled_weights") != pins["shuffled"]):
        raise ValueError("lock does not bind these weights")
    if env.get("phase") != "study" or env.get("revision") != PINS["engine"]:
        raise ValueError("weights come from another phase or simulator")
    for name in ("model", "shuffled"):
        _tree(got[name], plan)
    return Frozen(plan, dict(clone=got["model"], shuffled=got["shuffled"]),
                  {k: pins[k] for k in FILES}, str(run), official)


def features(x, plan):
    """Validate one seat's public feature vector, exactly as tactics.vector builds it."""
    if not isinstance(x, dict) or set(x) != set(plan["features"]):
        raise ValueError("expected exactly the public features " + ", ".join(plan["features"]))
    if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in x.values()):
        raise ValueError("features must be finite non-negative numbers")
    if any(type(x[k]) is not int for k in COUNTS):
        raise ValueError("counts and ranges must be integers")
    ranges = ("worker_range", "spear_range", "tc_range")
    if any(x[k] > FAR for k in ranges):
        raise ValueError("range beyond the 'not seen' sentinel")
    riders = x["riders"]
    if (x["pikes"] > x["spears"]
            or x["spears_per_rider"] != round(x["spears"] / max(1, riders), 4)
            or (x["workers"] == 0 and x["worker_hp"])
            or (riders == 0 and (x["mean_hp"] or any(x[k] != FAR for k in ranges)))
            or (riders > 0 and (not x["mean_hp"]
                                or (x["workers"] == 0) != (x["worker_range"] == FAR)
                                or (x["spears"] == 0) != (x["spear_range"] == FAR)))):
        raise ValueError("internally inconsistent observation")
    return {k: x[k] for k in plan["features"]}


def view_features(view, seat, plan, previous_hp=None):
    """Build features from the seat's own View only; refuse another seat's View."""
    if type(seat) is not int or seat < 1:
        raise ValueError("seat must be a positive player number")
    for field in ("owner", "allies", "own", "visible", "memory"):
        if not hasattr(view, field):
            raise ValueError("expected a sim View")
    if view.owner != seat or seat not in view.allies:
        raise ValueError(f"View belongs to seat {view.owner}, not {seat}")
    if previous_hp is not None and (type(previous_hp) not in (int, float)
                                    or not isfinite(previous_hp) or previous_hp < 0):
        raise ValueError("previous_hp must be a finite non-negative total")
    from .tactics import vector
    return features(vector(view, previous_hp, plan["roles"]), plan)


def layout_split(layout, plan):
    """train, holdout or unregistered. Any holdout id, seed or geometry is holdout."""
    if isinstance(layout, str):
        probe = (layout, None, None)
    elif isinstance(layout, (list, tuple)) and len(layout) == 9:
        probe = (layout[0], layout[1], tuple(layout[2:7]))
    else:
        raise ValueError("layout must be an id or a 9-column layout row")

    def hits(split):
        return [row for row in plan[split]["layouts"]
                if any(a == b for a, b in zip(probe, (row[0], row[1], tuple(row[2:7])))
                       if a is not None)]

    if hits("diagnostics"):
        return "holdout"
    rows = hits("train")
    if not rows:
        return "unregistered"
    if isinstance(layout, str) or list(layout) in rows:
        return "train"
    raise ValueError("layout mixes registered training families")


def trainable(layout, plan):
    """Only registered training layouts may feed new training rows."""
    split = layout_split(layout, plan)
    if split != "train":
        raise ValueError(f"{split} layout must not enter training")


def _leaf(model, x):
    node, path = model["root"], ""
    while "split" in node:
        side = "left" if x[node["split"]] <= node["threshold"] else "right"
        node, path = node[side], path + side[0].upper()
    return node, path


def query(x, plan, bundle=None, policies=POLICIES, layout=None):
    """Comparable outputs in ACTIONS order. Trees report leaf label shares, rules one-hot."""
    from .tactics import decide
    x = features(x, plan)
    if stamp(encoded(plan)) != PINS["plan"]:
        raise ValueError("query needs the sealed plan")
    unknown = [p for p in policies if p not in POLICIES]
    if unknown or not policies:
        raise ValueError("unknown policy: " + ", ".join(map(str, unknown)))
    legal = list(ACTIONS) if x["riders"] else []
    out = dict(schema="tactical-clone.frozen-query.v1", actions=list(ACTIONS), legal=legal,
               features=x, coverage=None if layout is None else layout_split(layout, plan),
               weights=None if bundle is None else dict(bundle.digests, official=bundle.official),
               policies={}, unavailable={})
    for name in policies:
        if name in TREES and bundle is None:
            out["unavailable"][name] = "sealed weights not loaded"
            continue
        if not legal:
            out["policies"][name] = dict(action=None, scores=None, basis="no riders to command")
            continue
        if name in RULES:
            action = decide(name, x)
            out["policies"][name] = dict(action=action, basis="rule one-hot",
                                         scores=[float(a == action) for a in ACTIONS])
            continue
        model = bundle.models[name]
        if stamp(encoded(model)) != bundle.digests["model" if name == "clone" else "shuffled"]:
            raise ValueError(f"{name} weights changed after verification")
        node, path = _leaf(model, x)
        action = decide(name, x, model)
        if action != node["predict"] or action != predict(model, x):
            raise ValueError("tree walk disagrees with the frozen predictor")
        out["policies"][name] = dict(
            action=action, basis="leaf training-label share", leaf=path or "root",
            support=node["samples"],
            scores=[round(node["counts"].get(a, 0) / node["samples"], 6) for a in ACTIONS])
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=DEFAULT_RUN, help="sealed run directory")
    cli.add_argument("--features", help="JSON object of the 11 public features")
    cli.add_argument("--layout", help="layout id, to report train/holdout/unregistered")
    args = cli.parse_args(argv)
    plan = study()
    report = dict(schema="tactical-clone.frozen-status.v1", plan=PINS["plan"],
                  expected=dict((k, PINS[k]) for k in FILES), run=str(args.run))
    bundle, code = None, 0
    try:
        bundle = load(args.run)
        report["weights"] = "verified"
    except Unavailable as e:
        report["weights"], report["reason"], code = "unavailable", str(e), 3
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        report["weights"], report["reason"], code = "invalid", f"{type(e).__name__}: {e}", 1
    if args.features is not None:
        try:
            report["query"] = query(_json(args.features), plan, bundle, layout=args.layout)
        except ValueError as e:
            report["query_error"], code = str(e), 1
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
