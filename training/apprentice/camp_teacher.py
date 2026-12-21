"""Simulated counterfactual teacher for E03/E04: add a lumber or mining camp.

``get_case(resource, i)`` builds one controlled, threat-free variant for
:func:`tools.sim_camp_payback.run_scenario`.  ``sample(resource, i)`` runs that
tool's three real arms (``none`` / ``immediate`` / ``delayed``) from one shared
audited start and turns the measured banked deltas into a five-key row::

    {"topic", "group", "x", "legal", "label"}

The label is a hindsight choice from the simulator, never a parameter: the
score of an arm is its banked stock delta against ``none`` summed over
resources (cargo in hand never counts).  For a lumber camp this is pure wood.
For a mining camp it is target ore minus wood at a declared 1:1 parity, so the
evidence also says whether the label holds under every positive exchange rate.
Ties: the most conservative arm (``none``, then ``delayed``, then
``immediate``) whose score is within one villager load of the best wins.

Features come only from the owner's decision-time ``World.observe`` view and
public rules (no group, map, seed, seat, object id, terrain, true node state
or future).  A run whose ``immediate`` arm is not built, or whose ``delayed``
arm stops for a reason other than visible depletion, returns ``row=None``.
The caller splits data by whole ``group``; a group binds the three resources
and both mirror directions of one ``i``.
"""
from __future__ import annotations

from math import dist, gcd, prod

from sim import Rules
from tools.sim_camp_payback import (
    ARMS,
    OWNER,
    DepotSpec,
    NodeSpec,
    ScenarioSpec,
    build_initial_world,
    run_scenario,
)

SCHEMA = "apprentice.camp_teacher.v1"
RESOURCES = ("wood", "gold", "stone")
TOPIC = {"wood": "E03", "gold": "E04", "stone": "E04"}
CAMP = {"wood": "lumber_camp", "gold": "mining_camp", "stone": "mining_camp"}
LEGAL = list(ARMS)  # ["none", "immediate", "delayed"]
PREFERENCE = ("none", "delayed", "immediate")  # fixed before any run: cheaper commitment first
HORIZON_S = 300
DELAY_S = 60
CAMP_X, CAMP_Y = 10.0, 14.0  # existing depot of the same kind (unmirrored)

# Mixed-radix case grid; ``i`` is scattered with a stride coprime to its size.
REACH = (5, 8, 11, 14, 17, 20)  # patch centre minus existing camp, tiles
CREW = (3, 4, 5, 6, 8)
AMOUNT = (60, 120, 250, 450)  # per node
RIVAL = ("none", "tc_behind", "tc_patch")  # town centre accepts all resources
START = ("camp", "midway")  # crew start: next to camp 1 or halfway out
NODES = (2, 3)
LATERAL = (-3, 0, 3)
BANK = (100, 180, 320)  # wood in the bank; camp cost is 100 wood in reference rules
DIMS = (REACH, CREW, AMOUNT, RIVAL, START, NODES, LATERAL, BANK)
CASES = prod(map(len, DIMS))  # 12960
STRIDE = 1013
assert gcd(STRIDE, CASES) == 1

LIMITS = (
    "threat-free 48x30 plain map, no enemy, no unit production competing for wood",
    "fixed 300 s value horizon and 60 s delay; other horizons can reverse the label",
    "one shared delay and one site rule from tools.sim_camp_payback, not an optimal plan",
    "synthetic gather rates and soft collision; no claim about real AoE2 strength",
)
_RULES = None


def _rules() -> Rules:
    global _RULES
    if _RULES is None:
        _RULES = Rules.load()
    return _RULES


def _check(resource, i):
    if resource not in RESOURCES:
        raise ValueError(f"resource must be one of {RESOURCES}")
    if type(i) is not int or not 0 <= i < CASES:
        raise ValueError(f"i must be an int in [0, {CASES})")


def params(i: int) -> dict:
    """Decode the observable variant chosen for case ``i`` (resource-independent)."""
    _check("wood", i)
    k = i * STRIDE % CASES
    out = []
    for dim in DIMS:
        k, r = divmod(k, len(dim))
        out.append(dim[r])
    names = ("reach", "crew", "amount", "rival", "start", "nodes", "lateral", "bank")
    return dict(zip(names, out))


def get_case(resource: str, i: int) -> ScenarioSpec:
    """Controlled ``ScenarioSpec`` for ``resource`` (wood/gold/stone) and case ``i``."""
    _check(resource, i)
    p = params(i)
    cx, cy = CAMP_X + p["reach"] + 0.5, CAMP_Y + p["lateral"] + 0.5
    offsets = ((0, 0), (1, 2), (2, -2))[: p["nodes"]]
    nodes = tuple(NodeSpec(resource, (cx + dx, cy + dy), p["amount"]) for dx, dy in offsets)
    depots = [DepotSpec(CAMP[resource], (CAMP_X, CAMP_Y))]
    if p["rival"] == "tc_behind":
        depots.append(DepotSpec("town_center", (CAMP_X - 5, CAMP_Y)))
    elif p["rival"] == "tc_patch":
        # A drop site beside the patch: real delivery competition for camp 2.
        side = 6 if p["lateral"] > 0 else -6  # opposite the scout
        depots.append(DepotSpec("town_center", (round(cx - 1), CAMP_Y + p["lateral"] + side)))
    crew = (CAMP_X + 2.5, CAMP_Y + 0.5) if p["start"] == "camp" else (
        CAMP_X + p["reach"] / 2 + 0.5, CAMP_Y + p["lateral"] / 2 + 0.5)
    stock = [0, 0, 0, 0]
    stock[1] = p["bank"]
    return ScenarioSpec(
        id=f"teach_{resource}_{i}",
        title=f"E03/E04 teaching case {resource} #{i}",
        category="apprentice_camp_teacher",
        camp_kind=CAMP[resource],
        target_resources=(resource,),
        existing_depots=tuple(depots),
        nodes=nodes,
        crew_roles=(resource,) * p["crew"],
        crew_center=crew,
        scout_pos=(cx + 1, cy + (-4 if p["lateral"] > 0 else 4)),
        stock=tuple(stock),
        horizon_s=HORIZON_S,
        delay_s=DELAY_S,
        max_per_node=max(2, -(-p["crew"] // p["nodes"])),
        notes="apprentice camp teacher variant",
    )


def features(resource: str, view, types) -> dict[str, int]:
    """Decision-time features from the owner's own view and public unit types."""
    camp = types[CAMP[resource]]
    workers = [u for u in view.own if u.kind == "villager" and not u.inside]
    depots = [u for u in view.own if u.finished and resource in types[u.kind].accepts]
    patch = [n for n in view.resources if n[1] == resource and n[3] > 0]
    if not workers or not depots or not patch:
        raise ValueError("decision view lacks workers, an accepting depot or a visible patch")
    c = (sum(n[2][0] for n in patch) / len(patch), sum(n[2][1] for n in patch) / len(patch))
    crew = (sum(u.pos[0] for u in workers) / len(workers), sum(u.pos[1] for u in workers) / len(workers))
    hauls = sorted(min(dist(n[2], d.pos) for d in depots) for n in patch)
    amount = sum(n[3] for n in patch)
    x = {
        "workers": len(workers),
        "patch_nodes": len(patch),
        "patch_amount": amount,
        "amount_per_worker": amount // len(workers),
        "haul_min_tenths": round(10 * hauls[0]),
        "haul_max_tenths": round(10 * hauls[-1]),
        "accepting_depots": len(depots),
        "depots_within_8": sum(1 for d in depots if dist(d.pos, c) <= 8),
        "crew_to_patch_tenths": round(10 * dist(crew, c)),
        "spread_tenths": round(10 * max(dist(n[2], c) for n in patch)),
        "cost_wood": camp.cost[1],
        "bank_margin": min((have - need for have, need in zip(view.stock, camp.cost) if need), default=0),
    }
    if TOPIC[resource] == "E04":
        x["stone"] = int(resource == "stone")
    return x


def label_from(scores: dict[str, int], tie: int) -> str:
    """Most conservative arm within ``tie`` of the best measured score."""
    best = max(scores.values())
    return next(a for a in PREFERENCE if scores[a] >= best - tie)


def _weakly_dominates(a, b) -> bool:
    return all(x >= y for x, y in zip(a, b))


def sample(resource: str, i: int, *, mirror: bool = False):
    """Return ``(row, evidence)``; ``row`` is None when the run cannot teach."""
    _check(resource, i)
    if type(mirror) is not bool:
        raise ValueError("mirror must be a bool")
    rules = _rules()
    spec = get_case(resource, i)
    evidence = {
        "schema": SCHEMA,
        "resource": resource,
        "i": i,
        "mirror": mirror,
        "topic": TOPIC[resource],
        "group": f"camp:{i}",
        "case": params(i),
        "horizon_s": HORIZON_S,
        "delay_s": DELAY_S,
        "rules_fingerprint": rules.fingerprint,
        "label_rule": "max banked sum vs none; tie within one villager load -> none>delayed>immediate",
        "limitations": list(LIMITS),
        "trainable": False,
        "failure": None,
    }
    try:
        source, _ = build_initial_world(spec, rules=rules, mirror=mirror)
        x = features(resource, source.observe(OWNER), source.players[OWNER].types)
        report = run_scenario(spec, rules=rules, mirror=mirror)
    except (AssertionError, ValueError) as exc:  # engine audits or invalid variant
        evidence["failure"] = f"{type(exc).__name__}: {exc}"
        return None, evidence

    arms = report["arms"]
    base_cash = arms["none"]["cash"]
    net = {a: [t - b for t, b in zip(arms[a]["cash"], base_cash)] for a in ARMS}
    scores = {a: sum(net[a]) for a in ARMS}
    tie = rules.types["villager"].capacity
    label = label_from(scores, tie)
    evidence.update(
        source_checksum=report["source_checksum"],
        features=x,
        arms={
            a: {
                "built": arms[a]["paid"],
                "build_state": arms[a]["build_state"],
                "skip_reason": arms[a]["build_skipped_reason"],
                "build_paid_s": arms[a]["build_paid_s"],
                "camp_ready_s": arms[a]["camp_ready_s"],
                "site": arms[a]["planned_site"],
                "rejected_orders": len(arms[a]["rejected_orders"]),
                "delivered": arms[a]["delivered"],
                "new_camp_delivered": arms[a]["new_camp_delivered"],
                "in_transit": arms[a]["in_transit"],
                "net_vs_none": net[a],
                "score": scores[a],
                "trace_sha256": arms[a]["trace_sha256"],
            }
            for a in ARMS
        },
        vs_none={
            a: {
                "payback_status": c["payback_status"],
                "cost": c["cost_delta"],
                "gross_delivery": c["gross_delivery_delta"],
                "diverted": c["diversion"]["diverted_from_existing"],
                "builder_delivery_delta": c["worker_attribution"]["builder_delivery_delta"],
                "building_labor_s": c["worker_attribution"]["labor_delta_s"]["building"],
                "first_payback_s": c["payback_timing"]["first_payback_s"],
                "sustained_payback_s": c["payback_timing"]["sustained_payback_s"],
            }
            for a, c in (("immediate", report["comparisons"]["immediate_vs_none"]),
                         ("delayed", report["comparisons"]["delayed_vs_none"]))
        },
        label=label,
        tie_margin=tie,
        tie_broken=scores[label] != max(scores.values()),
        # True when the chosen arm is no worse on every resource: holds at any exchange rate.
        dominates_all=all(_weakly_dominates(net[label], net[a]) for a in ARMS),
    )
    problems = []
    imm, dly = arms["immediate"], arms["delayed"]
    if not imm["paid"] or imm["camp_ready_s"] is None:
        problems.append(f"immediate not built: {imm['build_skipped_reason'] or imm['build_state']}")
    if not dly["paid"] and dly["build_skipped_reason"] != "depleted_before_order":
        problems.append(f"delayed stopped: {dly['build_skipped_reason'] or dly['build_state']}")
    if dly["paid"] and dly["camp_ready_s"] is None:
        problems.append("delayed paid but unfinished")
    if any(arms[a]["rejected_orders"] for a in ARMS):
        problems.append("rejected orders")
    if any(arms[a]["lifetime"]["illegal_cross_barrier_deliveries"] for a in ARMS):
        problems.append("illegal cross-barrier delivery")
    if problems:
        evidence["failure"] = "; ".join(problems)
        return None, evidence
    evidence["trainable"] = True
    row = {"topic": TOPIC[resource], "group": f"camp:{i}", "x": x, "legal": list(LEGAL), "label": label}
    return row, evidence
