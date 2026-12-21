"""Run a single controlled unit from its own observation. Scoring is separated from acting."""
from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from math import dist

from sim import Rules
from sim.scenario import reset
from . import doctrine, intents
from .dataset import digest

TOPICS = ("cavalry", "siege", "naval")
PERIOD_S = 3
DURATION_S = 30


@lru_cache(maxsize=1)
def default_rules():
    return Rules.load()


@lru_cache(maxsize=512)
def decoy(index):
    """Place the same distracting market across all four siege variants.

    Only the scenario constructor sees the full layout. No decision can use
    this index, the tags or knowledge of hidden defenders. Some layouts keep
    their original rear market if a clear 4x4 site is unavailable.
    """
    from . import siege
    if index // 4 % 2 == 0:
        return None
    scenes = [siege.make(index, v)["scene"] for v in range(4)]
    units = [u for scene in scenes for u in scene["units"] if u["kind"] != "market"]
    rx, ry = next(u["pos"] for u in units if u["label"] == siege.ACTOR)
    rows = scenes[0]["map"]
    types = default_rules().types
    obstacles = [(u["pos"], types[u["kind"]].footprint / 2 or types[u["kind"]].radius)
                 for u in units]
    possible = []
    for x in range(3, len(rows[0]) - 2):
        for y in range(3, len(rows) - 2):
            if dist((rx, ry), (x, y)) > 6.5:
                continue
            if any(cell != "." for line in rows[y-2:y+2] for cell in line[x-2:x+2]):
                continue
            if any(max(abs(x-a), abs(y-b)) < 2+r for (a, b), r in obstacles):
                continue
            possible.append((dist((rx+1.5, ry), (x, y)), x, y))
    return min(possible)[1:] if possible else None


def naval_scene(index, variant=0, mirror=False):
    """Change the blockade distance as a whole, retaining side and gap structure."""
    from . import naval
    case = naval.make(index, variant, mirror)
    if index % 3 == 2:
        offset = (int(digest(["blockade-depth", index])[:8], 16) % 9 - 4) / 8
        for row in case["scene"]["units"]:
            if row["label"].startswith("blk_"):
                row["pos"][0] += -offset if mirror else offset
    return case


def prepare(topic, index, variant, mirror=False):
    if (topic not in TOPICS or type(index) is not int or index < 0 or type(variant) is not int
            or variant not in range(4) or type(mirror) is not bool):
        raise ValueError("invalid scenario options")
    factory = naval_scene if topic == "naval" else import_module("." + topic, package=__package__).make
    case = factory(index, variant, mirror)
    spec = case["scene"]
    rules = default_rules()
    if topic == "siege" and (point := decoy(index)):
        market, = [u for u in spec["units"] if u["kind"] == "market"]
        market["pos"] = [len(spec["map"][0]) - point[0] if mirror else point[0], point[1]]
    w = reset(spec, rules=rules, trace=True)
    actor, = [p for p in spec["units"] if p["label"] == case["actor"]]
    seat = case["seat"]
    unit, = [u for u in w.observe(seat).own
             if u.kind == actor["kind"] and u.pos == tuple(actor["pos"])]
    if actor["owner"] != seat or w.limit < w.hz * DURATION_S:
        raise ValueError("invalid controlled actor or scenario too short")
    # Internal scenario labels never enter policy inputs.
    return w, seat, unit.id, tuple(case["home"])


def blind(topic, x, legal):
    """Nearest generic target, including risky chases. No expert call."""
    preferred = {"cavalry": ("attack_economy", "attack_threat", "attack_building"),
                 "siege": ("attack_building", "attack_defense", "attack_production"),
                 "naval": ("attack_threat", "attack_ship", "attack_economy", "attack_building")}
    return next((k for k in preferred[topic] if k in legal), "keep")


def assess(w, actor, kinds, initial_hp):
    """Read-only unit-specific event ledger. This data is stored only with the evaluator."""
    types = w.rules.types
    producers = intents._unit_producers(w.rules)
    result = {k: 0 for k in ("fired", "dealt", "worker", "military", "defense", "production",
                            "market", "other_building", "other", "received", "shore", "spears",
                            "worker_kills", "military_kills", "production_kills")}
    for ev in w.events:
        if ev["event"] == "fire" and ev["actor"] == actor:
            result["fired"] += 1
        if ev["event"] != "damage":
            continue
        dmg = ev["damage"]
        if ev["target"] == actor:
            kind = kinds[ev["actor"]]
            spec = types[kind]
            result["received"] += dmg
            if spec.footprint:
                result["shore"] += dmg
            if dict(spec.bonus).get("cavalry", 0) > 0:
                result["spears"] += dmg
        if ev["actor"] != actor:
            continue
        name = kinds[ev["target"]]
        spec = types[name]
        if spec.footprint:
            category = ("market" if name == "market" else "defense" if spec.attack else
                        "production" if name in producers else "other_building")
        else:
            category = ("worker" if spec.gathers or spec.group == "worker" else
                        "military" if spec.attack else "other")
        result[category] += dmg
        result["dealt"] += dmg
        if ev["hp"] <= 0 and category + "_kills" in result:
            result[category + "_kills"] += 1
    hp = w.units[actor].hp if actor in w.units else 0
    if abs((initial_hp - hp) - result["received"]) > 1e-6:
        raise ValueError("unit damage did not reconcile")
    result.update(dead=int(actor not in w.units), hp=hp, never_fired=int(not result["fired"]))
    return result


def play(topic, index, variant, choose, *, mirror=False, group="example:0", demonstrate=False, trace=None):
    """Run closed loop. Only the caller requesting a demonstration can obtain labels.

    A student receives independent copies of x and legal. The decision is
    validated against the original menu and commands are not reissued.
    """
    w, seat, actor, home = prepare(topic, index, variant, mirror)
    kinds = {k: u.kind for k, u in w.units.items()}
    start = w.units[actor].pos
    initial_hp = w.units[actor].hp
    bounds = (w.grid.width, w.grid.height)
    previous, decisions, rows = None, [], []
    issued = 0
    while w.outcome is None and w.tick < DURATION_S*w.hz:
        view = w.observe(seat)
        unit = next((u for u in view.own if u.id == actor), None)
        if unit is None:
            # Allow already-fired projectiles to resolve.
            w.advance(until=DURATION_S)
            break
        x, orders = doctrine.observe(view, actor, w.rules, home, bounds, previous=previous)
        previous = x["self_hp"]
        legal = list(orders)
        if trace is not None:
            trace.append(dict(topic=topic, group=group, x=x.copy(), legal=legal.copy()))
        decision = choose(topic, x.copy(), legal.copy())
        if type(decision) is not str or decision not in orders:
            raise ValueError(f"illegal policy output at {w.tick} for {topic}")
        if demonstrate:
            rows.append(dict(topic=topic, group=group, x=x, legal=legal, label=decision))
        order = orders[decision]
        issued_now = order is not None and order != unit.order
        if issued_now:
            receipt = w.issue({seat: [order]})
            if len(receipt) != 1 or receipt[0][2]:
                raise ValueError(f"order rejected at {w.tick} for {topic}: {receipt}")
            issued += 1
        decisions.append((w.tick, decision, issued_now))
        w.advance(until=min(DURATION_S, w.tick / w.hz + PERIOD_S))
    summary = assess(w, actor, kinds, initial_hp)
    # Distance along the initial outward axis, not lateral drift or a kill count.
    if topic == "naval":
        progress = 0
        if actor in w.units and dist(home, start):
            progress = sum((p-a)*(a-b) for p, a, b in zip(w.units[actor].pos, start, home)) / dist(home, start)
        summary.update(advance_ct=round(progress * 100), advanced_alive=int(progress >= 6))
    return rows, dict(outcome=summary, issued=issued, decisions=decisions, tick=w.tick,
                      commands_sha256=digest(decisions), features_sha256=digest(rows))
