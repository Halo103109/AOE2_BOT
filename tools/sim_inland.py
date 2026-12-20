"""Common-state inland interventions for the coupled coast scenario (development only)."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import astuple, dataclass
from hashlib import sha256
import json

from sim.economy import audit
from sim.run import report
from tools.sim_campaign import ROOT, protocol, setup
from tools.sim_campaign_report import canonical
from tools.sim_inland_control import Expedition

DESIGN = ROOT / "experiments/inland/protocol-v1.json"
ZERO = (0, 0, 0, 0)


def design():
    return json.loads(DESIGN.read_text(encoding="utf8"))


def tick(w, bots, decisions, every):
    # Obtain both views first. Policy order must not expose the other side's current intent.
    views = {k: w.observe(k) for k in sorted(bots) if not w.players[k].defeated}
    batch = {k: tuple(bots[k](view)) for k, view in views.items()}
    decisions.extend((w.tick, k, [astuple(o) for o in orders]) for k, orders in batch.items())
    w.advance(batch, until=min(w.limit, w.tick + every) / w.hz)


@dataclass
class Branch:
    state: object
    officers: dict
    attack: int
    defend: int
    params: dict
    cfg: dict
    actions: list
    start: str
    checkpoint: str
    prefix: str
    every: int

    @property
    def reached(self):
        return self.state.outcome is None


def opening(case, seed, mirror, swap, rules, *, plan=None, campaign=None):
    plan = design() if plan is None else plan
    if case not in plan["cases"] or seed not in plan["pilot"] + plan["panel"]:
        raise ValueError("undeclared condition or seed")
    w, bots, a, b, chart, cfg = setup(
        case, seed=seed, mirror=mirror, swap=swap, rules=rules, plan=campaign
    )
    budget = plan["budget"]
    if (w.hz, cfg["limit_s"], cfg["interval"]) != (
        budget["hz"],
        budget["limit_s"],
        budget["decision_s"],
    ):
        raise ValueError("campaign clock differs from design")
    start, decisions = w.checksum(), []
    every = w.ticks(cfg["interval"])
    params = dict(case=case, seed=seed, mirror=mirror, swap=swap, attack_slot=a, hz=w.hz)
    while w.outcome is None:
        if "on_station" in bots[a].marks and any(u.kind == "transport" for u in w.observe(a).own):
            break
        tick(w, bots, decisions, every)
    audit(w)
    state = w.checksum()
    prefix = sha256(canonical([state, decisions, w.events, bots[a].log, bots[b].log])).hexdigest()
    return Branch(w, bots, a, b, params, cfg, decisions, start, state, prefix, every)


def delta(result, before, name):
    return tuple(v - u for v, u in zip(result.get(name, ZERO), before.get(name, ZERO)))


def ledger(player, previous, events, owner, kinds, seat, rules):
    """Independent post-branch check. Starting assets and already paid queues are not billed again."""
    spent = delta(player["totals"], previous.totals, "spent")
    delivered = delta(player["totals"], previous.totals, "delivered")
    refunds = delta(player["totals"], previous.totals, "refund")
    charged = [0] * 4
    queued = Counter()
    for event in events:
        if event["event"] not in ("queued", "foundation") or owner[event["actor"]] != seat:
            continue
        item = event.get("item", kinds[event["actor"]])
        if tuple(event["cost"]) != rules.types[item].cost:
            raise ValueError("wrong charge")
        if event["event"] == "queued":
            queued[item] += 1
        for i, amount in enumerate(event["cost"]):
            charged[i] += amount
    if tuple(charged) != spent or any(
        previous.stock[k] + delivered[k] - spent[k] + refunds[k] != player["stock"][k] for k in range(4)
    ):
        raise ValueError("branch cash flow differs")
    deaths = Counter(e["kind_name"] for e in events if e["event"] == "death" and e["owner"] == seat)
    return dict(
        queued=dict(queued),
        spent=spent,
        delivered=delivered,
        refunds=refunds,
        deaths=dict(deaths),
        opening=tuple(previous.stock),
        stock=player["stock"],
    )


def judge(fork, w, result, extra, plan):
    """Score after the simulation stops. No results, IDs or hidden events go back to the controller."""
    a, b = fork.attack, fork.defend
    start = fork.state
    events = w.events[len(start.events) :]
    spawned = {e["actor"]: e for e in w.events if e["event"] == "spawn"}
    owner = {i: e["owner"] for i, e in spawned.items()}
    names = {i: e["kind_name"] for i, e in spawned.items()}
    dead = {e["actor"] for e in w.events if e["event"] == "death"}
    if len(dead) != sum(w.losses.values()) or spawned.keys() - dead != w.units.keys():
        raise ValueError("incomplete life histories")
    attack, defense = (
        ledger(result["players"][str(s)], start.players[s], events, owner, names, s, w.rules)
        for s in (a, b)
    )
    chart = fork.officers[a].chart
    unit = plan["budget"]["support"]
    aid = {i for i in names if names[i] == unit and owner[i] == a}
    if any(i in start.units for i in aid) or any(
        unit in [j.item for j in u.queue] for u in start.units.values()
    ):
        raise ValueError("unexpected opening support")
    arrivals = [
        e
        for e in events
        if e["event"] == "unloaded"
        and e["actor"] in aid
        and names[e["carrier"]] == "transport"
        and chart.local(e["pos"])[0] >= chart.channel
    ]
    landed = {e["actor"] for e in arrivals}
    if (
        not landed <= aid
        or len(landed) != len(arrivals)
        or len(aid) > attack["queued"].get(unit, 0)
        or attack["queued"].get(unit, 0) > plan["budget"]["count"]
    ):
        raise ValueError("unpaid or repeated arrival")

    def first(seq):
        return min((e["tick"] / w.hz for e in seq), default=None)

    def building(kind):
        return first(
            e
            for e in events
            if e["event"] == "constructed" and e["owner"] == a and e["kind_name"] == kind
        )

    hits = [e for e in w.events if e["event"] == "damage" and e["damage"] > 0]
    struck = [e for e in hits if e["actor"] in aid]
    landing = {e["actor"]: e["tick"] for e in arrivals}
    if any(e["actor"] not in landed or landing[e["actor"]] > e["tick"] for e in struck):
        raise ValueError("support struck from outside the expedition")
    last = max((e["tick"] / w.hz for e in hits), default=0)
    status = (
        "attack" if a in result["winners"] else "defend" if b in result["winners"] else result["status"]
    )
    remaining = result["players"][str(b)]["alive"]
    soldiers = sum(
        n
        for kind, n in remaining.items()
        if w.rules.types[kind].medium == "land"
        and not w.rules.types[kind].footprint
        and kind != "villager"
    )
    row = dict(
        end_s=w.time,
        result=status,
        branch_s=start.time if fork.reached else None,
        capital_down_s=first(
            e
            for e in w.events
            if e["event"] == "death" and e["owner"] == b and e["kind_name"] == "town_center"
        ),
        capital_hp=result["players"][str(b)]["remaining_hp"].get("town_center", 0),
        villagers_left=remaining.get("villager", 0),
        soldiers_left=soldiers,
        quiet_end=w.time - last >= protocol()["referee"]["idle_window_s"],
        last_damage_s=last,
        arrived=len(landed),
        trained=len(aid),
        barracks_complete_s=building("barracks"),
        range_complete_s=building("range"),
        landed_s=first(arrivals),
        first_damage_s=first(struck),
        launches=sum(e["shots"] for e in events if e["event"] == "fire" and e["actor"] in aid),
        hits=sum(e["event"] == "damage" and e["actor"] in aid for e in events),
        damaging_hits=len(struck),
        pending=sum(shot.source in aid for shot in w.shots),
        damage=sum(e["damage"] for e in struck),
        missed=sum(e["event"] == "miss" and e["actor"] in aid for e in events),
        deaths=attack["deaths"],
        delivered=attack["delivered"],
        spent=attack["spent"],
        queued=attack["queued"],
        cash=attack["stock"],
        at_fork=attack["opening"],
        refunds=attack["refunds"],
        defend=defense,
        rejected=w.counts["rejected"],
        blocked=w.counts["blocked"],
        decisions={k: t / w.hz for k, t in extra.marks.items()},
    )
    if row["launches"] != row["hits"] + row["missed"] + row["pending"]:
        raise ValueError("incomplete projectile accounting")
    if set(plan["material"]) - row.keys():
        raise ValueError("missing measurement")
    return row


def trial(fork, arm, *, plan=None):
    plan = design() if plan is None else plan
    if arm not in plan["arms"]:
        raise ValueError("undeclared treatment")
    w, bots = deepcopy((fork.state, fork.officers))
    decisions = fork.actions.copy()
    a, b = fork.attack, fork.defend
    if w.checksum() != fork.checkpoint:
        raise ValueError("state changed before intervention")
    extra = Expedition(bots[a], arm, plan["budget"])
    bots[a] = extra
    while w.outcome is None:
        tick(w, bots, decisions, fork.every)
    audit(w)
    outcome = report(w)
    metrics = judge(fork, w, outcome, extra, plan)
    params = dict(fork.params, arm=arm)
    raw = dict(
        schema="coast.inland.trial.v1",
        params=params,
        initial=fork.start,
        final=w.checksum(),
        checkpoint=fork.checkpoint,
        prefix=fork.prefix,
        prefix_actions=len(fork.actions),
        prefix_events=len(fork.state.events),
        config=fork.cfg,
        actions=decisions,
        events=w.events,
        logs={str(a): extra.captain.log, str(b): bots[b].log, "support": extra.log},
        outcome=outcome,
        metrics=metrics,
    )
    return {**params, **metrics, "prefix": fork.prefix}, raw
