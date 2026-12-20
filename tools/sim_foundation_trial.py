"""Policy rollout, independent referee measurements and playback of public intent tapes."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from math import dist

from sim import Order
from sim.combat import separation
from sim.economy import audit
from tools import site_agents as agents
from tools.sim_campaign_report import canonical


def order_pair(s, home, away, policy, first, plan):
    """The actor functions never receive World, builder progress, or hidden crew."""
    kind = s.case["kind"]
    own = agents.defend(home, kind, s.leads)
    if s.case["study"] == "assist":
        own += agents.dispatch(home, kind, policy) if first else agents.resume(home, s.reserves)
        enemy = agents.pressure(away, s.destination, kind) if s.destination else ()
    else:
        enemy = agents.raid(away, kind, policy, s.point(3, 0)[0], plan["raid"]["site_distance"])
    return own, enemy


def legal(v, orders):
    own = {u.id for u in v.own if not u.inside}
    opponents = {u.id for u in agents.enemies(v)}
    if len({o.actor for o in orders}) != len(orders):
        raise ValueError("two orders for one actor")
    for o in orders:
        if o.actor not in own or (o.verb == "attack" and o.target not in opponents):
            raise ValueError("foreign or unseen object")
        if o.verb in ("finish", "board") and o.target not in own:
            raise ValueError("unknown own site")
        if o.verb == "gather" and o.target not in {r[0] for r in v.resources}:
            raise ValueError("hidden site")
        if o.verb not in ("finish", "attack", "board", "gather", "guard", "move", "idle"):
            raise ValueError("unsupported benchmark order")


def normalized(orders, s):
    def local(k):
        return k & 0xFFFFFFFF if k > 0 else k

    def one(o):
        point = s.point(*o.point) if o.point else None
        return [
            local(o.actor),
            o.verb,
            local(o.target),
            [round(x, 6) for x in point] if point else None,
            o.item,
        ]

    return [one(o) for o in orders]


def issue(w, s, own, away):
    n = len(own) + len(away)
    if n:
        receipt = w.issue({s.home: own, s.away: away})
        if len(receipt) != n:
            raise ValueError("missing order receipt")


def play(s, plan, policy):
    base = s.w.checksum()
    w = s.w.fork()
    start = w.tick
    every = w.ticks(plan["interval_s"])
    frames = []
    decisions = []
    projects = {i: w.units[i] for i in s.sites.values()}
    work_before = {i: u.builders_needed for i, u in projects.items()}
    work = Counter()
    travel = Counter()
    distance = Counter()
    while w.tick < s.end:
        if (w.tick - start) % every == 0:
            a, b = w.observe(s.home), w.observe(s.away)
            own, away = order_pair(s, a, b, policy, w.tick == start, plan)
            legal(a, own)
            legal(b, away)
            frames.append(
                dict(
                    tick=w.tick,
                    home=[asdict(o) for o in own],
                    away=[asdict(o) for o in away],
                    workers=b.building_workers,
                    home_sha256=sha256(canonical(asdict(a))).hexdigest(),
                    away_sha256=sha256(canonical(asdict(b))).hexdigest(),
                )
            )
            decisions.append([w.tick, normalized(own, s), normalized(away, s), b.building_workers])
            issue(w, s, own, away)
        # Independent accounting: check a full tick of remaining work against the
        # actual eligible workers in engine order, including the completion tick.
        near = Counter()
        walking = {}
        for u in w.units.values():
            i = u.order.target
            if u.inside or u.order.verb != "finish" or i not in projects or i not in w.units:
                continue
            project = projects[i]
            if near[i] >= project.builders_needed:
                continue
            if separation(u, project, w.spec(u), w.spec(project)) <= 0.9:
                work[u.id] += 1
                near[i] += 1
            else:
                walking[u.id] = u.pos
        w.step()
        for uid, pos in walking.items():
            if uid in w.units and dist(pos, w.units[uid].pos) > 1e-7:
                travel[uid] += 1
                distance[uid] += dist(pos, w.units[uid].pos)
    audit(w)
    if s.w.checksum() != base:
        raise ValueError("fork changed the parent")
    if sum(work.values()) != sum(work_before[i] - u.builders_needed for i, u in projects.items()):
        raise ValueError("work ledger")
    events = w.events[len(s.w.events) :]
    finish = {
        e["actor"]: (e["tick"] - start) / w.hz
        for e in events
        if e["event"] == "constructed" and e["actor"] in projects
    }
    destroyed = {i for i in projects if i not in w.units}
    focus = s.sites.get("target")
    main_leads = set(s.leads)
    riders = {u.id: u for u in s.w.units.values() if u.owner == s.away and u.kind == "knight"}
    attacks = [
        e for e in events if e["event"] == "accepted" and e["verb"] == "attack" and e["actor"] in riders
    ]
    hit = [e for e in events if e["event"] == "damage" and e["actor"] in riders and e["damage"] > 0]

    def target(uid):
        if uid in main_leads:
            return "builder"
        if uid in projects:
            return "site"
        if s.decoy and uid == s.decoy:
            return "decoy"
        if uid in s.reserves:
            return "reserve"
        return "other"

    def first(seq):
        return target(seq[0]["target"]) if seq else "none"

    def damage(group):
        return round(sum(e["damage"] for e in hit if target(e["target"]) == group), 6)

    def hp_loss(units):
        return sum(u.hp - (w.units[i].hp if i in w.units else 0) for i, u in units.items())

    deliveries = sum(e["amount"] for e in events if e["event"] == "delivery" and e["resource"] == "wood")
    if deliveries != w.players[s.home].stock[1] - s.w.players[s.home].stock[1]:
        raise ValueError("wood ledger")
    if any(
        e["event"] == "accepted" and e["verb"] == "finish" and e["actor"] not in s.reserves
        for e in events
    ):
        raise ValueError("unplanned assignment")
    dispatch = {
        e["target"]
        for e in events
        if e["event"] == "accepted" and e["actor"] in s.reserves and e["verb"] == "finish"
    }
    if len(dispatch) > 1:
        raise ValueError("multiple targets")
    status = {}
    for key, i in s.sites.items():
        if i in finish:
            result = "completed_lost" if i in destroyed else "completed"
        elif i in destroyed:
            result = "destroyed"
        elif any(u.order.verb == "finish" and u.order.target == i for u in w.units.values()):
            result = "staffed"
        else:
            result = "unstaffed"
        status[key] = result
    metrics = dict(
        status=status,
        completed=len(finish),
        surviving_completed=len(finish.keys() - destroyed),
        lost_unfinished=len(destroyed - finish.keys()),
        first_finish_s=min(finish.values(), default=None),
        last_finish_s=max(finish.values(), default=None),
        completion_s={k: finish.get(i) for k, i in s.sites.items()},
        accepted=sum(e["event"] == "accepted" for e in events),
        rejected=sum(e["event"] == "rejected" for e in events),
        work_s=sum(work.values()) / w.hz,
        reserve_work_s=sum(work[i] for i in s.reserves) / w.hz,
        reserve_walk_s=sum(travel[i] for i in s.reserves) / w.hz,
        reserve_distance=round(sum(distance[i] for i in s.reserves), 5),
        assignment=next((k for k, i in s.sites.items() if i in dispatch), "none"),
        wood=deliveries,
        first_order=first(attacks),
        first_hit=first(hit),
        contact=bool(hit),
        builder_contact=any(e["target"] in main_leads for e in hit),
        site_damage=damage("site"),
        builder_damage=damage("builder"),
        decoy_damage=damage("decoy"),
        loss_builders=len(main_leads - w.units.keys()),
        loss_reserve=len(s.reserves.keys() - w.units.keys()),
        loss_workers=w.losses[s.home, "villager"],
        loss_decoy=int(bool(s.decoy and s.decoy not in w.units)),
        rider_hp=round(hp_loss(riders), 6),
        loss_riders=len(riders.keys() - w.units.keys()),
        unspent_work_s=projects[focus].builders_needed / w.hz if focus else None,
    )
    return dict(
        metrics=metrics,
        events=events,
        orders=frames,
        initial=base,
        final=w.checksum(),
        end=s.end,
        decision_sha256=sha256(canonical(decisions)).hexdigest(),
    )


def replay(s, trial):
    """Reissue the public tapes without calling any controller."""
    if trial["initial"] != s.w.checksum() or s.end != trial["end"]:
        raise ValueError("starting point changed")
    w = s.w.fork()
    for frame in trial["orders"]:
        w.advance(until=frame["tick"] / w.hz)
        for role, owner in (("home", s.home), ("away", s.away)):
            digest = sha256(canonical(asdict(w.observe(owner)))).hexdigest()
            if digest != frame[role + "_sha256"]:
                raise ValueError("public observations changed")
        own = tuple(Order(**o) for o in frame["home"])
        away = tuple(Order(**o) for o in frame["away"])
        legal(w.observe(s.home), own)
        legal(w.observe(s.away), away)
        issue(w, s, own, away)
    w.advance(until=s.end / w.hz)
    audit(w)
    if trial["final"] != w.checksum() or canonical(trial["events"]) != canonical(
        w.events[len(s.w.events) :]
    ):
        raise ValueError("order playback mismatch")
