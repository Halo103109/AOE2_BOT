"""Judge physically observed events after play. A controller never receives these values."""
from collections import Counter
from itertools import takewhile
from math import dist

WARSHIPS = ("galley", "fire_ship", "cannon_galleon")


def sample(world, attack, defend, chart, metric):
    """End-of-step snapshots for measurable local control, economy and remaining resistance."""
    (dock,) = (
        e["pos"]
        for e in takewhile(lambda row: not row["tick"], world.events)
        if e["event"] == "spawn" and e["owner"] == defend and e["kind_name"] == "dock"
    )
    rows = []
    for slot in (attack, defend):
        own = [u for u in world.units.values() if u.owner == slot and not u.inside]
        visible = world.observe(slot)
        warships = [u for u in own if u.kind in WARSHIPS]
        ring = [u.id for u in warships if dist(u.pos, dock) <= metric["port_radius"]]
        beach = [
            u.id
            for u in own
            if u.kind == "pikeman"
            and 0 <= chart.local(u.pos)[0] - chart.channel <= metric["beach_depth"]
        ]
        rows.append(
            dict(
                ring=ring,
                warships=len(warships),
                beach=beach,
                cash=visible.stock,
                memory=len(visible.memory),
                visible=len(visible.visible),
                delivered=tuple(world.players[slot].totals.get("delivered", (0,) * 4)),
                queues=[(u.id, [(j.item, j.ticks) for j in u.queue]) for u in own if u.queue],
                hulls=[(u.id, u.hp) for u in warships],
                losses=sum(n for (owner, _), n in world.losses.items() if owner == slot),
            )
        )
    return dict(tick=world.tick, attack=rows[0], defend=rows[1])


def local_control(history, hz, metric):
    """Require sustained pressure around the original port. No inference about the entire sea."""
    since = start = None
    longest = total = 0
    for frame, later in zip(history, history[1:]):
        a, b = (len(frame[s]["ring"]) for s in ("attack", "defend"))
        if a >= metric["min_ring"] and a > b:
            if since is None:
                since = frame["tick"]
            total += later["tick"] - frame["tick"]
            span = later["tick"] - since
            longest = max(longest, span)
            if start is None and span >= metric["secure_s"] * hz:
                start = since / hz
        else:
            since = None
    return dict(first_window=start, cumulative_s=total / hz, longest_s=longest / hz)


def summarize(world, attack, defend, chart, history, metric, result):
    events, hz = world.events, world.hz
    if result["status"] not in ("win", "draw", "timeout") or (
        bool(result["winners"]) != (result["status"] == "win")
    ):
        raise ValueError("unresolved result")
    if not history or history[0]["tick"] or history[-1]["tick"] != world.tick:
        raise ValueError("incomplete history")
    if any(x["tick"] >= y["tick"] for x, y in zip(history, history[1:])):
        raise ValueError("non-increasing clock")
    spawned = {e["actor"]: e for e in events if e["event"] == "spawn"}
    killed = {e["actor"]: e for e in events if e["event"] == "death"}
    if len(killed) != sum(world.losses.values()) or len(spawned) != len(killed) + len(world.units):
        raise ValueError("incomplete casualty accounting")
    kind = {key: e["kind_name"] for key, e in spawned.items()}
    owner = {key: e["owner"] for key, e in spawned.items()}
    bases = [k for k in kind if kind[k] == "town_center" and owner[k] == defend]
    (port,) = (k for k in kind if kind[k] == "dock" and owner[k] == defend)
    shots = [e for e in events if e["event"] == "damage" and e["damage"] > 0]
    lost = [e for e in killed.values() if e["owner"] == defend]
    transports = [
        e
        for e in events
        if e["event"] == "unloaded"
        and owner[e["actor"]] == attack
        and kind[e["carrier"]] == "transport"
        and chart.local(e["pos"])[0] >= chart.channel
    ]
    soldier = [e for e in transports if kind[e["actor"]] != "scout"]
    decoy = [e for e in transports if kind[e["actor"]] == "scout"]
    if len({e["actor"] for e in transports}) != len(transports):
        raise ValueError("double-counted landing")

    def first(seq):
        return min((e["tick"] / hz for e in seq), default=None)

    vanguard = first(decoy)
    on_beach = first(transports)
    main = first(soldier)
    pressure = local_control(history, hz, metric)
    dock_at = spawned[port]["pos"]
    newborn = []
    for e in events:
        if e["event"] != "trained" or e["owner"] != defend or e["kind_name"] not in WARSHIPS:
            continue
        birth = e["tick"] / hz
        end = killed.get(e["target"])
        dt = None if end is None else end["tick"] / hz - birth
        near = end and dist(end["pos"], dock_at) <= metric["port_radius"]
        sunk = bool(
            near
            and dt <= metric["newborn_window_s"]
            and owner.get(end["source"]) == attack
            and kind.get(end["source"]) in WARSHIPS
        )
        newborn.append(dict(born_s=birth, died_after_s=dt, intercepted=sunk))
    exits = [row for row in newborn if row["intercepted"]]
    gun_hits = [
        e
        for e in shots
        if e["weapon"] == "cannon_galleon"
        and kind[e["target"]] in ("dock", "barracks")
        and owner[e["target"]] == defend
    ]
    lured = [e for e in lost if kind.get(e["source"]) == "castle" and kind[e["actor"]] in WARSHIPS]
    exposed = set()
    for f in history:
        if on_beach is not None and f["tick"] / hz >= on_beach:
            exposed.update(f["defend"]["beach"])
    kill_sea = [e for e in lost if e["kind_name"] == "pikeman" and kind.get(e["source"]) in WARSHIPS]
    first_wave = [
        e
        for e in kill_sea
        if vanguard is not None
        and e["tick"] / hz >= vanguard
        and (main is None or e["tick"] / hz < main)
    ]
    after = [e for e in kill_sea if on_beach is not None and e["tick"] / hz >= on_beach]
    first_hit = first(e for e in shots if e["weapon"] == "castle" and kind[e["target"]] in WARSHIPS)
    trained = first(
        e
        for e in events
        if e["event"] == "trained" and e["owner"] == attack and e["kind_name"] in WARSHIPS
    )
    duration = result["time"]
    last_contact = max((e["tick"] / hz for e in shots), default=0)
    winner = (
        "attack"
        if attack in result["winners"]
        else "defend"
        if defend in result["winners"]
        else result["status"]
    )
    if winner != "timeout":
        remaining = None
    elif on_beach is None:
        remaining = "no_crossing"
    elif main is None:
        remaining = "vanguard_only"
    elif not any(
        u.owner == attack
        and not u.inside
        and world.spec(u).medium == "land"
        and chart.local(u.pos)[0] >= chart.channel
        for u in world.units.values()
    ):
        remaining = "beachhead_lost"
    elif any(b not in killed for b in bases):
        remaining = "capital_standing"
    else:
        remaining = "other_resistance"

    def side(slot):
        player = result["players"][str(slot)]
        deaths = [e for e in killed.values() if e["owner"] == slot]
        ledger = Counter()
        # Each unit is written off exactly once. Starts are pre-existing,
        # production costs are included in the economy and not scored again.
        for death in deaths:
            time = death["tick"] / hz
            band = (
                "main"
                if main is not None and time >= main
                else "decoy"
                if vanguard is not None and time >= vanguard
                else "port"
                if pressure["first_window"] is not None and time >= pressure["first_window"]
                else "opening"
            )
            ledger[band] += sum(world.rules.types[death["kind_name"]].cost)
        if sum(ledger.values()) != player["loss_value"] or len(deaths) != sum(player["lost"].values()):
            raise ValueError("phase ledger differs from physical losses")
        initial = sum(
            sum(world.rules.types[e["kind_name"]].cost)
            for e in spawned.values()
            if e["owner"] == slot and e["tick"] == 0
        )
        available = tuple(
            n
            + sum(
                world.rules.types[e["kind_name"]].cost[i]
                for e in spawned.values()
                if e["owner"] == slot and e["tick"] == 0
            )
            for i, n in enumerate(world.players[slot].slot.stock)
        )
        return dict(
            opening_assets=initial,
            opening_total=available,
            loss_by_period=dict(ledger),
            lost=player["lost"],
            delivered=player["totals"].get("delivered", (0,) * 4),
            trained=player["produced"],
            stock=player["stock"],
            spent=player["totals"].get("spent", (0,) * 4),
            max_memory=max(h["attack" if slot == attack else "defend"]["memory"] for h in history),
        )

    return dict(
        end_s=duration,
        result=winner,
        timeout_reason=remaining,
        last_damage_s=last_contact,
        quiet_end=duration - last_contact >= metric["idle_window_s"],
        castle_hit_s=first_hit,
        castle_sinks=len(lured),
        first_reinforcement_s=trained,
        pressure=pressure,
        exits=newborn,
        intercepted=len(exits),
        bombard_s=first(gun_hits),
        bombard_damage=sum(e["damage"] for e in gun_hits),
        barracks_down_s=first(e for e in lost if e["kind_name"] == "barracks"),
        port_down_s=first(e for e in lost if e["kind_name"] == "dock"),
        vanguard_s=vanguard,
        main_s=main,
        main_count=len(soldier),
        exposed=len(exposed),
        sea_kills_before_main=len(first_wave),
        sea_kills_after_landing=len(after),
        capital_down_s=first(e for e in lost if e["kind_name"] == "town_center"),
        blocked=world.counts["blocked"],
        rejected=world.counts["rejected"],
        attack=side(attack),
        defend=side(defend),
    )
