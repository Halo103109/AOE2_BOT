"""A visible-state teacher for three micro decisions. No referee data or branch scores."""
from math import dist

from sim.model import Order

from . import intents, local_view


def _maneuver(unit, home, bounds, threats):
    """Try an outward detour on the less crowded wing of a visible picket."""
    if len(threats) < 2 or dist(home, unit.pos) < 1:
        return None
    x, y = unit.pos
    dx, dy = (a-b for a, b in zip(unit.pos, home))
    d = dist(home, unit.pos)
    dx, dy = dx/d, dy/d
    ahead = [((a-x)*dx+(b-y)*dy, (b-y)*dx-(a-x)*dy) for a, b in threats]
    lateral = [b for a, b in ahead if 1 < a <= 10 and abs(b) <= 6]
    if len(lateral) < 2 or min(lateral) < -0.6 and max(lateral) > 0.6:
        return None
    offset = sum(lateral) / len(lateral)
    if abs(offset) < 0.6:
        return None
    side = -4 if offset > 0 else 4
    dest = (x + 6*dx - side*dy, y + 6*dy + side*dx)
    pt = tuple(round(min(max(a, 0.75), n-0.75), 5) for a, n in zip(dest, bounds))
    if dist(pt, unit.pos) >= 4:
        return Order(unit.id, "move", point=pt)
    return None


def observe(view, actor, rules, home, bounds, *, previous=None):
    """Return legal order handles and integer signals computed before acting."""
    orders = intents.menu(view, actor, rules, home, bounds)
    x = local_view.features(view, actor, rules, home, bounds)
    unit = next(u for u in view.own if u.id == actor)
    types = rules.types
    self_type = types[unit.kind]
    foes = {c.id: c for c in view.visible if c.owner not in (*view.allies, view.owner)}
    forts = [(c.pos, types[c.kind]) for c in foes.values()
             if c.finished and types[c.kind].footprint and types[c.kind].attack]

    def candidate(name):
        order = orders.get(name)
        return foes.get(order.target) if order is not None else None

    def approach_margin(enemy):
        if not enemy or not forts:
            return local_view.MISSING_MARGIN
        # Exposure along the direct approach up to first weapon contact.
        gap = dist(unit.pos, enemy.pos)
        other = types[enemy.kind]
        stop = self_type.reach + self_type.radius + (other.footprint / 2 or other.radius)
        fraction = 0 if gap <= stop else 1 - stop / gap
        goal = tuple(p+(q-p)*fraction for p, q in zip(unit.pos, enemy.pos))
        return round(100 * min(local_view._seg_sep(unit.pos, goal, pos, self_type, spec) - spec.reach
                               for pos, spec in forts))

    spears = [(c.pos, types[c.kind]) for c in foes.values()
              if c.finished and dict(types[c.kind].bonus).get("cavalry", 0) > 0]

    def spear_gap(enemy):
        if not enemy or not spears:
            return local_view.MISSING_DIST
        return round(100 * min(local_view._seg_sep(unit.pos, enemy.pos, pos, self_type, spec)
                               for pos, spec in spears))

    worker = candidate("attack_economy")
    if self_type.group == "cavalry" and worker:
        others = [u for u in foes.values() if u.id != worker.id and local_view._is_eco(types[u.kind])
                  and intents.can_target(self_type, types[u.kind])]
        if others:
            other = min(others, key=lambda u: (round(dist(unit.pos, u.pos), 6),
                                                round(dist(home, u.pos), 6), u.id))
            order = Order(actor, "attack", other.id)
            if order not in orders.values():
                orders["attack_second_worker"] = order
    second = candidate("attack_second_worker")
    if self_type.medium == "water":
        ships = [u.pos for u in foes.values() if types[u.kind].medium == "water"
                 and types[u.kind].attack and not types[u.kind].footprint]
        maneuver = _maneuver(unit, home, bounds, ships)
        if maneuver and maneuver not in orders.values():
            orders["flank"] = maneuver
    building, threat = candidate("attack_building"), candidate("attack_threat")
    producers = intents._unit_producers(rules)
    x.update(
        recent_loss=max(0, previous - x["self_hp"]) if previous is not None else 0,
        returning=int(unit.order.verb == "move" and unit.order.point == home),
        busy_fighting=int(unit.order.verb == "attack"),
        moving_out=int(unit.order.verb == "move" and unit.order.point != home),
        facing_fire_ships=sum(1 for c in foes.values() if c.kind == "fire_ship"),
        primary_is_producer=int(building is not None and building.kind in producers),
        primary_is_market=int(building is not None and building.kind == "market"),
        threat_is_structure=int(threat is not None and bool(types[threat.kind].footprint)),
        threat_path_margin=approach_margin(threat),
        worker_path_margin=approach_margin(worker),
        worker_spear_gap=spear_gap(worker),
        second_path_margin=approach_margin(second),
        second_spear_gap=spear_gap(second),
        support_on_field=sum(1 for u in view.own
                             if u.id != actor and not u.inside and u.finished and types[u.kind].attack
                             and not types[u.kind].footprint and not types[u.kind].gathers
                             and types[u.kind].medium == self_type.medium),
    )
    return x, orders


def advise(topic, x, legal):
    """Produce a weak action label from observable signals only.

    Defensive structures with hidden crews are potential threats. A guard
    order can still fire within reach, but unlike pursuit does not give chase.
    """
    if topic not in ("cavalry", "siege", "naval"):
        raise ValueError("unknown topic")
    if not {"keep", "guard", "withdraw"}.issubset(legal):
        raise ValueError("incomplete action menu")
    home = x["home_dist_ct"] <= 150
    retreat = "guard" if home else "withdraw"
    close = x["enemy_in_reach"] > 0
    fire = x["defense_fire_margin_ct"]
    extra = x["ally_same_medium_near"]
    danger = x["enemy_threatening_here"] > 0
    hurt = x["recent_loss"] > 0
    fragile = x["self_hp_pct"] <= 32
    economics = "attack_economy" in legal
    threat = "attack_threat" in legal and not x["threat_is_structure"]
    if topic == "siege":
        # A ram can withstand arrows. Melee interception is the main risk.
        intercept = x["enemy_melee_threat_dist_ct"] < 300
        if intercept and (extra == 0 or (fragile and hurt)):
            return retreat
        if "attack_production" in legal:
            return "attack_production"
        if "attack_building" in legal:
            if x["primary_is_market"] and x["enemy_prod_bldg_near"] and not close:
                return "guard"
            return "attack_building"
        if "attack_defense" in legal:
            return "attack_defense"
        return "keep" if x["busy_fighting"] and not hurt else "guard"

    if fire <= 40 or (fragile and (hurt or danger)):
        return retreat
    if hurt and x["enemy_threat_near"] == 0 and not home:
        return retreat
    if topic == "cavalry":
        if x["enemy_spear_dist_ct"] < 220 and x["enemy_spear_near"] > extra:
            return retreat
        if economics and x["worker_path_margin"] > 75 and x["worker_spear_gap"] > 230:
            return "attack_economy"
        if ("attack_second_worker" in legal and x["second_path_margin"] > 75
                and x["second_spear_gap"] > 230):
            return "attack_second_worker"
        if x["enemy_spear_near"] > extra:
            return retreat if hurt or x["enemy_spear_dist_ct"] < 490 else "guard"
        if threat and x["threat_path_margin"] > 75 and x["local_force_diff"] >= 0:
            return "attack_threat"
        return "guard"

    # Group up away from the harbor, but keep contesting the exit at home.
    isolated = extra == 0 and x["support_on_field"] > 0
    if "flank" in legal and not extra and not close and fire > 650:
        return "flank"
    if x["moving_out"] and not hurt and not close:
        return "keep"
    if x["facing_fire_ships"] >= 2 and not extra and x["enemy_threat_dist_ct"] < 370 and not home:
        return retreat
    if isolated and not home and (hurt or x["enemy_warship_near"] > 1):
        return retreat
    if threat and x["threat_path_margin"] > 75:
        if close or not isolated or home:
            return "attack_threat"
        return retreat
    if economics and x["worker_path_margin"] > 75 and not isolated:
        return "attack_economy"
    if "attack_production" in legal and fire > 500 and extra:
        return "attack_production"
    return "guard"
