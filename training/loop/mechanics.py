"""Visible technology, economy and production relations for structured models.

One effect often applies to tens of types. Store a row per declared operation,
plus individual targets for fielded, queued and proposed units. The complete
immutable rules are archived with the study for future re-encoding.
"""
from collections import Counter, defaultdict

from .representation import row


def dependencies(view, profile, own, queue, free):
    from sim.rules import producers
    types, techs, _, _, aliases, disabled = profile
    blocked = set(view.disabled) | set(disabled)
    ready = set(own) | set(view.techs)
    out = []
    for tech, items in ((False, types), (True, techs)):
        for name in sorted(items):
            t = items[name]
            # Single primary producers are already in the catalog.
            producers_for = producers(t, aliases)
            edges = [('producer', producers_for if len(producers_for) > 1 else (), 1),
                     ('requires', t.requires, len(t.requires)),
                     ('alternative', t.requires_any, t.min_required), ('bypass', t.bypass_any, 1)]
            for relation, labels, minimum in edges:
                group = {aliases.get(k, k) for k in labels}
                missing = max(0, minimum-len(group & ready))
                for need in sorted(group):
                    out.append(row('dependencies', [
                        tech, relation == 'producer', relation == 'requires', relation == 'alternative',
                        relation == 'bypass', minimum, need in ready, bool(queue[need]),
                        missing, need in blocked, need in free, own[need]], [name, relation, need]))
    return out


def operations(tech, types, techs, triggers):
    from sim.civilizations import affected
    if tech.changes:
        group = sorted(k for k, t in types.items() if k in tech.groups or t.group in tech.groups)
        for name, value in tech.changes:
            if group:
                yield 'default', 'add', name, group, value, ''
    for origin, effects in [('tech', tech.effects), ('civilization', triggers)]:
        for effect in effects:
            targets = affected(effect, types, techs)
            for op, rows in [('add', effect.add), ('multiply', effect.multiply), ('cost', effect.cost)]:
                for name, value in rows:
                    yield origin, op, name, targets, value, ''
    for source, replacement in tech.upgrades:
        yield 'tech', 'convert', 'type', [source], 0., replacement
    for key, value in tech.rates:
        yield 'tech', 'rate', key, [key], value, ''
    for key, value in tech.supplies:
        yield 'tech', 'supply', 'yield', [key], value, ''
    if tech.new_age:
        yield 'tech', 'advance', 'age', ['age'], tech.new_age, ''


def effects(view, rules, profile, own, queue, menu):
    types, techs = profile[:2]
    blocked = set(view.disabled) | set(profile[-1])
    faction = rules.civilizations.get(view.civ)
    triggers = dict(faction.on_research) if faction else {}
    proposed = Counter()
    for o in menu.options.values():
        # Do not let duplicated posture variants inflate relevance counts.
        proposed |= Counter(a.item for a in o.orders if a.verb in ('train', 'research', 'build'))
    relevant = set(own) | set(queue) | set(proposed)
    impact = defaultdict(set)
    out = []
    for key in sorted(techs):
        tech = techs[key]
        state = [key in view.techs, bool(queue[key]), key in blocked, bool(proposed[key])]
        for source, op, attr, targets, value, replacement in operations(
                tech, types, techs, triggers.get(key, ())):
            scaled = op in ('multiply', 'cost', 'rate')
            allowed = {t for t in targets if t not in blocked and replacement not in blocked}
            impact[key].update(allowed)

            def append(group, label, detail):
                out.append(row('effects', [
                    *state, detail, len(group), sum(own[t] for t in group), sum(queue[t] for t in group),
                    sum(proposed[t] for t in group), 0. if scaled else value, value-1 if scaled else 0.,
                    len(allowed.intersection(group))], [key, source, op, attr, label, replacement]))

            if len(targets) == 1:
                append(targets, targets[0], True)
            else:
                append(targets, '', False)
                for name in sorted(relevant.intersection(targets)):
                    append([name], name, True)
    return out, impact


def counters(types, public_types, view):
    """Current visible targets by type. Estimates use no unseen enemy upgrades."""
    from sim.combat import can_target, damage
    enemies = Counter(u.kind for u in view.visible if u.finished and
                      u.owner != view.owner and u.owner not in view.allies)
    memo = {}

    def matchup(unit):
        if unit in memo:
            return memo[unit]
        a = types[unit]
        hit = vulnerable = longer = favorable = minimum = 0
        for kind, count in enemies.items():
            b = public_types[kind]
            forward = bool(a.attack and can_target(a, b))
            back = bool(b.attack and can_target(b, a))
            hit += count*forward
            vulnerable += count*back
            longer += count*(forward and (not back or a.reach > b.reach))
            # Nominal DPS per full target HP. Excludes pathing, armor upgrades,
            # missed shots, area damage, buffs and simultaneous volleys.
            if forward:
                d = damage(a, b)*a.shots/(a.reload*b.hp)
                ret = damage(b, a)*b.shots/(b.reload*a.hp) if back else 0.
                favorable += count*(d > ret)
            minimum += count*(back and b.minimum > 0)
        memo[unit] = (hit, vulnerable, longer, favorable, minimum)
        return memo[unit]

    def for_option(selected, impact, own, *, intended=()):
        units = intended or [o.item for o in selected if o.verb == 'train' and o.item in types]
        research = [o.item for o in selected if o.verb == 'research']
        affected = set().union(*(impact.get(k, ()) for k in research))
        effects = [k for k in affected if k in types and k in own]
        troops = sum(own[k] for k in effects if types[k].attack and not types[k].gathers
                     and not types[k].footprint)
        workers = sum(own[k] for k in effects if types[k].gathers)
        values = [sum(col)/len(units) for col in zip(*(matchup(k) for k in units))] if units else [0.]*5
        return [sum(enemies.values()), *values, troops, workers, len(effects)]

    return for_option
