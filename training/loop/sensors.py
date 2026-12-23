"""Build versioned tensors from one seat. No World, script memory or opponent order."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from math import dist, hypot

from . import mechanics
from .actions import LINES
from .observation import BOWS, FIELDS, HORSE, SCREENS
from .protocol import require
from .geography import topology
from .representation import (CHANNELS, GRID, LAGS, MODULES, RESOURCES, SCHEMA_ID, TABLES, row)

SIEGE = {'ram', 'battering_ram', 'mangonel', 'onager', 'trebuchet', 'bombard_cannon'}
NODATA = ('', '')
BARRIERS = {'wall', 'fortified_wall', 'palisade', 'gate', 'palisade_gate'}
PRIOR = {'prior_sight': 'approximate_own_sight', 'prior_hostile_army': 'hostile_army',
         'prior_hostile_ships': 'hostile_ships', 'prior_own_army': 'own_army',
         'prior_own_ships': 'own_ships', 'prior_hostile_fire': 'hostile_fire_reach'}


def _sum_cost(items):
    total = [0]*4
    for item in items:
        if item:
            for i, value in enumerate(item.cost):
                total[i] += value
    return total


def _soldier(t):
    return bool(t.attack and not (t.footprint or t.gathers))


def _fort(t):
    return bool(t.attack and t.footprint)


def _siege(t):
    return t.name in SIEGE or 'siege' in t.group


def _gap(a, b):
    return dist(a, b) if b is not None else 0


def _xy(p, w, h):
    return [p[0]/w, p[1]/h] if p is not None else [0., 0.]


def _index(x, w):
    return min(GRID-1, max(0, int(GRID*x/w)))


@lru_cache(maxsize=32)
def _land(terrain):
    w, h = len(terrain[0]), len(terrain)
    channel = {k: [0]*(GRID*GRID) for k in '.~#='}
    sizes = [0]*(GRID*GRID)
    for y, line in enumerate(terrain):
        require(len(line) == w, 'inconsistent public terrain')
        for x, tile in enumerate(line):
            i = _index(y+.5, h)*GRID+_index(x+.5, w)
            channel[tile][i] += 1
            sizes[i] += 1
    water = sum(channel['~'])/(w*h)
    return [[round(n/max(k, 1), 5) for n, k in zip(layer, sizes, strict=True)]
            for layer in channel.values()], water


def _map(terrain):
    base, water = _land(tuple(terrain))
    w, h = len(terrain[0]), len(terrain)
    layers = {name: [0]*(GRID*GRID) for name in CHANNELS[4:-7]}

    def add(key, p, amount=1., radius=0.):
        cx, cy = p
        a, b = _index(cx-radius, w), _index(cx+radius, w)
        c, d = _index(cy-radius, h), _index(cy+radius, h)
        for y in range(c, d+1):
            dy = max(0., abs((y+.5)*h/GRID-cy)-h/GRID/2)
            for x in range(a, b+1):
                dx = max(0., abs((x+.5)*w/GRID-cx)-w/GRID/2)
                if radius == 0 or hypot(dx, dy) <= radius:
                    layers[key][y*GRID+x] += amount

    def result():
        return [list(x) for x in base]+[[round(v/(1+v), 5) if v else 0
                                        for v in layers[k]] for k in CHANNELS[4:-7]]
    return water, add, result


def _trend(view, units, queue, types, workers, flows, supply, threats, feedback, transition):
    our = [(u, t) for u, t, k, _ in units if k == view.owner]
    seen = [(u, t) for u, t, k, live in units if live and k != view.owner and k not in view.allies]
    fleet = [(u, t) for u, t in our if t.medium == 'water' and _soldier(t) and not u.inside]
    ports = [u.pos for u, _ in our if u.kind == 'dock']

    def army_cost(items):
        return sum(sum(t.cost) for u, t in items if u.finished and _soldier(t))

    return [*(workers[k] for k in RESOURCES), *flows, *(supply[k] for k in RESOURCES),
            len(ports), sum(u.kind == 'dock' for u, _ in seen), len(fleet),
            sum(t.medium == 'water' and _soldier(t) for _, t in seen),
            sum(t.medium == 'water' and bool(t.gathers) for _, t in our),
            sum(bool(t.transport) for _, t in our), sum(bool(threats(u.pos)) for u, _ in fleet),
            sum(bool(threats(p)) for p in ports),
            sum(t.medium == 'land' and _soldier(t) and any(dist(u.pos, p) <= 12 for p in ports)
                for u, t in seen),
            sum(u.kind in BARRIERS for u, _ in our), sum(u.kind in BARRIERS for u, _ in seen),
            sum(not visible and k not in view.allies and k != view.owner and u.kind in BARRIERS
                for u, _, k, visible in units),
            sum(_siege(t) for _, t in our), sum(_siege(t) for _, t in seen),
            sum(_fort(t) for _, t in our), sum(_fort(t) for _, t in seen),
            sum(u.hp < t.hp for u, t in our), sum(u.hp < t.hp for u, t in seen),
            sum(not u.finished for u, _ in our),
            sum(n for k, n in queue.items() if k in types and _soldier(types[k])),
            sum(n for k, n in queue.items() if k not in types),
            army_cost(our), army_cost(seen), len(view.building_workers), transition,
            *(feedback[i] for i in (4, 7, 6, 8, 2))]


def timeline(history, view, feature, previous, labels, trends, layers):
    """At most one frame at each elapsed-time landmark. Never pad with future frames."""
    rows = []
    # Only snapshots at this seat's previous decisions. Never store the
    # derived maps in the history, which would make stale contacts immortal.
    samples = {k: layers[CHANNELS.index(src)] for k, src in PRIOR.items()}
    current = (view.tick, feature, labels[previous] if previous >= 0 else NODATA, trends,
               samples, view.owner)
    last = -1
    for at, _, _, _, maps, owner in history:
        require(last < at < view.tick and owner == view.owner, 'unmatched history')
        last = at
        age = (view.tick-at)/view.hz
        if age > max(LAGS):
            continue
        for name, values in maps.items():
            target = layers[CHANNELS.index(name)]
            for i, v in enumerate(values):
                if v:
                    target[i] = max(target[i], round(v/(1+age/120), 6))
    full = history+[current]
    cursor = -1
    for lag in LAGS:
        t = view.tick-lag*view.hz
        if t < 0:
            continue
        ix = next((i for i in range(len(full)-1, cursor, -1) if full[i][0] <= t), None)
        if ix is None:
            continue
        cursor = ix
        at, f, tags, trends, _, _ = full[ix]
        values = [v for v, name in zip(f, FIELDS, strict=True) if name != 'previous_action']
        if view.tick-at <= max(LAGS)*view.hz:
            rows.append(row('history', [(view.tick-at)/view.hz, *values, *trends], tags))
    return rows, current


def _seats(view, contacts, home, w, h, dest):
    rel = getattr(view, 'relations', None)
    truce = dict(getattr(rel, 'truces', ()))
    incoming = {k: (stance, end) for k, stance, end in getattr(rel, 'incoming', ())}
    outgoing = {k: (stance, end) for k, stance, end in getattr(rel, 'outgoing', ())}
    owners = set(view.active_players) | set(view.allies) | {view.owner} | contacts.keys()
    for k in sorted(owners):
        own = k == view.owner
        friend = k in view.allies
        visible = [(u, t) for u, t, seen in contacts[k] if seen]
        count = len(visible)
        last = max((view.tick if own else u.tick for u, _, _ in contacts[k]), default=view.tick)
        mean = tuple(sum(u.pos[i] for u, _ in visible)/count for i in range(2)) if count else None
        iq, it = incoming.get(k, ('', 0))
        oq, ot = outgoing.get(k, ('', 0))
        dest.append(row('seats', [
            own, friend and not own, not (own or friend), k in view.active_players,
            k in getattr(view, 'partners', ()), k in getattr(view, 'vision', ()),
            max(0, truce.get(k, 0)-view.tick)/view.hz,
            bool(iq), bool(oq), max(0, it-view.tick)/view.hz, max(0, ot-view.tick)/view.hz,
            count, len(contacts[k])-count, sum(bool(t.gathers) for _, t in visible),
            sum(_soldier(t) for _, t in visible), sum(t.medium == 'water' for _, t in visible),
            sum(bool(t.footprint) for _, t in visible), sum(u.hp < t.hp for u, t in visible),
            sum(u.hp for u, _ in visible), (view.tick-last)/view.hz, bool(contacts[k]),
            *_xy(mean, w, h), _gap(mean, home) if mean else 0], [iq, oq]))


def _objectives(view, w, h, add, dest):
    obj = getattr(view, 'objectives', None)
    if obj is None:
        return
    for s in obj.sites:
        add('objectives', s.pos)
        held = s.owner_side is not None
        dest.append(row('objectives', [
            *_xy(s.pos, w, h), s.radius, s.visible, s.owner_side == obj.side,
            held and s.owner_side != obj.side, not held and s.visible, s.contested,
            s.progress_ticks/max(1, s.capture_ticks), (view.tick-s.tick)/view.hz, s.visible, 0, 0],
            ['site', s.status]))
    for visible, group in [(True, obj.relics), (False, obj.relic_memory)]:
        for relic in group:
            add('objectives', relic.pos)
            dest.append(row('objectives', [
                *_xy(relic.pos, w, h), 0, visible, relic.owner == view.owner,
                bool(relic.owner and relic.owner not in view.allies), not relic.owner,
                0, 0, (view.tick-relic.tick)/view.hz, False, bool(relic.carrier),
                bool(relic.depository)], ['relic', relic.state]))


def _catalog(view, profile, live, queue, room, tables):
    from sim.rules import prerequisites, producers
    types, techs, _, supplies, aliases, disabled = profile
    blocked = set(view.disabled) | set(disabled)
    own = Counter(u.kind for u in live)
    free = {u.kind for u in live if not u.queue and not u.inside}
    complete = set(own) | set(view.techs)
    tables['dependencies'] = mechanics.dependencies(view, profile, own, queue, free)
    for key, group in [('technology', techs), ('lines', types)]:
        for name in sorted(group):
            t = group[name]
            prod = producers(t, aliases)
            affordable = all(v >= p for v, p in zip(view.stock, t.cost, strict=True))
            shared = [name in blocked, t.age <= view.age, prerequisites(t, complete, aliases),
                      any(n in own for n in prod), any(n in free for n in prod), affordable]
            if key == 'technology':
                tables[key].append(row(key, [name in view.techs, bool(queue[name]), *shared,
                    t.new_age, t.age, t.seconds, len(t.changes)+len(t.effects), len(t.upgrades),
                    *t.cost], [name, t.producer]))
            else:
                resource, amount = supplies.get(name, ('', 0))
                tables[key].append(row(key, [*shared, room >= t.pop, own[name], queue[name],
                    sum(own[n] for n in prod), t.age, t.seconds, t.pop, t.housing, bool(t.gathers),
                    bool(t.footprint), t.medium == 'water', t.speed, t.hp, t.attack, t.reload,
                    t.reach, t.minimum, t.windup, t.shots, t.projectile, t.accuracy, t.pierce,
                    t.armor, t.shield, _siege(t), t.transport, t.garrison, *t.cost,
                    t.capacity, t.work_multiplier, *(k in t.accepts for k in RESOURCES),
                    *(k in t.gathers for k in RESOURCES), amount, t.sight, t.footprint,
                    t.radius, t.needs_crew, len(t.requires), t.min_required if t.requires_any else 0],
                    [name, t.group, t.producer, aliases.get(name, ''), resource]))
    return own


def _options(view, profile, menu, pos, contacts, public_types, threats, w, h, impact, own):
    types, techs = profile[:2]
    aliases = profile[4]
    compare = mechanics.counters(types, public_types, view)
    existing = {u.id: u.kind for u in view.own}

    def item(o):
        if o.verb == 'research':
            return techs.get(o.item)
        if o.verb == 'renew':
            return types.get(existing.get(o.target))
        if o.verb in ('build', 'train'):
            return types.get(o.item)
        return None
    base = _sum_cost(item(o) for o in menu.base)
    out = []
    for i, opt in menu.options.items():
        prod, stance = menu.labels[i]
        train = [types[o.item] for o in opt.orders if o.verb == 'train' and o.item in types]
        items = [item(o) for o in opt.orders]
        cost = _sum_cost(items)
        delta = [a-b for a, b in zip(cost, base, strict=True)]
        remain = [a-b for a, b in zip(view.stock, cost, strict=True)]
        aimed = next((o for o in opt.orders if o.verb == 'attack' and o.target in contacts), None)
        target = contacts[aimed.target] if aimed else None
        path = next((o for o in opt.orders if o.verb in ('move', 'assault') and o.point), None)
        point = target.pos if target else path.point if path else None
        actor = aimed or path
        t = public_types.get(target.kind) if target else None
        # Economic orders remain in the total cost and population accounting.
        # They must not become the identity or counter stats of a line option
        # merely because the chosen military order matches the bottom's order.
        controlled = [o for o in opt.orders if o.verb == 'train' and o.item in LINES]
        selected = ([o for o in opt.issued if o.verb in ('research', 'train')]
                    if ':' in prod else controlled)
        line = menu.mandate(i)
        intents = []
        if line.endswith('_full'):
            family = line.removesuffix('_full')
            names = {'mix': ('archer', 'skirmisher'),
                     'screen_scout': ('skirmisher', 'scout')}.get(family, (family,))
            intents = [aliases.get(k, k) for k in names if aliases.get(k, k) in types]
        pending = bool(intents and not controlled)
        order = selected[0] if selected else None
        origin = pos[order.actor] if order else None
        named = item(order) if order else types[intents[0]] if pending else None
        out.append(row('options', [
            i == 0, prod == 'bank', prod.endswith('_full'), stance == 'attack',
            stance == 'defend', stance == 'withdraw',
            sum(o.verb == 'train' and o.item in LINES for o in opt.issued+opt.removed),
            len(opt.orders), len(opt.issued), len(opt.removed), len(train),
            sum(o.verb == 'research' for o in opt.orders), sum(o.verb == 'build' for o in opt.orders),
            sum(_soldier(u) for u in train), sum(u.name in BOWS for u in train),
            sum(u.name in SCREENS for u in train), sum(u.name in HORSE for u in train),
            sum(u.medium == 'water' for u in train), sum(_siege(u) for u in train),
            sum(t.seconds for t in items if t), sum(u.pop for u in train),
            sum(bool(u.gathers) for u in train), len({o.actor for o in opt.issued}),
            point is not None, *_xy(point, w, h), target.hp if target else 0,
            bool(t and t.attack), bool(t and _fort(t)), t.reach if t else 0,
            dist(pos[actor.actor], point) if actor else 0, threats(point) if point else 0,
            bool(order), *_xy(origin, w, h), getattr(named, 'seconds', 0), getattr(named, 'new_age', 0),
            getattr(named, 'transport', 0), getattr(named, 'attack', 0), getattr(named, 'reach', 0),
            getattr(named, 'windup', 0), len({o.actor for o in selected}), *cost, *delta, *remain,
            *compare(selected, impact, own, intended=intents if pending else ()),
            any(k in BOWS for k in intents), any(k in SCREENS for k in intents),
            any(k in HORSE for k in intents), pending, len(controlled)],
            [prod, stance, target.kind if target else '', order.verb if order else 'mandate' if pending else '',
             order.item if order else named.name if pending else '', getattr(named, 'producer', '')]))
    return out


def _matchups(view, menu, units, types, out, old, delay):
    """Only public base statistics for opponents. One row per observed type pair."""
    from sim.combat import can_target, damage
    ours, enemies = defaultdict(list), defaultdict(list)
    public = {}
    for u, t, k, seen in units:
        if not seen or not u.finished:
            continue
        if k == view.owner and t.attack and not u.inside:
            ours[u.kind].append(u)
        elif k != view.owner and k not in view.allies:
            public[u.kind] = t
            enemies[u.kind].append(u)
    candidates = {o.item for plan in menu.options.values() for o in plan.orders
                  if o.verb == 'train' and o.item in types and types[o.item].attack}
    for name in sorted(set(ours) | candidates):
        a = types[name]
        own = ours[name]
        for kind, group in sorted(enemies.items()):
            b = public[kind]
            attack = bool(a.attack and can_target(a, b))
            counter = bool(b.attack and can_target(b, a))
            strike = damage(a, b) if attack else 0.
            returned = damage(b, a) if counter else 0.
            d, intercept = 0., False
            motion = False
            radial = lateral = flight = miss = ready = 0.
            if own:
                u, target = min(((u, e) for u in own for e in group),
                                key=lambda pair: dist(pair[0].pos, pair[1].pos))
                radius = (a.footprint+b.footprint)/2
                dx, dy = (max(0., abs(x-y)-radius) for x, y in zip(u.pos, target.pos, strict=True))
                d = max(0., hypot(dx, dy)-(0 if a.footprint else a.radius)-(0 if b.footprint else b.radius))
                intercept = a.projectile > 0 and b.speed > 0 and d*b.speed/a.projectile > b.radius
                flight = d / a.projectile if a.projectile > 0 else 0.
                ready = max(0., (u.ready-view.tick)/view.hz)
                prior = old.get((False, target.id))
                length = dist(u.pos, target.pos)
                if prior is not None and prior.owner == target.owner and length > 0 and delay > 0:
                    motion = True
                    x, y = ((p-q)/length for p, q in zip(target.pos, u.pos, strict=True))
                    vx, vy = ((p-q)/delay for p, q in zip(target.pos, prior.pos, strict=True))
                    radial = x*vx+y*vy
                    lateral = abs(x*vy-y*vx)
                    miss = lateral*flight
            out.append(row('matchups', [
                len(own), len(group), name in candidates, attack, counter, strike, returned,
                strike*a.shots/a.reload, returned*b.shots/b.reload, a.reach-b.reach,
                a.minimum, b.minimum, a.speed-b.speed, a.projectile, b.projectile, a.windup, b.windup,
                sum(u.hp for u in own)/(a.hp*len(own)) if own else 0,
                sum(u.hp for u in group)/(b.hp*len(group)), d,
                bool(own and attack and a.minimum <= d <= a.reach),
                bool(own and counter and b.minimum <= d <= b.reach),
                any(u.ready <= view.tick for u in own), intercept, b.needs_crew,
                motion, radial, lateral, flight, miss, a.accuracy, b.accuracy, ready], [name, kind]))


def sense(view, rules, terrain, menu, *, series, feature, previous, last_view=None,
          feedback=None, reserve=(0, 0, 0, 0), authority='order', period=None):
    from sim.model import View
    require(isinstance(view, View) and (last_view is None or (isinstance(last_view, View)
            and last_view.owner == view.owner and last_view.tick < view.tick)),
            'seat history or clock mismatch')
    tables = {k: [] for k in TABLES}
    profile = rules.profile(view.civ, view.techs)
    types, techs, rates = profile[:3]
    own = tuple(view.own)
    live = [u for u in own if u.finished]
    home = next((u.pos for u in live if u.kind == 'town_center'), None)
    w, h = len(terrain[0]), len(terrain)
    water, add, layers = _map(terrain)
    self_pos = {u.id: u.pos for u in own}
    containers = {u.id: u for u in own if types[u.kind].garrison or types[u.kind].transport}
    by_handle = {u.id: u for u in view.visible}
    nodes = {r[0]: r for r in view.resources}
    allied = set(view.allies) | {view.owner}
    contacts = defaultdict(list)
    units = [(u, types[u.kind], view.owner, True) for u in own]
    for group, seen in ((view.visible, True), (view.memory, False)):
        for u in group:
            if not seen and u.id in by_handle:
                continue
            require(0 <= u.tick <= view.tick, 'future contact')
            # Enemy and ally upgrades are unknown. Use public unmodified types.
            units.append((u, rules.types[u.kind], u.owner, seen))
    for u, t, k, seen in units:
        contacts[k].append((u, t, seen))
    friends = [u.pos for u, t, k, seen in units if seen and k in allied and _soldier(t)]
    hostiles = [(u.pos, t) for u, t, k, seen in units
                if seen and k not in allied and u.finished and t.attack]
    enemy = [p for p, t in hostiles if _soldier(t)]
    # Attributes of the visible formation containing each entity. No numeric
    # player IDs or hidden force sizes. Keep memory separate from live units.
    formations = {}
    for k, group in contacts.items():
        active = [(u, t) for u, t, shown in group if shown]
        soldiers = [u.pos for u, t in active if _soldier(t)]
        center = tuple(sum(p[i] for p in soldiers)/len(soldiers) for i in range(2)) if soldiers else None
        formations[k] = (len(active), soldiers, center, sum(_fort(t) for _, t in active),
                         Counter(u.kind for u, _ in active))
    old = {}
    delay = 0.
    if last_view is not None:
        old = {(True, u.id): u for u in last_view.own}
        old.update({(False, u.id): u for u in last_view.visible})
        delay = (view.tick-last_view.tick)/view.hz

    def threats(p):
        return sum(t.minimum <= dist(q, p) <= t.reach+t.radius for q, t in hostiles)

    queue = Counter(k for u in own for k in u.queue)
    cargo, workers, assigned = Counter(), Counter(), Counter()
    modifiers = set()
    queued = []
    for u, t, owner, seen in units:
        p = u.pos
        mine = owner == view.owner
        foe = owner not in allied
        ally = not (mine or foe)
        age = 0 if mine else (view.tick-u.tick)/view.hz
        known = old.get((mine, u.id)) if seen else None
        dx, dy, hurt = (0., 0., 0.) if known is None else (
            (p[0]-known.pos[0])/delay, (p[1]-known.pos[1])/delay, (u.hp-known.hp)/delay)
        destination = None
        target_kind, item, verb, carrying = '', '', '', ''
        seat_data = [0, 0, 0, 0, 0, 0, 0]
        if mine:
            o = u.order
            verb, item, carrying = o.verb, o.item, u.cargo_kind
            destination = o.point
            if o.verb == 'attack' and o.target in by_handle:
                destination, target_kind = by_handle[o.target].pos, by_handle[o.target].kind
            elif o.verb == 'gather' and o.target in nodes:
                target_kind, destination = nodes[o.target][1:3]
                assigned[o.target] += 1
                workers[target_kind] += 1
            elif o.verb in ('finish', 'board', 'renew'):
                destination = self_pos.get(o.target)
            if destination:
                add('own_destinations', destination)
            cargo[u.cargo_kind] += u.cargo
            seat_data = [u.capacity_used, bool(u.inside), verb in ('finish', 'build'),
                         len(u.queue), u.cargo, max(0, u.ready-view.tick)/view.hz, True]
            for index, job in enumerate(u.queue):
                spec = techs[job] if job in techs else types[job]
                queued.append(spec)
                tables['jobs'].append(row('jobs', [
                    *_xy(p, w, h), index, not index, job in types, job in techs,
                    bool(getattr(spec, 'upgrades', ())), getattr(spec, 'new_age', 0), spec.seconds,
                    getattr(spec, 'pop', 0), *spec.cost], [u.kind, job]))
        else:
            seat_data[2] = seen and u.id in view.building_workers
        if mine:
            if u.finished and not u.inside:
                add('approximate_own_sight', p, radius=t.sight)
            if u.hp < t.hp:
                add('own_wounded', p)
        if seen and (mine or foe):
            prefix = 'own_' if mine else 'hostile_'
            if u.kind == 'dock':
                add(prefix+'docks', p)
            if u.kind in BARRIERS:
                add(prefix+'barriers', p)
            if _siege(t):
                add(prefix+'siege', p)
            if mine and t.transport:
                add('own_transports', p)
            if t.footprint:
                add(prefix+'buildings', p)
                if _fort(t):
                    add(prefix+'forts', p)
            elif t.gathers:
                add(prefix+'workers', p)
            elif _soldier(t):
                add(prefix+('ships' if t.medium == 'water' else 'army'), p)
            if t.attack and u.finished and not (mine and u.inside):
                add('friendly_fire_reach' if mine else 'hostile_fire_reach', p,
                    t.attack*t.shots/max(t.reload, .1)/10., t.reach)
        elif ally and seen:
            add('allies', p)
        elif foe and not seen:
            if u.kind in BARRIERS:
                add('remembered_barriers', p)
            if t.footprint:
                add('remembered_buildings', p)
                if _fort(t):
                    add('remembered_forts', p)
            elif _soldier(t):
                add('remembered_army', p)
        for effect, vector in (('bonus', t.bonus), ('attack', t.attacks), ('armor', t.armors)):
            for category, strength in vector:
                modifiers.add((u.kind, effect, str(category), strength, mine))
        count, soldiers, center, forts, counts = formations[owner]
        linked = nodes.get(u.resource_id) if mine else None
        contained = containers.get(u.inside) if mine and u.inside else None
        tables['entities'].append(row('entities', [
            mine, ally, foe, seen, not seen, age, u.finished, *_xy(p, w, h), u.hp,
            u.hp/t.hp, u.hp < t.hp, _gap(p, home), home is not None,
            known is not None, delay if known else 0, dx, dy, hurt,
            bool(t.speed), bool(t.footprint), t.medium == 'water', bool(t.gathers),
            bool(t.attack), _fort(t), _siege(t), t.speed, t.sight, t.reach, t.minimum,
            t.attack, t.reload, t.windup, t.projectile, t.accuracy, t.shots, t.armor, t.shield,
            t.pierce, t.pop, sum(t.cost), t.seconds, t.hp, t.radius, t.garrison, t.transport,
            *seat_data, destination is not None, *_xy(destination, w, h), bool(target_kind),
            _gap(p, destination), threats(p), sum(dist(q, p) <= 8 for q in friends),
            sum(dist(q, p) <= 8 for q in enemy), count, len(soldiers), forts, counts[u.kind],
            sum(dist(q, p) <= 8 for q in soldiers), center is not None, *_xy(center, w, h),
            t.capacity, t.work_multiplier, linked is not None, bool(linked and not linked[3]),
            bool(contained), *_xy(contained.pos if contained else None, w, h)],
            [u.kind, t.group, verb, item, carrying, target_kind, contained.kind if contained else '']))
    for kind, effect, key, value, mine in sorted(modifiers):
        tables['modifiers'].append(row('modifiers', [value, mine], [kind, effect, key]))
    supply = Counter()
    sources = dict(getattr(view, 'harvest_sources', ()))
    depots = {k: [u.pos for u in live if k in types[u.kind].accepts] for k in RESOURCES}
    for handle, resource, pos, amount, medium, tick in view.resources:
        require(0 <= tick <= view.tick, 'future resource')
        supply[resource] += amount
        ds = depots.get(resource, ())
        near = min((dist(d, pos) for d in ds), default=0)
        if tick < view.tick:
            add('stale_nodes', pos)
        if resource in RESOURCES:
            add(resource, pos, amount/500.)
        tables['nodes'].append(row('nodes', [*_xy(pos, w, h), amount, medium == 'water',
            amount == 0, tick == view.tick, (view.tick-tick)/view.hz, _gap(pos, home),
            home is not None, near, bool(ds), assigned[handle], threats(pos)],
            [resource, sources.get(handle, '')]))
    for q in getattr(view, 'quotes', ()):
        tables['economy'].append(row('economy', [q.buy, q.sell, q.lot, 0], [q.item, 'quote']))
    for _, _, phase, goods in getattr(view, 'routes', ()):
        tables['economy'].append(row('economy', [0, 0, 0, goods], ['trade', phase]))
    reserved = sum(types[q].pop*n for q, n in queue.items() if q in types)
    space = view.limit-view.pop-reserved
    _seats(view, contacts, home, w, h, tables['seats'])
    _objectives(view, w, h, add, tables['objectives'])
    owned = _catalog(view, profile, live, queue, space, tables)
    tables['effects'], impact = mechanics.effects(view, rules, profile, owned, queue, menu)
    tables['options'] = _options(view, profile, menu, self_pos, by_handle, rules.types, threats,
                                 w, h, impact, owned)
    rel = getattr(view, 'relations', None)
    obj = getattr(view, 'objectives', None)
    known_enemies = [u for u in (*view.visible, *view.memory) if u.owner not in allied]
    age = min(((view.tick-u.tick)/view.hz for u in known_enemies), default=0)
    buildings = [u for u in live if types[u.kind].footprint]
    producers = {t.producer for t in (*types.values(), *techs.values())}
    rates_net = [(a-b)/delay for a, b in zip(view.stock, last_view.stock, strict=True)] if delay else [0.]*4
    feedback = feedback or [0.]*10
    grid = layers()
    trends = _trend(view, units, queue, types, workers, rates_net, supply, threats, feedback, bool(delay))
    tables['history'], current = timeline(series, view, feature, previous, menu.labels, trends, grid)
    tables['context'] = [row('context', [
        view.tick/view.hz, view.hz, view.age, view.pop, view.limit, view.pop_cap, space, reserved,
        space <= 0, sum(u.ready > view.tick for u in own), len(view.active_players),
        len((set(view.active_players) & allied)-{view.owner}),
        len(set(view.active_players)-allied), w, h, water, home is not None, bool(friends),
        sum(_gap(p, home) <= 14 for p in enemy) if home else 0, sum(u.hp < types[u.kind].hp for u in own),
        sum(bool(types[u.kind].gathers) and u.order.verb in ('guard', 'stop', 'idle') for u in live),
        sum(bool(types[u.kind].gathers) and types[u.kind].medium == 'water' for u in live),
        len(getattr(view, 'routes', ())), sum(bool(u.inside) for u in own),
        sum(u.kind == 'farm' for u in live), len(own)-len(live), len(buildings),
        sum(bool(u.queue) for u in buildings), sum(u.kind in producers and not u.queue for u in buildings),
        len(queued), sum(n for k, n in queue.items() if k in techs), len(view.disabled), len(nodes),
        len(view.visible), len(view.memory), age, bool(known_enemies), bool(delay), delay,
        bool(getattr(view, 'quotes', ())), obj is not None, rel is not None, getattr(rel, 'locked_teams', True),
        getattr(view, 'resign_pending', False), sum(bool(types[u.kind].transport) for u in live),
        len(getattr(obj, 'own_carried', ())), sum(len(r) for _, r in getattr(obj, 'own_stored', ())),
        *view.stock, *rates_net, *(bag[k] for bag in (cargo, workers, supply) for k in RESOURCES),
        *(rates.get(k, 0) for k in RESOURCES), *reserve, *_sum_cost(queued), *feedback,
        period or 0, period is not None, any(t > view.tick for _, t in getattr(rel, 'truces', ())),
        *(m in getattr(view, 'modules', ()) for m in MODULES)],
        [view.civ, *current[2], authority, 'with-water' if water else 'land'])]
    _matchups(view, menu, units, types, tables['matchups'], old, delay)
    state = dict(schema=SCHEMA_ID, tables=tables, map=grid+topology(terrain, units, view.owner),
                 choices=list(menu.options))
    return state, current
