"""Read the real World once per recorded step. Never writes to it, asks it to compute, or caches in it.

Stocks, population, positions and hit points come from the state. Payments, refunds and
deliveries come from the engine's own ledger and event log, and every step proves that they
explain the stock exactly. Anything unexplained refuses the recording.
"""
from __future__ import annotations

from collections import Counter
from math import floor, hypot

from training.loop.protocol import require

from .schema import (GRID, GRID_CHANNELS, LEDGER, NAMES, OWN_CHANNELS, PURPOSES, RESOURCES, STRUCTURES,
                     TERRAIN_CHANNELS, UNIT_CLASSES)

ZERO = (0, 0, 0, 0)
UNITS = (*UNIT_CLASSES, 'other_unit')
COMBAT = ('combat', 'carrier_lost')


def classes(rules):
    """Role of every type, derived from what the public rules let it do."""
    makes = {}
    for s in rules.types.values():
        for producer in filter(None, (s.producer, *s.producers)):
            makes.setdefault(producer, []).append(s)
    out = {}
    for name, s in rules.types.items():
        mobile = [m for m in makes.get(name, ()) if not m.footprint]
        if not s.footprint:
            role = ('worker' if s.gathers else 'siege' if s.group == 'siege'
                    else 'military' if s.attack else 'other_unit')
        elif any(m.gathers and m.medium == 'land' for m in mobile):
            role = 'town_center'
        elif mobile:
            role = 'production'
        elif name in rules.supplies:
            role = 'field'
        else:
            role = 'defense' if s.attack else 'building'
        out[name] = role
    return out


def owner_of(uid):
    """World.spawn builds an id as (owner << 32) + sequence."""
    return uid >> 32


def position(world, unit):
    """Someone inside a building or carrier stands where the outermost host stands."""
    seen = set()
    while unit.inside and unit.inside in world.units and unit.id not in seen:
        seen.add(unit.id)
        unit = world.units[unit.inside]
    return unit.x, unit.y


class Flows:
    """Running totals from the append-only event log, one update per event."""
    def __init__(self, world):
        self.roles = classes(world.rules)
        self.price = {k: sum(s.cost) for k, s in world.rules.types.items()}
        self.techs = world.rules.techs
        self.entities = {}   # id -> [owner, kind at creation]
        self.sites = {}      # unfinished building -> kind
        self.totals = {k: Counter() for k in world.players}
        self.cursor = 0

    def read(self, world):
        """Consume what the last recorded step appended. Returns the notable facts in it."""
        news = world.events[self.cursor:]
        self.cursor = len(world.events)
        return [fact for e in news for fact in self._event(e) or ()]

    def _payment(self, owner, purpose, cost):
        self.totals[owner]['paid_for.'+purpose] += sum(cost)

    def _purpose(self, item):
        if item in self.techs:
            return 'age_up' if self.techs[item].new_age else 'research'
        return self.roles[item]

    def _gone(self, e, why):
        """A unit or building left the world. Returns its owner, role, kind and list price."""
        uid = e['actor']
        require(uid in self.entities, 'an unknown object left the world')
        owner, _ = self.entities.pop(uid)
        site = self.sites.pop(uid, None)
        kind = e['kind_name']
        role = self.roles[kind]
        loss = 'site' if site else role if role in UNITS else 'building'
        t = self.totals[owner]
        if why == 'removed':
            t['lost.removed.price'] += self.price[kind]
        else:
            t[f'lost.{loss}.count'] += 1
            t[f'lost.{loss}.price'] += self.price[kind]
            if e['reason'] == 'retired':
                t['lost.retired.price'] += self.price[kind]
        return owner, 'site' if site else role, kind

    def _event(self, e):
        kind, uid, tick = e['event'], e['actor'], e['tick']
        if kind == 'spawn':
            self.entities[uid] = [e['owner'], e['kind_name']]
            if e['foundation']:
                self.sites[uid] = e['kind_name']
        elif kind == 'queued':
            self._payment(owner_of(uid), self._purpose(e['item']), e['cost'])
        elif kind == 'foundation':
            self._payment(owner_of(uid), 'building', e['cost'])
        elif kind == 'reseeding':
            self._payment(e['owner'], 'renewal', e['cost'])
        elif kind == 'repair_paid':
            self._payment(e['owner'], 'repair', e['cost'])
        elif kind == 'trained':
            self.totals[e['owner']][f'finished.{self.roles[e["kind_name"]]}.count'] += 1
        elif kind == 'constructed':
            self.sites.pop(uid, None)
            self.totals[e['owner']]['finished.building.count'] += 1
        elif kind == 'renewed':
            self.totals[e['owner']]['finished.renewal.count'] += 1
        elif kind == 'researched':
            self.totals[e['owner']]['finished.research.count'] += 1
            if self.techs[e['item']].new_age:
                return [dict(event='age_up', tick=tick, side=e['owner'], kind=e['item'], reason='researched')]
        elif kind == 'damage':
            entity = self.entities.get(e['target'])
            require(entity is not None, 'damage to an unknown object')
            target = 'unit' if self.roles[entity[1]] in UNITS else 'structure'
            self.totals[entity[0]]['damage_taken.'+target] += e['damage']
        elif kind in ('build_cancelled', 'replaced_wall'):
            # A cancelled renewal leaves the finished field standing.
            if not e.get('renewing'):
                self.entities.pop(uid, None)
                self.sites.pop(uid, None)
        elif kind in ('death', 'removed'):
            owner, role, name = self._gone(e, kind)
            fact = dict(tick=tick, side=owner, kind=name, reason=e['reason'])
            if role in ('town_center', 'production'):
                return [dict(fact, event=role+'_lost')]
            if role in UNITS and e['reason'] in COMBAT:
                return [dict(fact, event='combat_death', price=self.price[name])]


def reconcile(world, flows):
    """Double entry: opening stock plus every recorded reason is the current stock."""
    for k, p in world.players.items():
        def total(reason):
            return p.totals.get(reason, ZERO)
        for i, name in enumerate(RESOURCES):
            expected = (p.slot.stock[i]+total('delivered')[i]+total('refund')[i]-total('spent')[i]
                        + total('trade_in')[i]-total('trade_out')[i]+total('objective_in')[i])
            require(expected == p.stock[i], f'unexplained {name} stock')
        paid = sum(flows.totals[k]['paid_for.'+purpose] for purpose in PURPOSES)
        require(paid == sum(total('spent')), 'a payment has no recorded purpose')


class Terrain:
    """Which map tiles belong to which cell. Both players share these absolute coordinates."""
    def __init__(self, world):
        grid = world.grid
        self.width, self.height = grid.width, grid.height
        self.diagonal = hypot(self.width, self.height)
        self.tiles = [[0]*GRID for _ in range(GRID)]
        land, high = ([[0]*GRID for _ in range(GRID)] for _ in range(2))
        for y in range(self.height):
            for x in range(self.width):
                i, j = self.cell((x+.5, y+.5))
                self.tiles[i][j] += 1
                land[i][j] += grid.rows[y][x] in '.='
                high[i][j] += grid.heights[y][x]
        self.mask = [[int(n > 0) for n in line] for line in self.tiles]
        self.cells = sum(map(sum, self.mask))

        def mean(plane):
            return [[round(v/n, 6) if n else 0 for v, n in zip(a, b)] for a, b in zip(plane, self.tiles)]
        self.land, self.elevation = mean(land), mean(high)

    def cell(self, point):
        """(row, column). Row 0 holds the smallest y, column 0 the smallest x."""
        x, y = point
        return (min(GRID-1, max(0, floor(y*GRID/self.height))),
                min(GRID-1, max(0, floor(x*GRID/self.width))))


def _plane():
    return [[0]*GRID for _ in range(GRID)]


def _center(points):
    if not points:
        return None
    return sum(p[0] for p in points)/len(points), sum(p[1] for p in points)/len(points)


class Side:
    """One player's units and buildings, summed in a single pass."""
    def __init__(self, world, flows, terrain, k):
        p = world.players[k]
        self.player = p
        self.n, self.points = Counter(), {}
        self.planes = {name: _plane() for name in OWN_CHANNELS}
        self.age_job = None
        self.techs = 0
        self.present = set()
        for u in world.units.values():
            if u.owner == k:
                self._add(world, flows, terrain, u)

    def _mark(self, terrain, point, **amounts):
        i, j = terrain.cell(point)
        for name, v in amounts.items():
            self.planes[name.replace('__', '.')][i][j] += v

    def _add(self, world, flows, terrain, u):
        n, role, price = self.n, flows.roles[u.kind], flows.price[u.kind]
        spec = self.player.types[u.kind]
        point = position(world, u)
        if u.cargo:
            n['carried.'+u.cargo_kind] += u.cargo
        self.present.add(terrain.cell(point))
        if role in UNITS:
            self._unit(world, terrain, u, role, price, spec, point)
            return
        # A field under renewal is still a finished building. Only a new one is a site.
        if u.builders_needed and not u.renewing:
            n['site.count'] += 1
            n['site.price'] += price
            return
        n['structure.all.price'] += price
        n[f'structure.{role}.count'] += 1
        n[f'structure.{role}.hp'] += u.hp
        n[f'structure.{role}.full'] += spec.hp
        self.points.setdefault('structure', []).append(point)
        self.points.setdefault(role, []).append(point)
        self._mark(terrain, point, structure__count=1)
        if role != 'building':
            self._mark(terrain, point, **{role+'__count': 1})
        if spec.accepts and role != 'town_center':
            n['structure.dropoff.count'] += 1
            self._mark(terrain, point, dropoff__count=1)
        if role in ('town_center', 'production') and not u.queue:
            n['queue.idle_producers.count'] += 1
        for job in u.queue:
            n['queue.price'] += sum(job.spent)
            if job.item in flows.techs:
                self.techs += 1
                if flows.techs[job.item].new_age:
                    self.age_job = job.ticks/world.hz
            else:
                n[f'queue.{flows.roles[job.item]}.count'] += 1

    def _unit(self, world, terrain, u, role, price, spec, point):
        n, left = self.n, price*u.hp/spec.hp
        n[f'unit.{role}.count'] += 1
        n[f'unit.{role}.price'] += price
        n[f'unit.{role}.surviving_value'] += left
        self.points.setdefault(role, []).append(point)
        if role == 'military':
            n[f'army.{spec.group}.count'] += 1
            self._mark(terrain, point, military__count=1, military__surviving_value=left)
        elif role == 'siege':
            self._mark(terrain, point, siege__surviving_value=left)
        elif role == 'worker':
            self._mark(terrain, point, worker__count=1)
            verb = u.order.verb
            if verb == 'gather' and u.order.target in world.nodes:
                n[f'work.{world.nodes[u.order.target].kind}.count'] += 1
            elif verb in ('finish', 'repair'):
                n['work.building.count'] += 1
            elif verb == 'idle' and not u.inside:
                n['work.idle.count'] += 1

    @property
    def base(self):
        return _center(self.points.get('town_center') or self.points.get('structure'))


def _values(world, flows, terrain, side, other, wild):
    """Every base field of one player, in physical units. None means not measurable now."""
    p, n = side.player, side.n
    v = {'clock.elapsed': world.tick/world.hz, 'clock.remaining': max(0, world.limit-world.tick)/world.hz,
         'population.used': p.pop, 'population.reserved': p.reserved, 'population.limit': p.limit,
         'population.cap': p.slot.cap, 'age.current': p.age, 'age.advancing': int(side.age_job is not None),
         'age.remaining': side.age_job, 'tech.completed': len(p.techs), 'tech.in_progress': side.techs}
    for i, r in enumerate(RESOURCES):
        v['stock.'+r] = p.stock[i]
        for name, reason in LEDGER.items():
            v[f'ledger.{name}.{r}'] = p.totals.get(reason, ZERO)[i]
    for role in STRUCTURES:
        full = n[f'structure.{role}.full']
        v[f'structure.{role}.hp_fraction'] = n[f'structure.{role}.hp']/full if full else None
    v['asset.price'] = (sum(p.stock)+sum(n['carried.'+r] for r in RESOURCES)+n['structure.all.price']
                        + sum(n[f'unit.{k}.price'] for k in UNITS))
    base, rival, army = side.base, other.base, _center(side.points.get('military'))
    for name, at in (('worker', _center(side.points.get('worker'))), ('military', army), ('base', base)):
        v[f'position.{name}.x'] = at[0]/terrain.width if at else None
        v[f'position.{name}.y'] = at[1]/terrain.height if at else None
    for name, goal in (('to_own_base', base), ('to_enemy_base', rival)):
        v['position.military.'+name] = (hypot(army[0]-goal[0], army[1]-goal[1])/terrain.diagonal
                                        if army and goal else None)
    alone = side.present-other.present
    v['control.exclusive_cells'] = len(alone)/terrain.cells
    v['control.contested_cells'] = len(side.present & other.present)/terrain.cells
    total = sum(wild.values())
    v['control.exclusive_resources'] = sum(a for cell, a in wild.items() if cell in alone)/total if total else None
    flow = flows.totals[p.slot.id]
    for name in NAMES:
        if name not in v:
            v[name] = flow[name] if name.startswith(('paid_for.', 'finished.', 'lost.', 'damage_taken.')) else n[name]
    return [None if v[name] is None else round(v[name], 6) for name in NAMES]


class Meter:
    """All measurements of one recording, in order."""
    def __init__(self, world):
        self.flows, self.terrain = Flows(world), Terrain(world)

    def news(self, world):
        return self.flows.read(world)

    def read(self, world):
        """{side: (base values, grid)}. Call news() first so the flows cover this state."""
        require(self.flows.cursor == len(world.events), 'unread engine events')
        reconcile(world, self.flows)
        keys = sorted(world.players)
        sides = {k: Side(world, self.flows, self.terrain, k) for k in keys}
        resources, wild = {r: _plane() for r in RESOURCES}, Counter()
        for node in world.nodes.values():
            if node.amount and not node.farm:
                i, j = self.terrain.cell(node.pos)
                resources[node.kind][i][j] += node.amount
                wild[i, j] += node.amount
        shared = dict(zip(TERRAIN_CHANNELS, (self.terrain.land, self.terrain.elevation, *resources.values())))
        out = {}
        for k, other in zip(keys, keys[::-1]):
            planes = {**sides[k].planes, **shared}
            out[k] = (_values(world, self.flows, self.terrain, sides[k], sides[other], wild),
                      [[[round(v, 6) for v in line] for line in planes[c]] for c in GRID_CHANNELS])
        return out
