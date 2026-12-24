"""Opt-in siege plan of one seat: the bottom's live reservation, escorts and ram orders.

A controller without a 'siege' option never reaches this module. With one, the public
Governor still decides everything. This wrapper only
  1. reads the reservation that Governor holds right now, by replaying its own Decisions
     on the same View and requiring the same orders. No price, stock or seat is assumed;
  2. optionally paces further rams, keeps a few soldiers with the rams and hands ram orders
     to tools/sim_siege_orders.py.
Nothing here sees the World, receipts or another seat, and nothing cancels a paid queue.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import dist
from pathlib import Path
import sys

from .protocol import require

SCHEMA = 'ab.loop.siege.v1'
# hold: the learner cannot spend the reservation. audit: it may, and every such option is named.
ESCROW = ('hold', 'audit')
FREE = (0, 0, 0, 0)
MICRO = Path(__file__).resolve().parents[2]/'tools'/'sim_siege_orders.py'
# Tiles. An escort further than LEASH from its ram waits for it or returns to it.
LEASH, GUARD, HOME = 5., 7.5, 14.
JITTER = 1.1


def settings(raw):
    """The exact, versioned option of one controller. None keeps the earlier behaviour."""
    if raw is None:
        return None
    require(isinstance(raw, dict) and raw.get('schema') == SCHEMA, 'unsupported siege plan version')
    require(set(raw) == {'schema', 'escrow', 'escorts'} and raw['escrow'] in ESCROW
            and type(raw['escorts']) is int and raw['escorts'] >= 0, 'invalid siege plan')
    return dict(raw)


def plan(escrow='hold', escorts=0):
    return settings(dict(schema=SCHEMA, escrow=escrow, escorts=escorts))


@dataclass(frozen=True)
class Hold:
    """What the bottom keeps back on this View. Only status 'held' withholds anything."""
    status: str
    item: str = ''
    site: str = ''
    cost: tuple = FREE


@lru_cache(maxsize=1)
def micro():
    """Load by path. AOE2_sim has its own package named tools, which can hide ours."""
    name = 'ab_loop_sim_siege_orders'
    spec = spec_from_file_location(name, MICRO)
    module = sys.modules[name] = module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def micro_id():
    return sha256(MICRO.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def held(governor, view, orders):
    """The live reservation behind orders the Governor just gave for this View.

    Decisions.produce holds the first siege unit, plus its missing workshop, only when it
    could neither queue the unit nor find that the site is impossible. Read exactly those facts.
    """
    if not governor.siege_reserve:
        return Hold('off')
    from sim.settlement import Decisions
    d = Decisions(governor, view)
    if d.siege is None:
        return Hold('none')
    name = d.aliases.get(d.siege.name, d.siege.name)
    require(d.orders() == list(orders), 'the bottom does not repeat its own decision')
    if any(o.verb == 'train' and o.item == name for o in orders):
        return Hold('ordered', name)
    if d.site_failed:
        return Hold('no-site', name)
    site = d.types[d.siege.producer]
    missing = not d.items[site.name] and not any(
        o and o.verb == 'build' and o.item == site.name for o in d.sent.values())
    return Hold('held', name, site.name if missing else '',
                tuple(a+(b if missing else 0) for a, b in zip(d.siege.cost, site.cost, strict=True)))


class Stack:
    """The bottom of one seat with its siege plan. State forks and replays with the seat."""
    def __init__(self, governor, options):
        from sim.settlement import Governor
        # A subclass may add orders after the budget, so its reservation would be a guess.
        require(type(governor) is Governor, 'a siege plan needs the plain public Governor')
        self.governor, self.options = governor, settings(options)
        require(self.options is not None, 'missing siege plan')
        self.modifier = (micro().SiegeOrderModifier(governor.rules, governor.grid.rows)
                         if self.options['escorts'] else None)

    def __call__(self, view):
        return self.propose(view)[0]

    def propose(self, view):
        """Orders for this beat and what they rest on. The note is for the menu and the trace."""
        orders = tuple(self.governor(view))
        note = dict(hold=held(self.governor, view, orders), deferred=(), escorts=(), rams={})
        if self.modifier is not None:
            orders, note['deferred'] = self._pace(view, orders)
            orders, note['escorts'] = self._escort(view, orders)
            orders = self.modifier.apply(view, orders)
            alive = {u.id for u in view.own}
            note['rams'] = {k: v for k, v in self.modifier.last_reasons.items() if k in alive}
        return orders, note

    def loop_state(self):
        from .memory import controller
        return dict(governor=controller(self.governor), options=self.options,
                    rams=None if self.modifier is None else
                    {f'{seat}/{ram}': asdict(s) for (seat, ram), s in self.modifier._states.items()},
                    reasons=None if self.modifier is None else self.modifier.last_reasons)

    def _types(self, view):
        return self.governor.rules.profile(view.civ, view.techs)

    def _pace(self, view, orders):
        """Leave further rams unordered until soldiers exist to walk with those already paid."""
        from sim.rules import prerequisites, producers
        tools = micro()
        types, _, _, _, aliases, disabled = self._types(view)
        rams = [o for o in orders if o.verb == 'train' and o.item in types
                and tools._is_melee_ram(types[o.item])]
        if not rams:
            return orders, ()
        roster = [u.kind for u in view.own if u.finished]+[k for u in view.own for k in u.queue if k in types]
        if not any(tools._is_melee_ram(types[k]) for k in roster):
            return orders, ()  # the reserved first ram
        if sum(tools._is_land_escort(types[k]) for k in roster) >= self.options['escorts']:
            return orders, ()
        done = set(view.techs) | {u.kind for u in view.own if u.finished}
        blocked = set(view.disabled) | set(disabled) | set(aliases)
        if not any(tools._is_land_escort(s) and s.name not in blocked and s.age <= view.age
                   and prerequisites(s, done, aliases) and done.intersection(producers(s, aliases))
                   for s in types.values()):
            return orders, ()  # waiting could never produce an escort
        return tuple(o for o in orders if o not in rams), tuple(rams)

    def _escort(self, view, orders):
        """Keep the nearest soldiers around the leading ram on its way to a known building."""
        from sim.model import Order
        tools = micro()
        types = self._types(view)[0]
        public = self.governor.rules.types  # another seat's upgrades are unknown
        given = {o.actor: o for o in orders}

        def free(u):
            verb = given[u.id].verb if u.id in given else u.order.verb
            return u.finished and not u.inside and verb in tools.MANAGED_VERBS
        rams = [u for u in view.own if free(u) and tools._is_melee_ram(types[u.kind])]
        foes = [c for c in view.visible if c.owner not in view.allies and c.owner != view.owner]
        seen = {c.id for c in foes}
        known = foes+[c for c in view.memory if c.owner not in view.allies
                      and c.owner != view.owner and c.id not in seen]
        sites = {p for s in public.values() for p in (s.producer, *s.producers) if p}
        goals = [c for c in known if public[c.kind].footprint and c.kind in sites]
        if not rams or not goals:
            return orders, ()
        soldiers = [u for u in view.own if free(u) and tools._is_land_escort(types[u.kind])]
        if len(soldiers) < self.options['escorts']:
            return orders, ()
        mobile = [c for c in foes if c.finished and tools._is_land_escort(public[c.kind])]
        homes = [u.pos for u in view.own if u.kind == self.governor.book['base'] and u.finished]
        if any(dist(c.pos, p) <= HOME for c in mobile for p in homes):
            return orders, ()  # the bottom defends its base first
        _, _, lead, goal = min((round(dist(u.pos, c.pos), 6), (u.id, c.id), u, c) for u in rams for c in goals)
        team = sorted(soldiers, key=lambda u: (round(dist(u.pos, lead.pos), 6), u.id))[:self.options['escorts']]
        close = min((c for c in mobile if any(dist(c.pos, r.pos) <= GUARD for r in rams)),
                    key=lambda c: (round(dist(c.pos, lead.pos), 6), c.id), default=None)
        wanted = {}
        for u in team:
            if close is not None:
                wanted[u.id] = Order(u.id, 'attack', close.id)
            elif dist(u.pos, lead.pos) <= LEASH:
                wanted[u.id] = Order(u.id, 'assault', point=goal.pos)
            elif dist(u.pos, goal.pos) < dist(lead.pos, goal.pos):
                wanted[u.id] = Order(u.id, 'guard')
            else:
                wanted[u.id] = Order(u.id, 'assault', point=lead.pos)
        current = {u.id: u.order for u in team}

        def news(o):
            """Repeating a command would restart its path and windup."""
            old = current[o.actor]
            near = (o.verb == old.verb == 'assault' and old.point is not None
                    and dist(o.point, old.point) <= JITTER)
            return () if o == old or near else (o,)
        out = [o for o in orders if o.actor not in wanted]
        return tuple(out)+tuple(o for k in sorted(wanted) for o in news(wanted[k])), tuple(sorted(wanted))


def trace(options, note, *, breaches=(), action=None):
    """Host-side record of one beat. It has no path into the policy input."""
    hold = note['hold']
    return dict(schema=SCHEMA, escrow=options['escrow'], status=hold.status, item=hold.item,
                site=hold.site, cost=list(hold.cost), breaches=sorted(breaches),
                replanned=action in breaches, deferred=[asdict(o) for o in note['deferred']],
                escorts=list(note['escorts']), rams={str(k): v for k, v in sorted(note['rams'].items())})
