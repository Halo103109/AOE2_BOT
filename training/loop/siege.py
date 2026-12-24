"""Opt-in siege plan of one seat: the bottom's live reservation, escorts and ram orders.

A controller without a 'siege' option never reaches this module. With one, the public
Governor still decides everything. This wrapper only
  1. reads the reservation that Governor holds right now, by replaying its own Decisions
     on the same View and requiring the same orders. No price, stock or seat is assumed;
  2. optionally paces further rams, keeps a few soldiers with the rams and hands ram orders
     to tools/sim_siege_orders.py. The pace is one quota per beat, see Gate. It binds the
     bottom's own orders and the learner's menu alike.
Nothing here sees the World, receipts or another seat, and nothing cancels a paid queue.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil, dist
from pathlib import Path
import sys

from .protocol import require

SCHEMA = 'ab.loop.siege.v1'
# v2 only adds 'pace'. A v1 plan keeps its meaning: the number of soldiers alone decides.
PACED = 'ab.loop.siege.v2'
# hold: the learner can neither spend the reservation nor exceed the pace.
# audit: it may do both, and every such option is named.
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
    require(isinstance(raw, dict) and raw.get('schema') in (SCHEMA, PACED), 'unsupported siege plan version')
    paced = raw['schema'] == PACED
    require(set(raw) == {'schema', 'escrow', 'escorts'} | ({'pace'} if paced else set())
            and raw['escrow'] in ESCROW and type(raw['escorts']) is int and raw['escorts'] >= 0,
            'invalid siege plan')
    require(not paced or raw['pace'] == 'threat' and raw['escorts'], 'invalid siege pace')
    return dict(raw)


def plan(escrow='hold', escorts=0, pace='count'):
    """pace 'count' waits for the escorts. 'threat' waits only while outnumbered, and not for long."""
    if pace == 'count':
        return settings(dict(schema=SCHEMA, escrow=escrow, escorts=escorts))
    return settings(dict(schema=PACED, escrow=escrow, escorts=escorts, pace=pace))


def experimental(options):
    """Escorts and both ram paces did worse than the reservation alone. They stay for comparison only."""
    return bool(options and options['escorts'])


@dataclass(frozen=True)
class Hold:
    """What the bottom keeps back on this View. Only status 'held' withholds anything."""
    status: str
    item: str = ''
    site: str = ''
    cost: tuple = FREE


@dataclass(frozen=True)
class Gate:
    """How many more rams may be ordered on this beat, by whoever orders them.

    quota None sets no limit. Paid queues are counted, never touched. The other fields say why.
    news tells why an earlier wait or its permit ended on this View, see Stack._news.
    """
    status: str = 'off'
    quota: int | None = None
    rams: frozenset = frozenset()
    soldiers: int = 0
    threats: int = 0
    fielded: int = 0
    queued: int = 0
    goal: bool = False
    until: int | None = None
    news: str = ''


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
        # Pace 'threat' only. When the present wait ends, and what the last View showed: the rams
        # ever fielded, the paid rams of each workshop, and the workshops that could take one more.
        self.until, self.seen, self.queues, self.able = None, set(), None, frozenset()

    def __call__(self, view):
        return self.propose(view)[0]

    def propose(self, view):
        """Orders for this beat and what they rest on. The note is for the menu and the trace."""
        orders = tuple(self.governor(view))
        note = dict(hold=held(self.governor, view, orders), gate=Gate(), deferred=(), escorts=(), rams={})
        if self.modifier is not None:
            note['gate'] = self._gate(view)
            orders, note['deferred'] = self._pace(note['gate'], orders)
            orders, note['escorts'] = self._escort(view, orders)
            orders = self.modifier.apply(view, orders)
            alive = {u.id for u in view.own}
            note['rams'] = {k: v for k, v in self.modifier.last_reasons.items() if k in alive}
        return orders, note

    def loop_state(self):
        from .memory import controller
        return dict(governor=controller(self.governor), options=self.options,
                    wait=[self.until, self.seen, self.queues, self.able],
                    rams=None if self.modifier is None else
                    {f'{seat}/{ram}': asdict(s) for (seat, ram), s in self.modifier._states.items()},
                    reasons=None if self.modifier is None else self.modifier.last_reasons)

    def _types(self, view):
        return self.governor.rules.profile(view.civ, view.techs)

    def _foes(self, view):
        """Known enemy production sites, and the enemy soldiers in sight right now."""
        public = self.governor.rules.types  # another seat's upgrades are unknown
        foes = [c for c in view.visible if c.owner not in view.allies and c.owner != view.owner]
        seen = {c.id for c in foes}
        known = foes+[c for c in view.memory if c.owner not in view.allies
                      and c.owner != view.owner and c.id not in seen]
        sites = {p for s in public.values() for p in (s.producer, *s.producers) if p}
        return ([c for c in known if public[c.kind].footprint and c.kind in sites],
                [c for c in foes if c.finished and micro()._is_land_escort(public[c.kind])])

    def _news(self, view, queues, fielded):
        """Was a ram paid since the last View? Compare each workshop, never the total.

        One queue can be lost while another one is paid. 'paid': a workshop holds more rams than
        before. 'unknown': a workshop that could have been given a ram is gone, or a ram appeared
        that no queue explains. Only idle workshops get orders, so a lost queue alone is no news.
        """
        if self.queues is None:
            return ''
        if any(n > self.queues.get(k, 0) for k, n in queues.items()):
            return 'paid'
        gone = sum(max(0, n-queues.get(k, 0)) for k, n in self.queues.items())
        lost = self.able-{u.id for u in view.own}
        return 'unknown' if lost or len(fielded-self.seen) > gone else ''

    def _gate(self, view):
        """One ram quota for this beat. It never depends on who asks or on what was ordered."""
        from sim.rules import prerequisites, producers
        tools, need, paced = micro(), self.options['escorts'], self.options['schema'] == PACED
        types, _, _, _, aliases, disabled = self._types(view)
        rams = frozenset(k for k, s in types.items() if tools._is_melee_ram(s))
        live = [u for u in view.own if u.finished]
        queue = [k for u in view.own for k in u.queue if k in types]
        fielded = {u.id for u in live if u.kind in rams}
        queued = sum(k in rams for k in queue)
        soldiers = sum(tools._is_land_escort(types[k]) for k in [*(u.kind for u in live), *queue])
        done = set(view.techs) | {u.kind for u in live}
        blocked = set(view.disabled) | set(disabled) | set(aliases)

        def ready(wanted):
            return [s for s in types.values() if wanted(s) and s.name not in blocked and s.age <= view.age
                    and prerequisites(s, done, aliases)]
        escorts = ready(tools._is_land_escort)
        # The fastest soldier of every building that can train one.
        sites = [min(t) for u in live if (t := [s.seconds for s in escorts if u.kind in producers(s, aliases)])]
        goals, threats = self._foes(view)
        news, able = '', frozenset()
        if paced:
            queues = {u.id: n for u in view.own if (n := sum(k in rams for k in u.queue))}
            news = self._news(view, queues, fielded)
            if news:
                self.until = None  # the last permit is used, or may be
            self.seen |= fielded
            self.queues = queues
            able = frozenset(u.id for s in ready(tools._is_melee_ram) for u in live
                             if not u.queue and u.kind in producers(s, aliases)
                             and all(a >= b for a, b in zip(view.stock, s.cost, strict=True)))

        def patience():
            """The wait starts once a ram could be paid. It lasts as long as the missing soldiers take."""
            if self.until is None and able:
                rounds = ceil((need-soldiers)/len(sites))
                self.until = view.tick+ceil(rounds*max(sites)*view.hz)
            return self.until is None or view.tick < self.until
        if soldiers >= need:
            status, quota = 'enough', None
        elif not sites:
            status, quota = 'no-source', None  # waiting could never produce an escort
        elif paced and len(threats) <= soldiers:
            status, quota = 'clear', None
        elif not fielded and not queued:
            status, quota = 'first', 1
        elif not paced or patience():
            status, quota = 'closed', 0
        else:
            status, quota = 'expired', 1
        if status == 'enough':
            self.until = None  # losing sight of an enemy is no reason to wait all over again
        # Where a ram may be paid before the next View. An enforced quota of 0 leaves none.
        self.able = able if quota != 0 or self.options['escrow'] == 'audit' else frozenset()
        return Gate(status, quota, rams, soldiers, len(threats), len(fielded), queued, bool(goals), self.until, news)

    @staticmethod
    def _pace(gate, orders):
        """Leave the bottom's rams beyond the quota unordered."""
        if gate.quota is None:
            return orders, ()
        late = [o for o in orders if o.verb == 'train' and o.item in gate.rams][gate.quota:]
        return tuple(o for o in orders if o not in late), tuple(late)

    def _escort(self, view, orders):
        """Keep the nearest soldiers around the leading ram on its way to a known building."""
        from sim.model import Order
        tools = micro()
        types = self._types(view)[0]
        given = {o.actor: o for o in orders}

        def free(u):
            verb = given[u.id].verb if u.id in given else u.order.verb
            return u.finished and not u.inside and verb in tools.MANAGED_VERBS
        rams = [u for u in view.own if free(u) and tools._is_melee_ram(types[u.kind])]
        goals, mobile = self._foes(view)
        if not rams or not goals:
            return orders, ()
        soldiers = [u for u in view.own if free(u) and tools._is_land_escort(types[u.kind])]
        if len(soldiers) < self.options['escorts']:
            return orders, ()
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


def trace(options, note, *, breaches=(), hurried=(), action=None):
    """Host-side record of one beat. It has no path into the policy input.

    breaches names every option against the plan, hurried those among them that exceed the pace.
    """
    hold = note['hold']
    pace = {k: v for k, v in asdict(note['gate']).items() if k != 'rams'}
    return dict(schema=options['schema'], escrow=options['escrow'], status=hold.status, item=hold.item,
                site=hold.site, cost=list(hold.cost), breaches=sorted(breaches),
                replanned=action in breaches, pace=dict(pace, breaches=sorted(hurried)),
                deferred=[asdict(o) for o in note['deferred']],
                escorts=list(note['escorts']), rams={str(k): v for k, v in sorted(note['rams'].items())})
