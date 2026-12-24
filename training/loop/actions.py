"""Compile a seat's proposed orders into comparable legal interventions.

The bottom controller still supplies economy, construction, research and micro.
A production option changes only line orders from the named facilities. Modes
with identical resulting orders and duration share a single action.

Under a period scope a *_full option may also be a standing mandate. It is
legal with no order of its own while an unlocked producer is busy. Such an
option is waiting: nothing is paid or queued until a later beat rebuilds the
menu and rechecks stock, reserve, population, age, technology and producers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import dist

from .observation import BOWS, SCREENS, FORTS
from .protocol import digest, require

# Reserve and one-order options model different budgets without assuming a
# barracks, a stable, or a future refund. Full means all presently free sites.
PRODUCTION = ('base', 'bank', 'archer', 'skirmisher', 'scout', 'mix',
              'archer_full', 'skirmisher_full', 'scout_full', 'mix_full')
POSTURE = ('base', 'attack', 'defend', 'withdraw')
ACTIONS = tuple((prod, mode) for mode in POSTURE for prod in PRODUCTION)
ACTIONS_ID = digest(ACTIONS)
# Opt-in slot after every other label. The 40 slots above never move.
COMBINED = 'screen_scout_full'
LINES = (*BOWS, *SCREENS, 'scout', 'light_cavalry', 'hussar')
FIELD = ('attack', 'assault', 'move', 'guard', 'stop', 'patrol')


@dataclass(frozen=True)
class Option:
    index: int
    orders: tuple
    removed: tuple
    issued: tuple
    rally: tuple | None
    waiting: bool = False


def extra_names(extras):
    """Stable names for additional, explicitly authorized one-site interventions."""
    if extras is None:
        return ()
    require(isinstance(extras, dict) and set(extras) <= {'train', 'research', 'combined'}
            and type(extras.get('combined', False)) is bool, 'invalid extra order')
    out = []
    for verb in ('train', 'research'):
        keys = extras.get(verb, ())
        require(isinstance(keys, (list, tuple)) and all(isinstance(k, str) and 0 < len(k) <= 200
                and ':' not in k for k in keys) and len(set(keys)) == len(keys), 'bad item list')
        out.extend((verb+':'+name, 'base') for name in keys)
    if extras.get('combined'):
        out.append((COMBINED, 'base'))
    return tuple(out)


class Menu:
    def __init__(self, view, rules, base, *, tactics=False, reserve=(0, 0, 0, 0), extras=None,
                 scope='order', hold=None, gate=None, enforce=True):
        """hold is the bottom's live reservation on this View, see siege.held.

        gate is the ram quota of this beat, see siege.Gate. The base orders count first.
        Enforced, no option can spend the one or exceed the other. Otherwise breaches names
        every option that would, and hurried those that exceed the quota.
        """
        from sim.model import Order
        from sim.rules import producers, prerequisites
        from sim.session.orders import prepare
        require(len(reserve) == 4 and all(type(x) is int and x >= 0 for x in reserve),
                'invalid escrow')
        require(scope in ('order', 'period'), 'invalid order scope')
        self.scope = scope
        self.base = tuple(prepare(view, list(base), 4096))
        types, techs, _, supplies, aliases, disabled = rules.profile(view.civ, view.techs)
        complete = set(view.techs) | {u.kind for u in view.own if u.finished}
        players = set(view.allies) | {view.owner}
        foes = [c for c in view.visible if c.owner not in players]
        blocked = set(view.disabled) | set(disabled)
        live = [u for u in view.own if u.finished and not u.inside]
        homes = [u.pos for u in live if u.kind == 'town_center']
        home = homes[0] if homes else None
        army = [u for u in live if types[u.kind].attack and not types[u.kind].footprint
                and not types[u.kind].gathers and types[u.kind].medium == 'land']
        enemy = min(foes, key=lambda u: min((dist(v.pos, u.pos) for v in army),
                                            default=0), default=None)
        protected = tuple(o for o in self.base if not (o.verb == 'train' and o.item in LINES))
        available = [a-b for a, b in zip(view.stock, reserve, strict=True)]
        room = view.limit-view.pop-sum(types[k].pop for u in view.own for k in u.queue if k in types)
        known_costs = True
        fields = {u.id: u.kind for u in view.own if u.kind in supplies}
        for o in protected:
            if o.verb in ('build', 'train', 'research', 'renew'):
                # A renewal names a site, not an item. The engine charges that
                # site's full price or nothing, so its price is a safe bound.
                # An unidentified site still blocks. Order scope is unchanged.
                name = fields.get(o.target) if o.verb == 'renew' and scope == 'period' else o.item
                item = techs.get(name) if o.verb == 'research' else types.get(name)
                if item is None:
                    known_costs = False
                    continue
                available = [a-b for a, b in zip(available, item.cost, strict=True)]
                if o.verb == 'train':
                    room -= item.pop
            elif o.verb in ('tribute', 'buy', 'sell'):
                known_costs = False
        # Like in the bottom's own budget the reservation comes after its other orders. It can
        # empty a resource, but never blocks a line that does not need that resource.
        unheld = available
        if hold is not None:
            available = [max(min(a, 0), a-b) for a, b in zip(available, hold.cost, strict=True)]
        spendable, keep = available, hold is not None and enforce
        if not keep:
            available = unheld
        late = frozenset()  # units that no option may add on this beat
        if gate is not None and gate.quota is not None and gate.quota <= sum(
                o.verb == 'train' and o.item in gate.rams for o in protected):
            late = gate.rams
        engaged = {o.actor for o in protected}
        sites = sorted((u for u in live if not u.queue and u.id not in engaged),
                       key=lambda u: u.id)
        screens = sum(u.kind in SCREENS for u in live)
        bows = sum(u.kind in BOWS for u in live)

        def unlocked(pick):
            """Current name and definition of a line, or None while it is locked."""
            unit = aliases.get(pick, pick)
            item = types.get(unit)
            if item is None or unit in blocked or item.age > view.age or not prerequisites(
                    item, complete, aliases):
                return None
            return unit, item

        def standing(picks):
            """An unlocked line has a producer occupied by a paid queue or a base order."""
            return any(u.kind in producers(line[1], aliases) and (u.queue or u.id in engaged)
                       for line in map(unlocked, picks) if line for u in live)

        def combined():
            """Scouts from stables and screens from ranges. One order per building."""
            picks = ('scout', 'skirmisher')
            if scope != 'period':
                return (), 'period-only'
            if not known_costs:
                return (), 'unknown-reservation'
            lines = [unlocked(p) for p in picks]
            if not all(line and any(u.kind in producers(line[1], aliases) for u in live)
                       for line in lines):
                return (), 'unavailable'
            budget, slots, extra, used = list(available), room, [], set()
            reason = 'no-idle-producer'
            for unit, item in lines:
                for site in sites:
                    if site.id in used or site.kind not in producers(item, aliases):
                        continue
                    if item.pop > slots:
                        reason = 'population'
                        continue
                    if any(a < b for a, b in zip(budget, item.cost, strict=True)):
                        reason = 'resources-or-escrow'
                        continue
                    extra.append(Order(site.id, 'train', item=unit))
                    used.add(site.id)
                    slots -= item.pop
                    budget = [a-b for a, b in zip(budget, item.cost, strict=True)]
            return protected + tuple(extra), None if extra or standing(picks) else reason

        def production(name):
            if name == 'base':
                return self.base, None
            if name == 'bank':
                # A period can defer a new request that has not arrived yet.
                can_defer = scope == 'period' and any(u.kind in producer_kinds for u in live)
                return protected, None if can_defer or protected != self.base else 'nothing-to-defer'
            if not known_costs:
                return (), 'unknown-reservation'
            full = name.endswith('_full')
            line = name.removesuffix('_full')
            budget, slots, extra = list(available), room, []
            reason = 'no-idle-producer'
            for site in sites:
                pick = line
                if line == 'mix':
                    pick = 'skirmisher' if screens + sum(o.item in SCREENS for o in extra) <= (
                        bows + sum(o.item in BOWS for o in extra)) else 'archer'
                ready = unlocked(pick)
                if ready is None:
                    reason = 'unavailable'
                    continue
                unit, item = ready
                if site.kind not in producers(item, aliases):
                    continue
                if item.pop > slots:
                    reason = 'population'
                    continue
                if any(a < b for a, b in zip(budget, item.cost, strict=True)):
                    reason = 'resources-or-escrow'
                    continue
                extra.append(Order(site.id, 'train', item=unit))
                slots -= item.pop
                budget = [a-b for a, b in zip(budget, item.cost, strict=True)]
                if not full:
                    break
            if not extra and full and scope == 'period' and standing(
                    ('skirmisher', 'archer') if line == 'mix' else (line,)):
                return protected, None
            return protected + tuple(extra), None if extra else reason

        def posture(mode):
            if mode == 'base':
                return (), None
            if not tactics or not army:
                return (), 'no-tactical-authority-or-army'
            busy = {o.actor for o in protected if o.verb not in FIELD}
            units = [u for u in army if u.id not in busy]
            if not units:
                return (), 'no-free-army'
            if mode == 'attack':
                if enemy is None:
                    return (), 'no-visible-target'
                return tuple(Order(u.id, 'attack', target=enemy.id) for u in units), None
            if home is None:
                return (), 'no-home'
            threat = min(foes, key=lambda u: dist(home, u.pos), default=None)
            if mode == 'defend' and threat and dist(home, threat.pos) <= 14:
                return tuple(Order(u.id, 'attack', target=threat.id) for u in units), None
            # A friendly structure's center is not a legal destination. Stop
            # on the near side of it and leave the exact path to the simulator.
            approach = []
            for u in units:
                d = dist(home, u.pos)
                if d > 5:
                    p = tuple(a+4*(b-a)/d for a, b in zip(home, u.pos, strict=True))
                    approach.append(Order(u.id, 'move' if mode == 'withdraw' else 'assault', point=p))
                else:
                    approach.append(Order(u.id, 'guard'))
            return tuple(approach), None

        def extension(label):
            # Keep upgrades, builders and the economy intact. Only replace
            # not-yet-issued production requests from the controlled lines.
            verb, requested = label.split(':', 1)
            name = aliases.get(requested, requested) if verb == 'train' else requested
            spec = (types if verb == 'train' else techs).get(name)
            if (spec is None or name in blocked or name in aliases or spec.age > view.age
                    or not prerequisites(spec, complete, aliases)):
                return (), 'unavailable'
            if verb == 'train' and (spec.footprint or spec.pop > room):
                return (), 'not-trainable-or-population'
            if verb == 'research' and (name in view.techs or spec.new_age and spec.age != view.age
                    or any(name in u.queue for u in view.own)
                    or any(o.verb == verb and o.item == name for o in protected)):
                return (), 'duplicate-or-outdated-tech'
            if keep and verb == 'train' and name in late:
                return (), 'siege-pace'
            # Buying the reserved unit itself is what the reservation is for.
            budget = unheld if keep and verb == 'train' and name == hold.item else available
            if not known_costs or any(a < b for a, b in zip(budget, spec.cost, strict=True)):
                return (), 'resources-or-escrow'
            producer = next((u for u in sites if u.kind in producers(spec, aliases)), None)
            if producer is None:
                return (), 'no-idle-producer'
            return protected + (Order(producer.id, verb, item=name),), None

        def breaks(option):
            """Does this option take reserved stock for something else?"""
            cost = [0]*4
            for o in option.orders:
                if o.verb in ('train', 'research') and o not in protected and (
                        (o.verb, o.item) != ('train', hold.item)):
                    price = (techs if o.verb == 'research' else types)[o.item].cost
                    cost = [a+b for a, b in zip(cost, price, strict=True)]
            return any(b and b > a for a, b in zip(spendable, cost, strict=True))

        def hurries(option):
            """Does this option add a ram that the pace leaves for later?"""
            return any(o.verb == 'train' and o.item in late and o not in protected for o in option.orders)

        producer_kinds = {p for name in LINES if name in types and name not in blocked
                          for p in producers(types[name], aliases)}
        self.labels = ACTIONS + extra_names(extras)
        self.options = {}
        self.reasons = {}
        canonical = {}
        builds = {p: production(p) for p in PRODUCTION}
        if (COMBINED, 'base') in self.labels:
            builds[COMBINED] = combined()
        fronts = {m: posture(m) for m in POSTURE}
        for i, (prod, mode) in enumerate(self.labels):
            plan, a = builds[prod] if prod in builds else extension(prod)
            fight, b = fronts[mode]
            if a or b:
                self.reasons[i] = a or b
                continue
            ids = {o.actor for o in fight}
            plan = tuple(o for o in plan if o.actor not in ids) + fight
            # Equal current orders need not be equal actions. A period option
            # may refill or suppress a line after a facility becomes available.
            signature = (plan, self.mandate(i))
            if signature in canonical:
                self.reasons[i] = f'equivalent:{canonical[signature]}'
                continue
            canonical[signature] = i
            self.options[i] = Option(i, plan, tuple(o for o in self.base if o not in plan),
                                     tuple(o for o in plan if o not in self.base),
                                     enemy.pos if enemy else None,
                                     prod in builds and prod.endswith('_full')
                                     and builds[prod][0] == protected)
        self.hurried = frozenset(i for i, opt in self.options.items() if i and hurries(opt))
        self.breaches = self.hurried if hold is None else self.hurried | {
            i for i, opt in self.options.items() if i and breaks(opt)}
        require(not (keep and self.breaches), 'an option breaks the enforced siege plan')
        self.mask = tuple(i in self.options for i in range(len(self.labels)))
        require(self.mask[0], 'base orders must survive')

    def mandate(self, index):
        prod, _ = self.labels[index]
        if self.scope == 'order' or prod == 'base' or ':' in prod:
            return 'delegate'
        return prod if prod.endswith('_full') else 'defer'

    def resolve(self, pair):
        index = self.labels.index(pair)
        reason = self.reasons.get(index, '')
        if reason.startswith('equivalent:'):
            return int(reason.split(':')[1])
        return index if self.mask[index] else None

    def select(self, index, *, forced=False):
        if type(index) is not int or index not in self.options:
            if forced:
                raise ValueError('illegal intervention')
            return self.options[0], self.reasons.get(index, 'invalid-action') if type(index) is int else 'invalid-action'
        return self.options[index], None

    def trace(self, suggestion, option, reason):
        return dict(suggested=suggestion, action=option.index, permission=reason or 'accepted',
                    selected=list(self.labels[option.index]), mandate=self.mandate(option.index),
                    waiting=option.waiting,
                    override_causes=['production-reallocation' if o.verb == 'train' else 'posture-change'
                                     for o in option.removed],
                    mask=list(self.mask), blocked={str(i): s for i, s in self.reasons.items()},
                    overridden=[asdict(o) for o in option.removed],
                    issued=[asdict(o) for o in option.orders], rally=option.rally)


def fixed(view, menu, priority=None):
    """Visible-only rule for a common baseline and synthetic imitation labels."""
    enemies = [u for u in view.visible if u.owner not in view.allies and u.owner != view.owner]
    screens = sum(u.kind in SCREENS for u in enemies)
    bows = sum(u.kind in BOWS for u in enemies)
    spear = any(u.kind in ('spearman', 'pikeman', 'halberdier') for u in enemies)
    if priority is not None:
        require(isinstance(priority, (list, tuple)) and priority
                and all(p in PRODUCTION for p in priority), 'unknown fixed strategy')
    elif screens >= 3 and not spear:
        priority = ('scout_full', 'scout', 'skirmisher_full', 'skirmisher')
        if (COMBINED, 'base') in menu.labels:
            priority = (COMBINED, *priority)
    elif screens >= 3 or bows >= 3:
        priority = ('skirmisher_full', 'skirmisher', 'mix_full', 'mix')
    elif any(u.kind in FORTS for u in enemies) and view.age == 2 and view.stock[0] > 450:
        priority = ('bank',)
    else:
        priority = ('archer_full', 'archer')
    return next((i for p in priority if (i := menu.resolve((p, 'base'))) is not None), 0)
