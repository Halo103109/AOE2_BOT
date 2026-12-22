"""Compile a seat's proposed orders into comparable legal interventions.

The bottom controller still supplies economy, construction, research and micro.
A production option changes only line orders from the named facilities. Modes
with different names but identical resulting orders share a single action.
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
LINES = (*BOWS, *SCREENS, 'scout', 'light_cavalry', 'hussar')
FIELD = ('attack', 'assault', 'move', 'guard', 'stop', 'patrol')


@dataclass(frozen=True)
class Option:
    index: int
    orders: tuple
    removed: tuple
    issued: tuple
    rally: tuple | None


class Menu:
    def __init__(self, view, rules, base, *, tactics=False, reserve=(0, 0, 0, 0)):
        from sim.model import Order
        from sim.rules import producers, prerequisites
        from sim.session.orders import prepare
        require(len(reserve) == 4 and all(type(x) is int and x >= 0 for x in reserve),
                'invalid escrow')
        self.base = tuple(prepare(view, list(base), 4096))
        types, techs, _, _, aliases, disabled = rules.profile(view.civ, view.techs)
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
        for o in protected:
            if o.verb in ('build', 'train', 'research', 'renew'):
                item = techs.get(o.item) if o.verb == 'research' else types.get(o.item)
                if item is None:
                    known_costs = False
                    continue
                available = [a-b for a, b in zip(available, item.cost, strict=True)]
                if o.verb == 'train':
                    room -= item.pop
            elif o.verb in ('tribute', 'buy', 'sell'):
                known_costs = False
        engaged = {o.actor for o in protected}
        sites = sorted((u for u in live if not u.queue and u.id not in engaged),
                       key=lambda u: u.id)
        screens = sum(u.kind in SCREENS for u in live)
        bows = sum(u.kind in BOWS for u in live)

        def production(name):
            if name == 'base':
                return self.base, None
            if name == 'bank':
                return protected, None if protected != self.base else 'nothing-to-defer'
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
                unit = aliases.get(pick, pick)
                item = types.get(unit)
                if item is None or unit in blocked or item.age > view.age or not prerequisites(
                        item, complete, aliases):
                    reason = 'unavailable'
                    continue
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

        self.options = {}
        self.reasons = {}
        canonical = {}
        builds = {p: production(p) for p in PRODUCTION}
        fronts = {m: posture(m) for m in POSTURE}
        for i, (prod, mode) in enumerate(ACTIONS):
            plan, a = builds[prod]
            fight, b = fronts[mode]
            if a or b:
                self.reasons[i] = a or b
                continue
            ids = {o.actor for o in fight}
            plan = tuple(o for o in plan if o.actor not in ids) + fight
            if plan in canonical:
                self.reasons[i] = f'equivalent:{canonical[plan]}'
                continue
            canonical[plan] = i
            self.options[i] = Option(i, plan, tuple(o for o in self.base if o not in plan),
                                     tuple(o for o in plan if o not in self.base),
                                     enemy.pos if enemy else None)
        self.mask = tuple(i in self.options for i in range(len(ACTIONS)))
        require(self.mask[0], 'base orders must survive')

    def resolve(self, pair):
        index = ACTIONS.index(pair)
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
    elif screens >= 3 or bows >= 3:
        priority = ('skirmisher_full', 'skirmisher', 'mix_full', 'mix')
    elif any(u.kind in FORTS for u in enemies) and view.age == 2 and view.stock[0] > 450:
        priority = ('bank',)
    else:
        priority = ('archer_full', 'archer')
    return next((i for p in priority if (i := menu.resolve((p, 'base'))) is not None), 0)
