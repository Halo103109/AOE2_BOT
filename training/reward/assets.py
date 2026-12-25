"""What each side owns, and why it changed, read from the real World without ever writing to it.

Every resource unit is counted in one place only: stock, cargo, a paid queue, a unit, a building, a site,
a field or a finished technology. A thing is worth what was really paid for it, never its list price at
the time of reading, so an upgrade creates no value. Only the opening objects have no payment. They take
the price of the opening rules.

Book follows the engine's event log and then compares its own picture with the state of the world: every
object, hit point, queue, stock and cargo. A difference refuses the recording. Nothing is estimated,
and an unknown event or an unsupported mechanism is refused too, because silence would hide a leak.

The engine logs no single harvest. If a field lost food and hit points between the same two known states,
their order is unknown and so is the share of each. The sum is exact and gets the reason 'field_unsplit'.

Values are vectors of food, wood, gold and stone. Prices are applied later, see potential.py.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from training.loop.sim_evidence import need

LEDGER = 'aoe2.reward.assets.v2'       # v1 had no 'field_unsplit' and gave such a sum an invented split
RESOURCES = ('food', 'wood', 'gold', 'stone')
CATEGORIES = ('stock', 'carried', 'queue', 'units', 'buildings', 'sites', 'fields', 'technology')
# Why the total of one side changed. Positive is a gain of that side.
REASONS = {
    'gathered': 'cargo loaded from the map or from an own field',
    'field_harvested': 'food taken out of an own field, against what its sowing cost',
    'field_decayed': 'food of an own field that rotted',
    'field_unsplit': 'harvest and changed hit points of an own field together, where no evidence tells their shares',
    'cargo_lost': 'cargo of a worker that left the world',
    'damage': 'hit points lost, as a share of the payment',
    'healed': 'hit points regained by healing or regeneration',
    'killed': 'what was left of an object destroyed in combat, such as the unbuilt part of a site or a sowing',
    'retired': 'what was left of an own object the player removed',
    'carrier_lost': 'what was left of passengers that died with their carrier',
    'cleared': 'what was left of an object the engine removed from a defeated player',
    'queue_lost': 'payments in the queue of a producer that was destroyed',
    'queue_refund': 'refund of a cancelled job minus its payment, zero for a full refund',
    'repair_paid': 'payments for repairs',
    'repair_restored': 'hit points that a repair gave back, as a share of the payment',
    'construction': 'work on a damaged site. An undamaged site keeps its whole payment',
    'site_cancelled': 'refund of a cancelled site minus what the site was worth',
    'renewal_cancelled': 'refund of a cancelled sowing minus its payment',
    'renewal_finished': 'a sowing became a field that still has its old damage',
    'upgrade': 'rounding when a technology changes hit points or the food of a field',
    'rounding': 'the engine rounds hit points to six digits',
}
# Pure transfers. They leave the total as it was and are listed only as evidence of real payments.
TRANSFERS = ('delivered', 'paid_queue', 'paid_site', 'paid_renewal', 'paid_repair', 'refunded')

TOTALS = frozenset(('spent', 'refund', 'collected', 'delivered', 'lost', 'interrupted'))
# Trade, tribute, capture, relics and wall replacement move value in ways this version does not follow.
UNSUPPORTED_SYSTEMS = frozenset(('relations', 'aid', 'objectives', 'fortifications', 'livestock'))
NEUTRAL = frozenset((
    'accepted', 'rejected', 'arrive', 'blocked', 'boarded', 'burst', 'burst_end', 'burst_skip', 'burst_upgrade',
    'cleared', 'defeated', 'depleted', 'ended', 'fire', 'flight_end', 'full', 'harvest_depleted', 'impact', 'launch',
    'miss', 'patrol_turn', 'rallied', 'rally', 'resigned', 'resume_blocked', 'resumed', 'return_post', 'sidestep',
    'stance', 'start', 'tree_cleared', 'unloaded'))
GONE = dict(combat='killed', retired='retired', carrier_lost='carrier_lost', resigned='cleared')
HP = 1e-5       # the engine adds hit points tick by tick and rounds them to six digits
EXACT = 1e-6    # largest unexplained amount of any resource
ZERO = (0., 0., 0., 0.)


def add(a, b, scale=1):
    return tuple(x+scale*y for x, y in zip(a, b, strict=True))


def farm_of(node):
    """World.resource names the node of a field after the field, below every ordinary node."""
    return -node-(1 << 64) if node < -(1 << 64) else None


@dataclass(slots=True)
class Item:
    """One object. paid is None only between its appearance and the event that names its payment."""
    owner: int
    kind: str
    category: str
    hp: float
    full: float
    paid: tuple | None = None
    left: int = 0               # construction ticks still to do
    total: int = 0
    food: int | None = None     # only a finished field
    fill: int = 0
    sowing: tuple | None = None
    loose: list = field(default_factory=list)   # [reason, amounts] of a field, until its food is known again

    @property
    def rate(self):
        """Hit points the engine adds for one tick of construction."""
        return (self.full-1)/self.total

    @property
    def value(self):
        if self.sowing is not None:
            return self.sowing
        if self.left:
            rest = self.left/self.total
            sound = 1+(self.full-1)*(1-rest)
            share = rest+(1-rest)*min(1., self.hp/sound)
        else:
            share = min(1., self.hp/self.full)
            if self.food is not None:
                share *= self.food/self.fill
        return tuple(v*share for v in self.paid)


def supported(world):
    """Refuse what this ledger does not cover, before any step and for every reward variant alike."""
    slots = [p.slot for p in world.players.values()]
    need(len(slots) == 2 and slots[0].side != slots[1].side, 'two_opposing_players_required')
    need(not any('~' in row for row in world.grid.rows), 'land_map_required')
    need(world.tick == 0 and world.outcome is None, 'opening_state_required')
    need(world.trace, 'complete_event_log_required')
    if world.systems is not None:
        found = sorted(UNSUPPORTED_SYSTEMS & set(world.systems.modules))
        need(not found, 'unsupported_system/'+','.join(found))
        need(world.systems.endgame is None or world.systems.endgame.config['wonder'] is None,
             'unsupported_system/wonder')


class Book:
    """The ledger of both sides. Attach it at tick 0, then call read() once after every step."""
    def __init__(self, world):
        supported(world)
        self.cursor, self.tick = len(world.events), world.tick
        self.items, self.queues = {}, defaultdict(list)     # queues: producer -> [[item, payment]]
        self.types, self.supplies, self.techs, self.researched = {}, {}, {}, {}
        self.stock, self.cargo, self.totals = {}, {}, {}
        for k, p in world.players.items():
            self.types[k], self.supplies[k], self.techs[k] = dict(p.types), dict(p.supplies), list(p.techs)
            self.researched[k] = ZERO       # technologies of the opening have no known payment, for neither side
        for uid, u in world.units.items():
            spec = self.types[u.owner][u.kind]
            item = self._item(u.owner, u.kind, u.hp, building=u.builders_needed > 0)
            item.paid = tuple(map(float, spec.cost))
            need(not u.renewing, 'opening_state_required')
            if u.builders_needed:
                item.left = item.total = u.builders_needed
            self.items[uid] = item
            if u.queue:
                self.queues[uid] = [[j.item, tuple(j.spent)] for j in u.queue]
        for node in world.nodes.values():
            if node.farm:
                item = self.items[node.farm]
                item.food, item.fill = node.amount, max(node.amount, self.supplies[item.owner][item.kind][1])
        self._money(world)
        self.repairs = self._repairs(world)
        self.flows, self.transfers = self._fresh(), self._fresh()
        self.opening = self.assets()

    def _fresh(self):
        return {k: defaultdict(lambda: ZERO) for k in self.types}

    def _money(self, world):
        for k, p in world.players.items():
            unknown = sorted(name for name, v in p.totals.items() if name not in TOTALS and any(v))
            need(not unknown, 'unsupported_resource_movement/'+','.join(unknown))
            self.stock[k] = tuple(p.stock)
            self.totals[k] = {name: tuple(p.totals.get(name, (0,)*4)) for name in TOTALS}
            self.cargo[k] = tuple(sum(u.cargo for u in world.units.values() if u.owner == k and u.cargo_kind == r)
                                  for r in RESOURCES)

    def _item(self, owner, kind, hp, *, building=False):
        spec = self.types[owner][kind]
        category = ('sites' if building else 'units' if not spec.footprint
                    else 'fields' if kind in self.supplies[owner] else 'buildings')
        return Item(owner, kind, category, hp, spec.hp)

    # --- reading ---

    def assets(self):
        """{seat: {category: amounts}} as of the last read. Every category is always present."""
        out = {k: dict.fromkeys(CATEGORIES, ZERO) for k in self.types}
        for k, own in out.items():
            own.update(stock=add(ZERO, self.stock[k]), carried=add(ZERO, self.cargo[k]), technology=self.researched[k])
        for item in self.items.values():
            own = out[item.owner]
            own[item.category] = add(own[item.category], item.value)
        for uid, queue in self.queues.items():
            for _, cost in queue:
                own = out[self._owner(uid)]
                own['queue'] = add(own['queue'], cost)
        return out

    def pending(self):
        """Changes since the last drain() as {seat: {reason: amounts}}, and the transfers beside them."""
        return tuple({k: {name: v for name, v in sorted(rows.items()) if any(v)} for k, rows in part.items()}
                     for part in (self.flows, self.transfers))

    def drain(self):
        self.flows, self.transfers = self._fresh(), self._fresh()

    @staticmethod
    def _owner(uid):
        """World.spawn builds an id as (owner << 32) + sequence, so it is known after a death as well."""
        return uid >> 32

    def _flow(self, owner, reason, amounts, scale=1):
        assert reason in REASONS
        self.flows[owner][reason] = add(self.flows[owner][reason], amounts, scale)
        self.step[owner] = add(self.step[owner], amounts, scale)

    def _move(self, owner, name, amounts):
        assert name in TRANSFERS
        self.transfers[owner][name] = add(self.transfers[owner][name], amounts)
        self.moved[owner][name] = add(self.moved[owner][name], amounts)

    def _change(self, item, reason, **values):
        """Give an object its new state and book the difference of its value."""
        before = item.value
        for name, v in values.items():
            setattr(item, name, v)
        change = add(item.value, before, -1)
        if self._growing(item) and 'food' not in values:
            item.loose.append([reason, change])     # a harvest that nobody logged may have come before it
        else:
            self._flow(item.owner, reason, change)

    @staticmethod
    def _growing(item):
        """A finished field with food. Only here a worker can change the value without any event."""
        return bool(item.food) and item.sowing is None

    def _settle(self, item, *, harvested):
        """Book what happened to a field since its food was last known. harvested: food was, or may have been, taken."""
        changes, item.loose = item.loose, []
        if harvested and any(reason != 'field_harvested' and max(map(abs, v)) > EXACT for reason, v in changes):
            changes = [['field_unsplit', self._sum(dict(enumerate(v for _, v in changes)))]]
        for reason, v in changes:
            self._flow(item.owner, reason, v)

    def _get(self, uid):
        need(uid in self.items, 'event_of_an_unknown_object', 'MISMATCH')
        return self.items[uid]

    def read(self, world):
        """Follow everything the last step logged, then prove that it explains the new state."""
        need(world.tick > self.tick and len(world.events) >= self.cursor, 'steps_missing', 'MISMATCH')
        before = {k: self._sum(own) for k, own in self.assets().items()}
        self.step, self.moved = dict.fromkeys(self.types, ZERO), self._fresh()
        self.harvested = dict.fromkeys(self.types, 0)
        self.fallen = []        # fields that left the world with food, and nobody logged how much was still there
        # Who had a repair order on whom. The engine logs only the ticks of a repair that cost something.
        self.mended = self.repairs | self._repairs(world)
        # Owners whose sites were worked on under two different hit point limits, and what was finished meanwhile.
        self.rescaled, self.built = set(), set()
        for event in world.events[self.cursor:]:
            self._event(world, event)
        self.cursor, self.tick = len(world.events), world.tick
        self._objects(world)
        self._resources(world)
        self.repairs = self._repairs(world)
        for k, own in self.assets().items():
            gap = add(add(self._sum(own), before[k], -1), self.step[k], -1)
            need(max(map(abs, gap)) <= EXACT, f'unexplained_assets/{max(gap, key=abs):.9f}', 'MISMATCH')

    @staticmethod
    def _sum(own):
        out = ZERO
        for v in own.values():
            out = add(out, v)
        return out

    @staticmethod
    def _repairs(world):
        return {u.order.target for u in world.units.values() if u.order.verb == 'repair'}

    # --- events ---

    def _event(self, world, e):
        kind = e['event']
        if kind in NEUTRAL:
            return
        handler = getattr(self, '_on_'+kind, None)
        need(handler is not None, 'unsupported_event/'+kind)
        handler(world, e)

    def _on_spawn(self, world, e):
        uid, owner = e['actor'], e['owner']
        need(uid not in self.items and self._owner(uid) == owner, 'object_appeared_twice', 'MISMATCH')
        self.items[uid] = self._item(owner, e['kind_name'], e['hp'], building=e['foundation'])

    def _on_foundation(self, world, e):
        item, cost = self._get(e['actor']), tuple(e['cost'])
        need(item.paid is None and item.category == 'sites', 'payment_without_a_site', 'MISMATCH')
        item.paid = tuple(map(float, cost))
        item.left = item.total = max(world.ticks(self.types[item.owner][item.kind].seconds), 1)
        self._move(item.owner, 'paid_site', cost)

    def _on_constructed(self, world, e):
        item = self._get(e['actor'])
        need(item.left, 'finished_without_a_site', 'MISMATCH')
        hp = min(item.full, item.hp+item.left*item.rate)
        self._change(item, 'construction', hp=hp, left=0)
        self.built.add(e['actor'])
        item.category = self._item(item.owner, item.kind, item.hp).category
        if item.category == 'fields':
            item.food = item.fill = self.supplies[item.owner][item.kind][1]

    def _on_reseeding(self, world, e):
        item, cost = self._get(e['actor']), tuple(e['cost'])
        need(item.category == 'fields' and item.sowing is None and item.food == 0, 'sowing_a_field_in_use', 'MISMATCH')
        item.sowing = tuple(map(float, cost))
        self._move(item.owner, 'paid_renewal', cost)

    def _on_renewed(self, world, e):
        item = self._get(e['actor'])
        need(item.sowing is not None and e['amount'] > 0, 'harvest_without_a_sowing', 'MISMATCH')
        self._change(item, 'renewal_finished', paid=item.sowing, sowing=None, food=e['amount'], fill=e['amount'])

    def _on_build_cancelled(self, world, e):
        uid, refund = e['actor'], tuple(e['refund'])
        item = self._get(uid)
        self._move(item.owner, 'refunded', refund)
        if e['renewing']:
            need(item.sowing is not None, 'cancelled_without_a_sowing', 'MISMATCH')
            self._flow(item.owner, 'renewal_cancelled', add(refund, item.sowing, -1))
            item.sowing = None
        else:
            need(item.left, 'cancelled_without_a_site', 'MISMATCH')
            self._flow(item.owner, 'site_cancelled', add(refund, item.value, -1))
            del self.items[uid]

    def _on_queued(self, world, e):
        owner, cost = self._get(e['actor']).owner, tuple(e['cost'])
        self.queues[e['actor']].append([e['item'], cost])
        self._move(owner, 'paid_queue', cost)

    def _pop(self, uid, index=0):
        need(0 <= index < len(self.queues[uid]), 'queue_without_a_payment', 'MISMATCH')
        return self.queues[uid].pop(index)[1]

    def _on_trained(self, world, e):
        item, cost = self._get(e['target']), self._pop(e['actor'])
        need(item.paid is None and item.hp == item.full, 'unit_without_a_payment', 'MISMATCH')
        item.paid = tuple(map(float, cost))

    def _on_researched(self, world, e):
        owner, name = e['owner'], e['item']      # this event names no producer
        heads = [k for k, q in self.queues.items() if q and q[0][0] == name and self._owner(k) == owner]
        need(len(heads) == 1, 'technology_without_a_payment', 'MISMATCH')
        self.researched[owner] = add(self.researched[owner], self._pop(heads[0]))
        self.techs[owner].append(name)
        types, _, _, supplies, aliases, _ = world.rules.profile(world.players[owner].slot.civ, self.techs[owner])
        for item in self.items.values():
            if item.owner != owner:
                continue
            item.kind = aliases.get(item.kind, item.kind)
            full = types[item.kind].hp
            if full != item.full:
                if item.left:
                    self.rescaled.add(owner)
                self._change(item, 'upgrade', hp=max(1, full*item.hp/item.full), full=full)
        for uid, queue in self.queues.items():
            if self._owner(uid) == owner:
                for job in queue:
                    job[0] = aliases.get(job[0], job[0])
        self.types[owner], self.supplies[owner] = dict(types), dict(supplies)

    def _on_cancelled(self, world, e):
        owner, refund = self._owner(e['actor']), tuple(e['refund'])
        cost = self._pop(e['actor'], e.get('index', 0))
        self._move(owner, 'refunded', refund)
        self._flow(owner, 'queue_refund', add(refund, cost, -1))

    def _on_interrupted(self, world, e):
        owner, cost = self._owner(e['actor']), self._pop(e['actor'])
        self.moved[owner]['interrupted'] = add(self.moved[owner]['interrupted'], cost)
        self._flow(owner, 'queue_lost', cost, -1)

    def _on_delivery(self, world, e):
        self._move(self._owner(e['actor']), 'delivered',
                   tuple(e['amount'] if r == e['resource'] else 0 for r in RESOURCES))

    def _on_repair_paid(self, world, e):
        self.mended.add(e['target'])
        self._move(e['owner'], 'paid_repair', tuple(e['cost']))
        self._flow(e['owner'], 'repair_paid', tuple(e['cost']), -1)

    def _on_repaired(self, world, e):
        self.mended.add(e['actor'])

    def _on_repair_halted(self, world, e):
        self.mended.add(e['target'])

    def _catch_up(self, uid, item, hp):
        """The state before a logged change, which includes unlogged work of builders and repairers."""
        gap = hp-item.hp
        if abs(gap) <= HP:
            if gap:
                self._change(item, 'rounding', hp=hp)
        elif gap > 0 and item.left:
            ticks = round(gap/item.rate)
            if item.owner in self.rescaled:
                ticks = min(max(ticks, 1), item.left)
            else:
                need(1 <= ticks <= item.left and abs(gap-ticks*item.rate) <= HP, 'unexplained_hit_points', 'MISMATCH')
            self._change(item, 'construction', hp=hp, left=item.left-ticks)
        elif uid in self.built and item.owner in self.rescaled:
            self._change(item, 'upgrade', hp=hp)
        else:
            need(gap > 0 and uid in self.mended and item.sowing is None and hp <= item.full+HP,
                 'unexplained_hit_points', 'MISMATCH')
            self._change(item, 'repair_restored', hp=hp)

    def _on_damage(self, world, e):
        item = self._get(e['target'])
        self._catch_up(e['target'], item, e['hp']+e['damage'])
        self._change(item, 'damage', hp=e['hp'])

    def _on_regen(self, world, e):
        self._healed(e['actor'], e)

    def _on_heal(self, world, e):
        self._healed(e['target'], e)

    def _healed(self, uid, e):
        item = self._get(uid)
        self._catch_up(uid, item, e['hp']-e['amount'])
        self._change(item, 'healed', hp=e['hp'])

    def _gone(self, e):
        item = self._get(e['actor'])
        need(e['reason'] in GONE, 'unsupported_event/'+e['event']+'-'+str(e['reason']))
        need(item.paid is not None, 'object_without_a_payment', 'MISMATCH')
        rest = add(ZERO, item.value, -1)
        # An order to remove a field is obeyed before the first tick of work, so its food is still known.
        if self._growing(item) and e['tick'] > self.tick:
            item.loose.append([GONE[e['reason']], rest])
            self.fallen.append(item)
        else:
            self._flow(item.owner, GONE[e['reason']], rest)
        del self.items[e['actor']]

    def _on_death(self, world, e):
        self._gone(e)

    def _on_removed(self, world, e):
        self._gone(e)

    def _on_harvest_supply_upgraded(self, world, e):
        item = self._get(e['farm'])
        self._harvest(item, e['before'])
        self._change(item, 'upgrade', food=e['after'], fill=max(e['after'], e['new_supply']))

    def _on_harvest_decay(self, world, e):
        uid = farm_of(e['actor'])
        if uid is not None:
            item = self._get(uid)
            self._harvest(item, e['remaining']+e['amount'])
            self._change(item, 'field_decayed', food=e['remaining'])

    def _harvest(self, item, food):
        taken = item.food-food
        need(taken >= 0, 'food_appeared_in_a_field', 'MISMATCH')
        if taken:
            before = item.value
            item.food = food
            self.harvested[item.owner] += taken
            item.loose.append(['field_harvested', add(item.value, before, -1)])
        self._settle(item, harvested=taken > 0)

    # --- the state itself ---

    def _objects(self, world):
        need(set(self.items) == set(world.units), 'object_left_without_an_event', 'MISMATCH')
        for uid, u in world.units.items():
            item = self.items[uid]
            need(item.paid is not None, 'object_without_a_payment', 'MISMATCH')
            need((item.owner, item.kind) == (u.owner, u.kind), 'object_changed_owner_or_type', 'MISMATCH')
            need(item.full == world.players[u.owner].types[u.kind].hp, 'other_rules_than_researched', 'MISMATCH')
            self._catch_up(uid, item, u.hp)
            need(bool(item.sowing) == bool(u.renewing), 'sowing_without_an_event', 'MISMATCH')
            if not u.renewing and item.left != u.builders_needed:
                # Work without any gain of hit points can only happen while the limit itself changed.
                need(item.owner in self.rescaled and 0 < u.builders_needed <= item.total,
                     'construction_without_an_event', 'MISMATCH')
                self._change(item, 'construction', left=u.builders_needed)
            if item.food is not None and item.sowing is None:
                node = world.nodes.get(u.resource_id)
                need(node is not None and node.farm == uid, 'field_without_its_food', 'MISMATCH')
                self._harvest(item, node.amount)
        for uid in [k for k, q in self.queues.items() if not q]:
            del self.queues[uid]
        real = {uid: [[j.item, tuple(j.spent)] for j in u.queue] for uid, u in world.units.items() if u.queue}
        need(real == self.queues, 'queue_without_an_event', 'MISMATCH')

    def _resources(self, world):
        """The engine's own totals against the logged events, then stock and cargo against the totals."""
        stock, cargo, totals = self.stock.copy(), self.cargo.copy(), self.totals.copy()
        self._money(world)
        for k in self.types:
            new = {name: add(self.totals[k][name], totals[k][name], -1) for name in TOTALS}
            seen = self.moved[k]
            paid = add(add(seen['paid_queue'], seen['paid_site']), add(seen['paid_renewal'], seen['paid_repair']))
            for name, logged in (('spent', paid), ('refund', seen['refunded']), ('delivered', seen['delivered']),
                                 ('interrupted', seen['interrupted'])):
                need(new[name] == logged, f'payments_do_not_match/{name}', 'MISMATCH')
            need(self.stock[k] == add(add(stock[k], add(new['delivered'], new['refund'])), new['spent'], -1),
                 'unexplained_stock', 'MISMATCH')
            need(self.cargo[k] == add(add(cargo[k], new['collected']), add(new['delivered'], new['lost']), -1),
                 'unexplained_cargo', 'MISMATCH')
            food = tuple(self.harvested[k] if self.supplied(k) == r else 0 for r in RESOURCES)
            need(all(a <= b for a, b in zip(food, new['collected'])), 'field_emptied_without_a_worker', 'MISMATCH')
            # Food that neither a living field nor a logged event accounts for can come from a fallen one.
            unknown = any(a < b for r, a, b in zip(RESOURCES, food, new['collected']) if r == self.supplied(k))
            for item in self.fallen:
                if item.owner == k:
                    self._settle(item, harvested=unknown)
            self._flow(k, 'gathered', new['collected'])
            self._flow(k, 'cargo_lost', new['lost'], -1)

    def supplied(self, owner):
        """The resource that fields give, food in every known profile."""
        kinds = {r for r, _ in self.supplies[owner].values()}
        need(len(kinds) <= 1, 'unsupported_system/fields-of-several-resources')
        return next(iter(kinds), None)
