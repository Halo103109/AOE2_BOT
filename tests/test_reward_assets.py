"""The asset ledger on small public scenes of the real engine. No recorded match and no learning data.

Each scene states what was really paid and lost and compares the ledger with that sum by hand. The engine
is never changed to make a sum fit. Needs AOE2_sim on the path. Scenes last seconds, not a match.
"""
from copy import deepcopy
import unittest

from loop_cases import SIM
from training.loop.sim_evidence import Refused
from training.reward import assets, potential

FULL = dict(construction={})        # repair, cancel_build and cancel_job


def uid(owner, number):
    """World.spawn numbers the objects of each side in the order of the scene."""
    return (owner << 32)+number


class Scene:
    """A declared scene with a book beside it that is read after every short step, as in a replay."""
    def __init__(self, units, *, stock=(1000, 1000, 1000, 1000), systems=None, nodes=(), age=3, rules=None):
        from sim import scenario
        units = [dict(label=f'u{i}', **u) for i, u in enumerate(units)]
        self.world = scenario.reset(dict(
            schema='sim.scenario.v1', hz=2, limit_s=2000, map=['.'*48 for _ in range(30)], units=units,
            nodes=[dict(label=f'n{i}', **n) for i, n in enumerate(nodes)],
            slots=[dict(id=k, age=age, stock=list(stock)) for k in (1, 2)],
            **({} if systems is None else dict(systems=deepcopy(systems)))), rules=rules)
        self.book = assets.Book(self.world)
        self.start = self.total()

    def step(self, orders=(), *, ticks=6, owner=1):
        from sim.model import Order
        batch = {owner: tuple(Order(**o) for o in orders)} if orders else None
        receipts = self.world.advance(batch, until=self.world.time+ticks/self.world.hz)
        assert not [r for r in receipts if r[2]], receipts
        self.book.read(self.world)
        return self

    def until(self, event, *, limit=400, ticks=6):
        """Step until the engine logs this event for the first time from now."""
        known = self.world.counts[event]
        for _ in range(limit):
            if self.world.counts[event] > known:
                return self
            self.step(ticks=ticks)
        raise AssertionError(f'{event} never happened')

    def total(self, owner=1):
        return potential.worth(self.book._sum(self.book.assets()[owner]))

    def part(self, name, owner=1):
        return potential.worth(self.book.assets()[owner][name])

    def why(self, owner=1):
        return {k: potential.worth(v) for k, v in self.book.pending()[0][owner].items()}

    def moved(self, owner=1):
        return {k: potential.worth(v) for k, v in self.book.pending()[1][owner].items()}


def knight(owner, x, y, **more):
    return dict(owner=owner, kind='knight', pos=[x, y], **more)


@SIM
class SceneTests(unittest.TestCase):
    def same(self, a, b, places=5):
        self.assertAlmostEqual(a, b, places=places)


class TradeTests(SceneTests):
    def test_an_even_exchange_moves_nothing_and_counts_each_loss_once(self):
        s = Scene([knight(1, 20.5, 10.5), knight(2, 21.5, 10.5)])
        orders = lambda a, b: [dict(actor=uid(a, 1), verb='assault', point=(b, 10.5))]
        from sim.model import Order
        s.world.advance({1: tuple(Order(**o) for o in orders(1, 21.5)), 2: tuple(Order(**o) for o in orders(2, 20.5))},
                        until=s.world.time+1)
        s.book.read(s.world)
        while s.world.units:
            s.step()
            self.same(s.total(1), s.total(2))
        for k in (1, 2):
            self.assertEqual(s.why(k), {'damage': -135.})       # 60 food and 75 gold, nothing more at the death
            self.same(s.total(k), s.start-135)
        self.assertEqual(potential.margin(s.total(1), s.total(2), 2*s.start), 0)

    def test_an_uneven_fight_and_the_same_fight_from_the_other_seat(self):
        found = []
        for a, b in ((1, 2), (2, 1)):
            s = Scene([knight(a, 20.5, 10.5), knight(a, 20.5, 11.5), knight(b, 21.5, 10.5)])
            charge = {a: [dict(actor=uid(a, i), verb='assault', point=(21.5, 10.5)) for i in (1, 2)],
                      b: [dict(actor=uid(b, 1), verb='assault', point=(20.5, 10.5))]}
            for owner in (a, b):
                s.step(charge[owner], owner=owner, ticks=1)
            s.until('death', ticks=1)
            found.append((potential.margin(s.total(a), s.total(b), 1), potential.margin(s.total(b), s.total(a), 1)))
            self.assertEqual(s.why(b), {'damage': -135.})
        self.assertGreater(found[0][0], 0)
        self.assertEqual(found[0][0], -found[0][1])
        self.assertEqual(found[0], found[1])

    def test_a_removed_unit_loses_what_was_left_of_it(self):
        s = Scene([knight(1, 10.5, 10.5, hp=50), knight(1, 12.5, 10.5)])
        self.same(s.part('units'), 135*1.5)
        s.step([dict(actor=uid(1, 1), verb='retire')])
        self.assertEqual(s.why(), {'retired': -67.5})


class EconomyTests(SceneTests):
    def test_gathering_is_a_gain_once_and_the_delivery_none(self):
        s = Scene([dict(owner=1, kind='town_center', pos=[8, 12]), dict(owner=1, kind='villager', pos=[11.5, 12.5])],
                  nodes=[dict(kind='wood', pos=[12.5, 12.5], amount=500)])
        s.step([dict(actor=uid(1, 2), verb='gather', target=s.world.resource_handle(1, -1))])
        s.until('delivery')
        gathered = 500-s.world.nodes[-1].amount
        self.assertGreater(s.moved()['delivered'], 0)
        self.assertEqual(s.why(), {'gathered': gathered})
        self.same(s.total(), s.start+gathered)

    def test_the_cargo_of_a_dead_worker_is_lost_once(self):
        s = Scene([dict(owner=1, kind='town_center', pos=[8, 12]), dict(owner=1, kind='villager', pos=[11.5, 12.5])],
                  nodes=[dict(kind='wood', pos=[12.5, 12.5], amount=500)])
        s.step([dict(actor=uid(1, 2), verb='gather', target=s.world.resource_handle(1, -1))])
        while not s.part('carried'):
            s.step()
        held = s.part('carried')
        s.step([dict(actor=uid(1, 2), verb='retire')])
        self.assertEqual(s.why(), {'gathered': held, 'cargo_lost': -held, 'retired': -50.})
        self.same(s.total(), s.start-50)

    FARM = [dict(owner=1, kind='town_center', pos=[8, 12]), dict(owner=1, kind='villager', pos=[12.5, 12.5]),
            dict(owner=1, kind='farm', pos=[14, 12]), dict(owner=1, kind='mill', pos=[8, 20])]

    def empty(self, *more, **options):
        """A scene whose field was emptied before the book opened."""
        s = Scene([*self.FARM, *more], systems=FULL)
        s.world.nodes[s.world.units[uid(1, 3)].resource_id].amount = 0
        s.book = assets.Book(s.world)
        s.start = s.total()
        return s

    def test_a_field_is_used_up_and_its_sowing_is_kept_until_the_harvest(self):
        s = Scene(self.FARM)
        self.same(s.part('fields'), 60)
        field, node = s.world.units[uid(1, 3)], s.world.nodes[s.world.units[uid(1, 3)].resource_id]
        s.step([dict(actor=uid(1, 2), verb='gather', target=s.world.resource_handle(1, node.id))])
        while node.amount > 80:
            s.step()
            node = s.world.nodes[node.id]
        self.same(s.part('fields'), 60*node.amount/175)
        self.same(s.why()['field_harvested'], -60*(1-node.amount/175))
        self.same(s.total(), s.start+(175-node.amount)*(1-60/175))
        while s.world.nodes[node.id].amount:
            s.step()
        self.same(s.part('fields'), 0)
        while s.world.units[uid(1, 2)].cargo:
            s.step()
        s.book.drain()
        before = s.total()
        s.step([dict(actor=uid(1, 2), verb='renew', target=field.id)])
        self.same(s.total(), before)
        self.same(s.part('fields'), 60)
        self.assertEqual((s.moved(), s.why()), ({'paid_renewal': 60.}, {}))
        s.until('renewed', ticks=1)
        self.same(s.part('fields'), 60*s.world.nodes[node.id].amount/175)

    def test_a_new_field_is_a_site_first_and_is_used_up_afterwards(self):
        s = Scene([*self.FARM[:2], self.FARM[3]])
        s.step([dict(actor=uid(1, 2), verb='build', item='farm', point=(14., 12.))])
        self.assertEqual((s.part('sites'), s.total()), (60., s.start))
        s.until('constructed', ticks=1)
        self.assertEqual((s.part('sites'), round(s.part('fields'), 5)), (0., 60.))
        while not s.part('carried'):        # its builder goes on to work there
            s.step()
        self.same(s.part('fields'), 60*(1-s.part('carried')/175))

    def test_a_cancelled_sowing_returns_the_rest(self):
        s = self.empty()
        s.step([dict(actor=uid(1, 2), verb='renew', target=uid(1, 3))], ticks=20)
        self.same(s.total(), s.start)
        s.step([dict(actor=uid(1, 3), verb='cancel_build')])
        back = s.moved()['refunded']
        self.assertTrue(0 < back < 60)
        self.assertEqual(s.why(), {'renewal_cancelled': back-60})
        self.same(s.part('fields'), 0)

    def test_a_sowing_is_lost_with_its_field_and_damage_shows_at_the_harvest(self):
        renew = [dict(actor=uid(1, 2), verb='renew', target=uid(1, 3))]
        s = self.empty()
        s.step(renew, ticks=4)
        s.world.kill(s.world.units[uid(1, 3)], 0)       # the engine's own way out of the world
        s.step()
        self.assertEqual(s.why(), {'killed': -60.})
        s = self.empty()
        s.world.units[uid(1, 3)].hp = s.book.items[uid(1, 3)].hp = 200.     # half of its hit points
        s.step(renew).until('renewed', ticks=1)
        self.same(s.why()['renewal_finished'], -30)

    def test_an_emptied_field_needs_a_worker(self):
        s = Scene([dict(owner=1, kind='farm', pos=[14, 12]), knight(2, 30.5, 10.5)])
        s.world.nodes[s.world.units[uid(1, 1)].resource_id].amount -= 5
        with self.assertRaisesRegex(Refused, 'field_emptied_without_a_worker'):
            s.step()


class FieldTests(SceneTests):
    """Harvest and changed hit points of one field between two readings. The engine logs no harvest, so no order."""
    FARM = [dict(owner=1, kind='town_center', pos=[8, 12]), dict(owner=1, kind='villager', pos=[12.5, 12.5]),
            dict(owner=1, kind='farm', pos=[14, 12])]
    RAIDERS = [dict(owner=2, kind='knight', pos=[17.5, y]) for y in (11.5, 12.5)]

    def scene(self, *more, gather=True):
        s = Scene([*self.FARM, *more], systems=FULL)
        self.farm, self.node = s.world.units[uid(1, 3)], s.world.nodes[s.world.units[uid(1, 3)].resource_id]
        if gather:
            s.step([dict(actor=uid(1, 2), verb='gather', target=s.world.resource_handle(1, self.node.id))], ticks=1)
        s.book.drain()
        return s

    def work(self, s, amount):
        """Let the worker take this much, without a reading of the book."""
        left = self.node.amount-amount
        while self.node.amount > left:
            s.world.step()
        self.assertEqual(self.node.amount, left)

    def hit(self, s, damage):
        """A hit exactly as the engine takes and logs it."""
        self.farm.hp -= damage
        s.world.event('damage', 0, target=self.farm.id, damage=damage, hp=self.farm.hp)

    def balanced(self, s, before):
        self.same(sum(s.why().values()), s.total()-before)

    def test_ten_food_and_then_half_of_the_hit_points_are_one_sum_without_an_invented_split(self):
        s = self.scene()
        self.assertEqual(self.node.amount, 175)
        before = s.total()
        self.work(s, 10)
        self.hit(s, self.farm.hp/2)
        s.book.read(s.world)
        why = s.why()
        self.assertEqual(set(why), {'gathered', 'field_unsplit'})
        # The real shares were -3.4286 and -28.2857, the other order would give -30 and -1.7143.
        self.same(why['field_unsplit'], 60*(165/175/2-1))
        self.same(why['field_unsplit'], -3.428571-28.285714)
        self.same(s.part('fields'), 60*165/175/2)
        self.balanced(s, before)

    def test_the_other_order_gives_the_same_sum_and_the_same_mark(self):
        s = self.scene()
        self.hit(s, self.farm.hp/2)
        self.work(s, 10)
        s.book.read(s.world)
        self.assertEqual(set(s.why()), {'gathered', 'field_unsplit'})
        self.same(s.why()['field_unsplit'], 60*(165/175/2-1))

    def test_a_reading_in_between_keeps_both_reasons_exact(self):
        s = self.scene()
        self.work(s, 10)
        s.book.read(s.world)
        self.same(s.why()['field_harvested'], -60*10/175)
        self.hit(s, self.farm.hp/2)
        s.world.step()
        taken = 165-self.node.amount
        self.assertEqual(taken, 0)
        s.book.read(s.world)
        self.assertEqual(set(s.why()), {'gathered', 'field_harvested', 'damage'})
        self.same(s.why()['damage'], -60*165/175/2)

    def test_a_hit_on_one_field_stays_exact_while_another_is_harvested(self):
        s = self.scene(dict(owner=1, kind='farm', pos=[14, 20]))
        other = s.world.units[uid(1, 4)]
        self.work(s, 10)
        other.hp /= 2
        s.world.event('damage', 0, target=other.id, damage=other.hp, hp=other.hp)
        s.book.read(s.world)
        self.assertEqual(set(s.why()), {'gathered', 'field_harvested', 'damage'})
        self.same(s.why()['damage'], -30)
        self.same(s.why()['field_harvested'], -60*10/175)

    def test_known_food_in_between_separates_the_reasons_again(self):
        """Decay is logged with the food that is left. A hit after it, without another harvest, is exact."""
        s = self.scene()
        self.work(s, 10)
        self.node.amount -= 5
        s.world.event('harvest_decay', self.node.id, amount=5, remaining=160)
        self.hit(s, self.farm.hp/2)
        s.book.read(s.world)
        why = s.why()
        self.assertEqual(set(why), {'gathered', 'field_harvested', 'field_decayed', 'damage'})
        self.same(why['field_harvested'], -60*10/175)
        self.same(why['field_decayed'], -60*5/175)
        self.same(why['damage'], -60*160/175/2)

    def test_a_real_raid_during_the_harvest_leaves_the_net_value_alone(self):
        """Two books on one world. Only the length between the readings differs, and so only the reasons may."""
        from sim.model import Order
        s = self.scene(*self.RAIDERS)
        fine, seen, mixed = s.book, set(), 0
        s.book = deepcopy(fine)
        s.world.issue({2: tuple(Order(uid(2, k), 'attack', target=s.world.contact_id(2, uid(1, 3))) for k in (1, 2))})
        for _ in range(400):
            before = s.total()
            for _ in range(6):
                s.world.step()
                fine.read(s.world)
            s.book.read(s.world)
            self.assertEqual(s.book.assets(), fine.assets())
            self.balanced(s, before)
            one, two = ({k: potential.worth(v) for k, v in b.pending()[0][1].items()} for b in (s.book, fine))
            fields = ('damage', 'killed', 'field_harvested', 'field_unsplit')
            self.same(*(sum(why.get(k, 0) for k in fields) for why in (one, two)))
            seen |= set(one)
            mixed += 'field_unsplit' in one
            s.book.drain()
            fine.drain()
            if uid(1, 3) not in s.world.units:
                break
        self.assertNotIn(uid(1, 3), s.world.units)
        self.assertGreater(mixed, 0)
        self.assertLessEqual({'gathered', 'damage', 'field_unsplit'}, seen)

    def test_a_fallen_field_is_a_loss_only_where_no_harvest_can_hide_in_it(self):
        for gather, want in ((True, {'gathered', 'field_unsplit'}), (False, {'damage'})):
            s = self.scene(gather=gather)
            before = s.total()
            if gather:
                self.work(s, 10)
            else:
                s.world.step()
            self.hit(s, self.farm.hp)
            s.world.kill(self.farm, 0)
            s.book.read(s.world)
            self.assertEqual(set(s.why()), want)
            self.same(s.why()['field_unsplit' if gather else 'damage'], -60)
            self.balanced(s, before)

    def test_a_removed_field_still_has_its_known_food(self):
        s = self.scene()
        self.work(s, 10)
        s.step()
        s.book.drain()
        food = self.node.amount
        s.step([dict(actor=uid(1, 3), verb='retire')])
        self.same(s.why()['retired'], -60*food/175)
        self.assertFalse({'field_unsplit', 'field_harvested', 'damage'} & set(s.why()))

    def test_a_hit_during_the_sowing_changes_neither_its_payment_nor_its_refund(self):
        s = self.scene(dict(owner=1, kind='mill', pos=[8, 20]), gather=False)
        self.node.amount = 0
        s.book = assets.Book(s.world)
        s.step([dict(actor=uid(1, 2), verb='renew', target=uid(1, 3))], ticks=8)
        self.hit(s, self.farm.hp/2)
        s.step()
        self.assertEqual((s.part('fields'), s.why()), (60., {}))
        s.step([dict(actor=uid(1, 3), verb='cancel_build')])
        back = s.moved()['refunded']
        self.assertEqual(s.why(), {'renewal_cancelled': back-60})
        self.same(s.part('fields'), 0)


class ProductionTests(SceneTests):
    RANGE = [dict(owner=1, kind='town_center', pos=[6, 6]), dict(owner=1, kind='range', pos=[11.5, 6.5]),
             dict(owner=1, kind='house', pos=[4, 14])]

    def test_an_order_its_refund_and_its_unit_are_worth_the_same(self):
        s = Scene(self.RANGE, systems=FULL)
        order = dict(actor=uid(1, 2), verb='train', item='archer')
        s.step([order]).step([order])
        self.assertEqual((s.part('queue'), s.total()), (140., s.start))
        s.step([dict(actor=uid(1, 2), verb='cancel_job', target=1)])
        self.assertEqual((s.part('queue'), s.total(), s.why()), (70., s.start, {}))
        s.until('trained')
        self.assertEqual((s.part('queue'), s.part('units'), s.total()), (0., 70., s.start))
        self.assertEqual(s.moved(), {'paid_queue': 140., 'refunded': 70.})
        s.step([order]).step([dict(actor=uid(1, 2), verb='cancel')])      # the older verb without an index
        self.assertEqual(s.total(), s.start)

    def test_a_destroyed_producer_takes_its_queue_with_it(self):
        s = Scene(self.RANGE)
        for _ in range(2):
            s.step([dict(actor=uid(1, 2), verb='train', item='archer')], ticks=2)
        worth = s.part('buildings')
        s.step([dict(actor=uid(1, 2), verb='retire')])
        price = sum(s.world.rules.types['range'].cost)
        self.assertEqual(s.why(), {'queue_lost': -140., 'retired': -float(price)})
        self.same(s.part('buildings'), worth-price)

    def test_research_an_age_and_an_upgrade_keep_their_payment_and_create_nothing(self):
        s = Scene([*self.RANGE, dict(owner=1, kind='archer', pos=[20.5, 10.5], hp=15)])
        s.step([dict(actor=uid(1, 2), verb='research', item='crossbows')])
        self.assertEqual((s.part('queue'), s.total()), (275., s.start))
        s.step([dict(actor=uid(1, 2), verb='train', item='archer')])
        s.until('researched')
        self.assertEqual(s.world.units[uid(1, 4)].kind, 'crossbowman')
        self.assertEqual((s.part('technology'), s.total(), s.why()), (275., s.start, {}))
        s.until('trained')      # paid as an archer, finished as a crossbowman
        self.assertEqual((s.part('units'), s.total()), (35.+70., s.start))

        s = Scene([dict(owner=1, kind='town_center', pos=[6, 6]), dict(owner=1, kind='range', pos=[11.5, 6.5]),
                   dict(owner=1, kind='smith', pos=[16.5, 6.5])], age=2)
        s.step([dict(actor=uid(1, 1), verb='research', item='castle_age')]).until('researched')
        self.assertEqual((s.part('technology'), s.total()), (1000., s.start))


class BuildingTests(SceneTests):
    CREW = [dict(owner=1, kind='villager', pos=[10.5, 10.5]), dict(owner=1, kind='villager', pos=[10.5, 11.5])]
    HOUSE = dict(actor=uid(1, 1), verb='build', item='house', point=(13., 11.))

    def test_a_site_keeps_its_payment_while_it_is_built(self):
        for crew in (1, 2):
            s = Scene(self.CREW, systems=FULL)
            s.step([self.HOUSE])
            if crew == 2:
                s.step([dict(actor=uid(1, 2), verb='finish', target=uid(1, 3))])
            self.assertEqual(s.part('sites'), 25.)
            seen = []
            while s.world.units[uid(1, 3)].builders_needed:
                s.step()
                seen.append(s.total())
            self.same(max(map(abs, (v-s.start for v in seen))), 0)
            self.assertGreater(len(seen), 3)
            self.assertEqual((s.part('sites'), round(s.part('buildings'), 5)), (0., 25.))

    def test_a_technology_for_hit_points_creates_no_value_even_during_the_work(self):
        from sim.rules import Rules
        raw = Rules.load().export()
        raw['techs']['forging'].update(changes=[['hp', 275]], groups=['building'], seconds=8)
        for ticks in (1, 5, 6):
            s = Scene([*self.CREW, dict(owner=1, kind='smith', pos=[20.5, 11.5], hp=300)], rules=Rules.from_dict(raw))
            s.step([self.HOUSE, dict(actor=uid(1, 3), verb='research', item='forging')], ticks=ticks)
            s.until('researched', ticks=ticks).until('constructed', ticks=ticks)
            self.assertEqual(s.world.units[uid(1, 4)].hp, 825)
            self.assertAlmostEqual(s.total(), s.start, places=1)
            self.assertLessEqual(set(s.why()), {'construction', 'upgrade', 'rounding'})

    def test_a_cancelled_site_loses_the_work_and_the_fraction_the_engine_keeps(self):
        s = Scene(self.CREW, systems=FULL)
        s.step([self.HOUSE], ticks=25)
        s.step([dict(actor=uid(1, 3), verb='cancel_build')])
        back = s.moved()['refunded']
        self.assertTrue(0 < back < 25)
        self.same(s.why()['site_cancelled'], back-25)
        self.same(s.total(), s.start-25+back)

    def test_a_site_under_attack_loses_its_built_share_and_then_the_rest(self):
        s = Scene([*self.CREW, knight(2, 30.5, 11.5)], systems=FULL)
        s.step([self.HOUSE], ticks=30)
        self.same(s.total(), s.start)
        for owner, orders in ((1, [dict(actor=uid(1, k), verb='move', point=(3.5, 3.5)) for k in (1, 2)]),
                              (2, [dict(actor=uid(2, 1), verb='assault', point=(15.5, 11.5))])):
            s.step(orders, owner=owner)
        s.until('damage')
        self.assertLess(s.why()['damage'], 0)
        s.until('death')
        self.same(s.total(), s.start-25)
        self.assertEqual(set(s.why()), {'damage', 'killed'})

    def test_a_hit_during_the_work_is_told_apart_from_the_work(self):
        s = Scene([*self.CREW, dict(owner=2, kind='archer', pos=[17.5, 11.5])], systems=FULL)
        s.step([self.HOUSE], ticks=8)
        s.step([dict(actor=uid(2, 1), verb='attack', target=s.world.contact_id(2, uid(1, 3)))], owner=2)
        s.until('constructed')
        site = s.world.units[uid(1, 3)]
        self.assertLess(site.hp, 550)
        self.same(s.part('buildings'), 25*site.hp/550)

    def test_a_repair_costs_and_restores_and_never_pays(self):
        s = Scene([*self.CREW, dict(owner=1, kind='range', pos=[13.5, 11.5], hp=100)], systems=FULL)
        spec = s.world.rules.types['range']
        s.step([dict(actor=uid(1, k), verb='repair', target=uid(1, 3)) for k in (1, 2)]).until('repaired')
        why, price = s.why(), sum(spec.cost)
        self.assertEqual(set(why), {'repair_paid', 'repair_restored'})
        self.same(why['repair_restored'], price*(1-100/spec.hp))
        self.assertEqual(-why['repair_paid'], s.moved()['paid_repair'])
        self.assertLess(-why['repair_paid'], why['repair_restored'])
        # Damage and repair together are always a loss, so hurting and mending a building earns nothing.
        self.assertLess(why['repair_restored']+why['repair_paid'], price*(1-100/spec.hp))


class RefusalTests(SceneTests):
    PAIR = [knight(1, 10.5, 10.5), knight(2, 30.5, 10.5)]

    def refuse(self, reason, call):
        with self.assertRaisesRegex(Refused, reason):
            call()

    def test_mechanisms_outside_the_ledger_are_refused_before_the_first_step(self):
        for name in sorted(assets.UNSUPPORTED_SYSTEMS-{'aid', 'fortifications', 'livestock'}):
            self.refuse('unsupported_system/.*'+name, lambda name=name: Scene(self.PAIR, systems={name: {}}))
        s = Scene(self.PAIR)
        s.world.step()
        self.refuse('opening_state_required', lambda: assets.Book(s.world))
        s = Scene(self.PAIR)
        s.world.trace = False
        self.refuse('complete_event_log_required', lambda: assets.Book(s.world))

    def test_a_market_is_refused_when_it_is_used(self):
        s = Scene([dict(owner=1, kind='town_center', pos=[8, 8]), dict(owner=1, kind='market', pos=[14, 8]),
                   knight(2, 30.5, 10.5)], systems=dict(exchange={}))
        s.step()
        self.refuse('unsupported_event/market_buy', lambda: s.step(
            [dict(actor=uid(1, 2), verb='buy', item='food')]))

    def test_changes_without_an_event_are_never_absorbed(self):
        def broken(change, units=self.PAIR):
            s = Scene(units, systems=FULL)
            s.step()
            change(s.world)
            return s.step

        def hurt(w):
            w.units[uid(1, 1)].hp -= 1

        def heal(w):
            w.units[uid(1, 1)].hp = 100.

        def money(w):
            w.players[1].stock[0] += 1

        def cargo(w):
            w.units[uid(1, 1)].cargo, w.units[uid(1, 1)].cargo_kind = 3, 'food'

        def gone(w):
            del w.units[uid(2, 1)]

        def capture(w):
            w.units[uid(1, 1)].owner = 2

        def income(w):
            w.players[1].log_cost('objective_in', (5, 0, 0, 0))

        def news(w):
            w.event('unheard_of', uid(1, 1))
        wounded = [knight(1, 10.5, 10.5, hp=40), self.PAIR[1]]
        self.refuse('unexplained_hit_points', broken(hurt))
        self.refuse('unexplained_hit_points', broken(heal, wounded))
        self.refuse('unexplained_stock', broken(money))
        self.refuse('unexplained_cargo', broken(cargo))
        self.refuse('object_left_without_an_event', broken(gone))
        self.refuse('object_changed_owner_or_type', broken(capture))
        self.refuse('unsupported_resource_movement/objective_in', broken(income))
        self.refuse('unsupported_event/unheard_of', broken(news))

    def test_a_removed_or_changed_payment_is_noticed(self):
        for name, change in (('payments_do_not_match/spent|queue_without', lambda e: e.update(cost=(0, 1, 0, 0))),
                             ('unit_without|queue_without|payments_do', lambda e: e.update(event='accepted'))):
            s = Scene(ProductionTests.RANGE)
            from sim.model import Order
            s.world.advance({1: (Order(uid(1, 2), 'train', item='archer'),)}, until=1)
            change(next(e for e in s.world.events if e['event'] == 'queued'))
            self.refuse(name, lambda: s.book.read(s.world))


if __name__ == '__main__':
    unittest.main()
