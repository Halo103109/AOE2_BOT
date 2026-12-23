"""Contact records must agree with the generated branch that is able to write them."""
import random
import unittest

from tests.contact_stub import Field, key, obj
from tests.test_net_contact_per import ram
from tests.test_net_contact_wire import POS, contact, notice, ready
from tests.test_net_fork_session import start
from tools import net_contact_per as c, net_contact_session as session, net_contact_wire as wire

K1 = session.TAGS[1]
SYMBOLS = {343: 'var103', 344: 'var104', 345: 'var106', 346: 'var107'}
CLEAR = dict(tower_id=-1, tower_range=0, tower_distance=c.FAR, target_id=-1,
             gx=3000, gy=3000, goalx=3500, goaly=3000)
TOWER = dict(CLEAR, tower_id=77, tower_range=1000, tower_distance=900)
SCOUT = dict(serial=0, group=7, unit=-1, upgrade=-1, n=1, reason=8, tower_id=-1, tower_range=0,
             tower_distance=-1, under=1, target_id=-1, gx=3000, gy=3000, goalx=2350, goaly=3000)
# One reachable record per reason.
VALID = {
    1: dict(TOWER, reason=1), 2: dict(TOWER, reason=2),
    3: dict(CLEAR, reason=3, spears=1), 4: dict(CLEAR, reason=4, skirms=1, under=1),
    5: dict(CLEAR, reason=5, under=1, target_id=91), 6: dict(CLEAR, reason=6, target_id=42),
    7: dict(CLEAR, reason=7, under=2), 8: SCOUT,
    9: dict(CLEAR, reason=9, goalx=3000),
}


def emitted(f, trace):
    """Encode what the XS logger would copy from the goals left by the PER double."""
    f.g.update({c.p.SELF: 2, c.NOW: 10, 16: 6, 12218: 5, 'var106': 4, 'var107': 24})
    values = [int(g) if isinstance(g, str) else f.g[key(SYMBOLS.get(g, g))] for g in trace]
    return wire.CONTACT.pack(wire.CONTACT_HEAD, *values, wire.CONTACT_HEAD+1)


def label(frame):
    return session.segments(ready()+frame, K1)[0][1][-1]['label']


class ContactIdentityTests(unittest.TestCase):
    def rejected(self, data):
        with self.assertRaises(ValueError):
            wire.split(data)
        with self.assertRaises(ValueError):
            session.segments(ready()+data, K1)

    def test_one_valid_record_per_reason(self):
        self.assertEqual(set(VALID), set(c.REASONS))
        for reason, row in VALID.items():
            self.assertEqual(label(contact(**row)), c.REASONS[reason])

    def test_every_record_from_generated_branches_is_accepted(self):
        rng = random.Random(82)
        seen = set()
        for _ in range(400):
            f = Field(rng.random() < .5, size=rng.randint(1, 12), group=rng.randint(1, 6))
            for uid in range(rng.choice((0, 0, 1, 2))):
                f.tower(rng.randint(3050, 4800), rng.randint(2500, 3500), uid=uid+70,
                        reach=rng.randint(4, 11))
            f.cover(*[ram(uid=70)]*rng.randint(0, 1))
            f.g[c.HIT] = rng.choice((0, 0, 1, 3))
            f.g['var132'] = rng.choice((0, 0, 3))
            for uid in range(rng.randint(0, 4)):
                cls, base = rng.choice(((904, 83), (900, 7), (900, 4), (906, 93), (950, 358)))
                f.target(obj(uid+90, cls, (rng.randint(3010, 4000), rng.randint(2800, 3200)),
                             base=base), filtered=rng.random() < .8)
            f.paths = [rng.choice((4, 4, c.FAR)) for _ in range(4)]
            f.run('guard')
            if f.calls:
                self.assertEqual(f.calls, ['"abcontactrecord"'])
                self.assertEqual(label(emitted(f, c.TRACE)), c.REASONS[f.g[c.REASON]])
                seen.add(f.g[c.REASON])
        self.assertEqual(seen, set(c.REASONS)-{8})

    def test_generated_scout_record_is_accepted(self):
        f = Field()
        f.selected = f.targets[501] = obj(501, 947, (3000, 3000), player=1, **{
            'under-attack': 1, 'attacker-count': 0, 'action': 0, 'target-class-id': 904})
        f.g.update(var72=501, vartmp2888=1, vartmp2882=947, var5152=3)
        f.pos(84, (3000, 3000))
        f.actions(c.scout_inputs())
        f.run('scout')
        self.assertEqual(f.calls, ['"abscoutrecord"'])
        self.assertEqual(label(emitted(f, c.SCOUT_TRACE)), 'scout_under_fire')

    def test_group_record_cannot_pass_as_scout_or_back(self):
        for reason in set(VALID)-{8}:
            self.rejected(contact(**{**VALID[reason], 'reason': 8}))
            self.rejected(contact(**{**SCOUT, 'reason': reason}))
        for change in (dict(serial=9), dict(target_id=91), dict(tower_id=77), dict(tower_range=900),
                       dict(tower_distance=c.FAR), dict(ram=1), dict(spears=1), dict(skirms=1)):
            self.rejected(contact(**{**SCOUT, **change}))

    def test_scout_group_range(self):
        for group in (6, 7, 8):
            label(contact(**{**SCOUT, 'group': group}))
        for group in (-1, 0, 5, 9):
            self.rejected(contact(**{**SCOUT, 'group': group}))

    def test_target_belongs_to_attacks_only(self):
        for reason in (5, 6):
            for target in (-1, 0):
                self.rejected(contact(**{**VALID[reason], 'target_id': target}))
        for reason in (1, 2, 3, 4, 7, 9):
            self.rejected(contact(**{**VALID[reason], 'target_id': 91}))

    def test_reason_needs_its_trigger(self):
        for reason, change in ((3, dict(spears=0)), (4, dict(skirms=0)), (4, dict(n=4)),
                               (4, dict(under=0)), (5, dict(under=0)), (6, dict(under=1)),
                               (7, dict(under=0)), (9, dict(goalx=3500)), (7, dict(goalx=3000)),
                               (1, dict(tower_distance=1301)), (2, dict(tower_distance=1251))):
            self.rejected(contact(**{**VALID[reason], **change}))
        label(contact(**{**VALID[1], 'tower_distance': 1300}))
        label(contact(**{**VALID[2], 'tower_distance': 1250}))
        label(contact(**{**TOWER, 'reason': 3}))  # A spear guarding the tower is not counted.

    def test_tower_fields_and_no_tower_sentinel(self):
        for reason in (1, 2):
            self.rejected(contact(**{**CLEAR, 'reason': reason}))
        for change in (dict(tower_range=900), dict(tower_distance=700), dict(tower_id=-2), dict(ram=1)):
            self.rejected(contact(**{**VALID[7], **change}))
        for change in (dict(tower_range=0), dict(tower_range=950), dict(tower_distance=-1)):
            self.rejected(contact(**{**VALID[1], **change}))
        for name in ('gx', 'gy', 'goalx', 'goaly'):
            self.rejected(contact(**{**VALID[7], name: -1}))

    def test_unknown_unit_fields_stay_open(self):
        for value in (-1, 0, 99999):
            label(contact(**{**VALID[7], 'unit': value, 'upgrade': value}))

    def test_scan_never_goes_back_within_one_start(self):
        first, second = (contact(**VALID[7], serial=n) for n in (40, 39))
        self.rejected(first+second)
        self.rejected(first+contact(**SCOUT)+second)
        self.rejected(first+contact(**{**VALID[7], 'group': 5}, serial=40))
        session.segments(ready()+second+contact(**SCOUT)+first+first, K1)

    def test_cold_start_resets_the_scan(self):
        for seat in (1, 2):
            data = ready()+contact(**VALID[7], serial=40)+ready(seat)+contact(
                **VALID[7], serial=1, seat=seat)
            self.assertEqual([len(rows) for _, rows in session.segments(data, K1)], [2, 2])

    def test_foreign_seat_and_group_are_rejected(self):
        for change in (dict(seat=1), dict(group=0), dict(group=7), dict(serial=0)):
            with self.assertRaises(ValueError):
                session.segments(ready()+contact(**{**VALID[7], **change}), K1)
        for data in (ready()+notice(1002, -5, seat=1, t=20),
                     start(2)[:POS]+notice(value=1)+start(2)[POS:]):
            with self.assertRaises(ValueError):
                session.segments(data, K1)


if __name__ == '__main__':
    unittest.main()
