from dataclasses import dataclass, replace
from types import SimpleNamespace
import unittest

from tools import net_fork as f, net_opening


@dataclass(frozen=True)
class Command:
    actor: int
    item: str
    verb: str = 'train'


def row():
    return dict(tick=2100, item='archer', actor=7, target=2,
                inputs=[0, 0, 3, 1, 0, 0, 2, 3, 0, 0, 0, 0],
                scores=[0, 0, 4, 5], blocked=['wood', 'mass'], budget=[69, 26, 45, 0])


class TestBranch(unittest.TestCase):
    def test_single_change_at_producer(self):
        orders = {1: (Command(2, 'villager'), Command(7, 'archer')),
                  2: (Command(3, 'spearman'),)}
        self.assertEqual(f.redirected(orders, 1, 7, 'archer'), orders)
        v = f.redirected(orders, 1, 7, 'skirmisher')
        self.assertEqual(v[2], orders[2])
        self.assertEqual(v[1], (orders[1][0], replace(orders[1][1], item='skirmisher')))
        self.assertEqual(orders[1][1].item, 'archer')
        for data in (orders, {1: orders[1]*2}, {1: (Command(7, 'archer', 'research'),)}, v):
            with self.assertRaises(ValueError):
                f.redirected(data, 1, 1 if data is orders else 7, 'skirmisher')

    def test_gate(self):
        self.assertTrue(f.eligible(row()))
        for k in range(3):
            r = row()
            r['budget'][k] -= 1
            self.assertFalse(f.eligible(r))
        for reason in ('composition', 'unavailable', 'pressure', 'cooldown'):
            self.assertFalse(f.eligible(dict(row(), blocked=[reason])))
        self.assertFalse(f.eligible(dict(row(), item='skirmisher')))

    def test_visibility_and_clipping(self):
        def unit(i, kind, owner=1, tick=2100):
            return SimpleNamespace(id=i, kind=kind, owner=owner, tick=tick, queue=())
        own = [unit(i,'archer') for i in range(3)] + [unit(3,'skirmisher')]
        enemies = [unit(i+4, k, 2) for i,k in enumerate(['archer']*2+['skirmisher']*3)]
        own[-1].queue = ('archer', 'villager')
        view = SimpleNamespace(tick=2100, hz=2, owner=1, age=2, civ='byzantines',
                               techs=(), active_players=[1,2,3], allies=[1], own=own,
                               visible=enemies, memory=[enemies[0], unit(12,'scout',2,2040),
                                   unit(13,'scout',2,2039), unit(14,'scout',3)],
                               stock=[750,32,215,200], limit=20, pop=22)
        self.assertEqual(f.observe(view,row())['x'], [3,1,2,3,0,1,15,6,8,0,2,7])
        view.tick += 1
        with self.assertRaises(ValueError):
            f.observe(view,row())
        for x in ([0]*11, [-1]*12, [True]*12):
            with self.assertRaises(ValueError):
                f.encode(x)

    def test_accepted_is_not_finished(self):
        v = SimpleNamespace(events=[dict(tick=2100, actor=7, event='queued', item='archer')])
        with self.assertRaises(ValueError):
            f._evidence(v, row(), 'skirmisher')
        self.assertIsNone(f._evidence(v, row(), 'archer'))
        v.events.append(dict(tick=2169, actor=7, event='cancelled'))
        v.events.append(dict(tick=2170, actor=7, event='trained', kind_name='archer'))
        self.assertIsNone(f._evidence(v, row(), 'archer'))
        del v.events[1]
        self.assertEqual(f._evidence(v, row(), 'archer'), dict(tick=2170, kind='archer'))

    def test_profiles_leave_input_untouched(self):
        b = dict(plans={n:{} for n in ('balanced', 'rush', 'boom')},
                 labor=[None]*4, economy={}, tactics={})
        for profile in net_opening.OPTIONS:
            new = net_opening.opening(b, profile)
            self.assertEqual(sum(new['labor'][1]), 100)
            self.assertEqual(new['economy']['site_fallback']['extra'], 6)
        self.assertFalse(b['economy'])
        self.assertEqual(b['labor'], [None]*4)
