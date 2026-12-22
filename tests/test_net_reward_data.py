import copy
from pathlib import Path
import unittest

from tools import (net_reward_arena as a, net_reward_batch as b, net_reward_data as d,
                   net_reward_audit as audit)


def point(time, miners=4):
    side = dict(loss=0, stock=150, paid=0, cargo=0, hp=200., miners=miners, military=0,
                delivered=0, made=0, workers=0)
    return dict(time=time, own=side, other=side.copy())


def sample(split='train'):
    x = [0] * len(a.FEATURES)
    states = []
    for production, action in a.STARTS:
        first = point(a.TURN)
        n = 2 * (production == 'army')
        first['own'].update(made=n, workers=int(production == 'worker'), military=n)
        obs = x.copy()
        obs[1], obs[-1] = n, 1
        follow = [dict(action=name, end=point(a.TRAIN_END), extra=point(a.EXTENDED),
                       tail=point(a.FOLLOW), checksum='b'*64) for name in a.POSTURES]
        states.append(dict(production=production, action=action, middle=first, branches=follow,
                           x=obs, checksum='a'*64))
    return dict(job=dict(split=split, family='reserve', seed=42),
                result=dict(initial=point(0), start='c'*64, x=x, history=states))


class TestDrills(unittest.TestCase):
    def test_isolated_splits_and_mirrors(self):
        jobs = b.protocol()['jobs']
        seeds = {j['seed'] for j in jobs}
        self.assertEqual(len(jobs), 380)
        self.assertEqual(len(seeds), len(jobs))
        self.assertFalse(seeds.intersection(j['seed'] for j in b.protocol(smoke=True)['jobs']))
        for split, n in [('train', 200), ('valid', 60), ('test', 120)]:
            here = [j for j in jobs if j['split']==split]
            self.assertEqual(len(here), n)
            for f in a.FAMILIES:
                seats = [j['seat'] for j in here if j['family']==f]
                self.assertEqual((seats.count(1), seats.count(2)), (n//10, n//10))
        for target in (a.HOME, a.FRONT, a.ROAD, a.REAR):
            self.assertEqual(a.point(2, a.point(2, target)), target)

    def test_same_work_does_not_mint_value(self):
        base = point(0)
        for change in (dict(stock=105, paid=45), dict(stock=105, hp=245),
                       dict(stock=140, cargo=10)):
            s = copy.deepcopy(base)
            s['own'].update(change)
            self.assertEqual(d.margin(s, 'capital'), 0)
        hit = point(5)
        hit['own']['hp'] -= 50
        hurt = d.reward(base, hit, hit, metric='capital')
        self.assertLess(hurt['total'], 0)
        self.assertEqual(hurt['steps'][1], 0)
        self.assertEqual(d.reward(base, hit, hit, metric='exchange')['total'], 0)
        self.assertEqual(d.reward(base, hit, base, metric='capital')['total'], 0)

    def test_masks_remove_identical_orders_only(self):
        raw = sample('smoke')
        ep = d.drill(raw, assessment=True)
        self.assertEqual(sum(ep['first_mask']), 6)
        self.assertEqual(sum(ep['second_mask'][0]), 1)
        self.assertEqual(sum(ep['second_mask'][-1]), 4)
        self.assertEqual(len(audit.scores(ep, 'loss72')['score']), 18)
        z = raw['result']['history'][0]['branches'][0]
        z['checksum'] = 'f'*64
        with self.assertRaisesRegex(ValueError,'masked followup'):
            d.drill(raw, assessment=True)

    def test_no_implicit_access_to_followup(self):
        raw = sample()
        old = d.drill(raw)
        for m in raw['result']['history']:
            for r in m['branches']:
                del r['tail']
        self.assertEqual(old, d.drill(raw))
        self.assertNotIn('reference', old)
        with self.assertRaises(ValueError):
            audit.scores(old, 'loss72')
        with self.assertRaises(ValueError):
            d.drill(sample('test'))
        with self.assertRaises(ValueError):
            d.drill(sample('valid'), assessment=True)
        with self.assertRaises(ValueError):
            d.read(Path('.'), ('train','test'))

    def test_cash_and_hidden_labels(self):
        raw = sample('smoke')
        first = d.drill(raw, assessment=True)
        leaf = raw['result']['history'][-1]['branches'][0]
        leaf['tail']['own']['stock'] += 100
        new = d.drill(raw, assessment=True)
        self.assertNotEqual(first['reference'], new['reference'])
        self.assertEqual(first['r1'], new['r1'])
        self.assertEqual(first['next_x'], new['next_x'])
        value = audit.review([(raw['job'],new)],{})['methods']['loss72']['overall']
        self.assertEqual(value['production']['no_military_wrong_top'], 1)
        self.assertEqual(value['production']['no_military_wrong_forced'], 0)
        self.assertEqual(value['ambiguous'], 1)
        leaf['extra']['time'] += 1
        with self.assertRaisesRegex(ValueError, 'clock'):
            d.drill(raw, assessment=True)
