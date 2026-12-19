import unittest

from tools.per_program import Program
from tools.per_vm import Reader
from training.muster import IDS, Muster, SIGHT, extend
from training.muster_eval import completions, depleted_fields, evaluate, summarize
from training.muster_run import PLANS
from training.opening_check import TEST


def event(t, to, actor='stable-1'):
    return dict(time=t, entityId=actor, to=to)


def model():
    game = dict(entities={k: dict(actions=[]) for k in
                          ('barracks', 'archery_range', 'stable', 'villager', 'blacksmith', 'lumber_camp')},
                actions={}, population=dict(consumedByEntityType={}))
    reader = Program()
    reader.rule(['(true)'], ['(set-goal 101 1)'])
    return Muster(Reader(reader.text()), extend(game), 'normal', 1)


def battle():
    return dict(tasks={}, counts=dict(town_center=1, villager=28, scout_cavalry=1, barracks=1,
                                     stable=1, archery_range=1, ab_spearman=3, ab_knight=2),
                stock=dict(food=200, wood=200, gold=200, stone=0, pop=2), checks=[510, 640, 820, 980])


def sample(t=1275, value=1200):
    return dict(six=t, eight=None, people=35, total=6, value=value, rams=1, idle=20, depleted=3,
                fallback=2, stock=dict(food=0, wood=550, gold=50))


class MusterTests(unittest.TestCase):
    def test_no_upgrade_until_ready_no_veterans_created(self):
        actor = model()
        state = battle()
        actor.finishes['ab_research_pikeman'] = 1100
        a = actor.snapshot(state, 1099)
        self.assertEqual(a['unit-type-count', '93'], 3)
        self.assertIsNone(actor.available('can-train', IDS[1]))
        b = actor.snapshot(state, 1100)
        self.assertEqual(b['unit-type-count', '93'], 0)
        self.assertEqual(b['unit-type-count', '358'], 3)
        self.assertEqual(b['military-population',], 6)
        self.assertIsNotNone(actor.available('can-train', IDS[1]))
        self.assertIsNone(actor.available('can-train', IDS[4]))
        self.assertIsNone(actor.six)

    def test_can_train_respects_pop_producer_gold(self):
        actor = model()
        state = battle()
        actor.snapshot(state, 1200)
        self.assertTrue(actor.available('can-train', '38'))
        for key, value in (('pop', 0), ('gold', 74), ('food', 59)):
            actor.snapshot(dict(state, stock={**state['stock'], key: value}), 1200)
            self.assertIsNone(actor.available('can-train', '38'))
        actor.snapshot(dict(state, tasks={'stable-1': 'action:ab_bloodlines'}), 1200)
        self.assertIsNone(actor.available('can-train', '38'))
        self.assertIsNone(actor.available('can-build', 'town-center'))

    def test_two_rivals_sighted_only_at_eighteen(self):
        actor = model()
        actor.sight = 'coalition'
        past = actor.snapshot(battle(), 1079)
        self.assertNotIn(('players-unit-type-count', '38'), past)
        now = actor.snapshot(battle(), 1080)
        self.assertEqual(now['players-unit-type-count', '38'][0, 2], 3)
        self.assertEqual(now['players-unit-type-count', '4'][0, 6], 4)
        self.assertTrue(now['player-in-game',][0, 6])
        self.assertFalse(now['player-in-game',][0, 5])

    def test_checkpoint_includes_exact_completion_not_queued(self):
        job = 'action:ab_train_knight'
        self.assertEqual(completions([event(1470, job), event(1500, 'idle')]), [(1500, 'knight')])
        self.assertEqual(completions([event(1471, job)]), [])
        with self.assertRaises(ValueError):
            completions([event(1470, job)])
        with self.assertRaises(ValueError):
            completions([event(1470, job), event(1499, 'idle')])

    def test_fields_can_be_reassigned(self):
        farm = 'gather:food:farm_patch'
        self.assertEqual(depleted_fields([event(1, farm), event(2, 'gather:wood:forest'),
                                          event(3, farm), event(500, 'idle')]), [500])

    def test_unequal_samples_and_censoring(self):
        summary = summarize([sample(None), sample(1200)])
        self.assertEqual(summary['six'], 1350)
        self.assertEqual(summary['no_six'], 1)
        self.assertEqual(summary['no_eight'], 2)
        rows = []
        for c in PLANS:
            for i in range(len(TEST)):
                for s in SIGHT:
                    snapshot = sample(1200 if c=='BF' else 1230)
                    rows.append(dict(code=c, index=i, sight=s, military={'1320': snapshot, '1500': snapshot}))
        self.assertTrue(evaluate(rows)['passed'])
        rows[-1]['military']['1500'] = sample(1200, 500)
        rows[-2]['military']['1500'] = sample(1200, 2000)
        bad = evaluate(rows)
        self.assertTrue(bad['gates']['value_1500'])
        self.assertFalse(bad['passed'])
        with self.assertRaises(ValueError):
            evaluate(rows[:-1])
