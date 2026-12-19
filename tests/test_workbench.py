import unittest

from tools.per_program import Program, start
from tools.per_economy import economy
from tools.per_vm import Reader
from training.workbench import Launcher


def initial():
    return dict(tasks={}, counts=dict(town_center=1, villager=3, scout_cavalry=1),
                stock=dict(food=200, wood=200, gold=100, stone=200, pop=1),
                checks=[None]*4, idle=0)


class WorkbenchTests(unittest.TestCase):
    def harness(self):
        p = Program()
        start(p)
        economy(p)
        game = {'actions': dict(build_house=dict(costs=dict(wood=25)),
                                train_villager=dict(costs=dict(food=50, pop=1)),
                                build_lumber_camp=dict(costs=dict(wood=100)),
                                build_mill=dict(costs=dict(wood=100)))}
        return Launcher(Reader(p.text()), game)

    def test_construction_debit_precedes_next_order(self):
        case = initial()
        case['counts']['villager'] = 8
        agent = self.harness()
        agent.step(case, 0)
        self.assertEqual(agent.sent['build_house'], 1)
        self.assertEqual(agent.sent['build_lumber_camp'], 1)
        self.assertEqual(agent.sent['build_mill'], 0)
        self.assertEqual(agent.stock['wood'], 75)
        self.assertEqual(agent.stock['pop'], 0)
        self.assertEqual(case['stock']['wood'], 200)

    def test_mining_is_not_sent_to_lumber(self):
        case = initial()
        case['counts'].update(villager=18, mining_camp=1, lumber_camp=1, mill=1)
        agent = self.harness()
        agent.step(case, 400)
        self.assertTrue(any(line.endswith(' to gold_mine') for line in agent.lines))
        self.assertFalse(any(' to gold ' in line for line in agent.lines))

    def test_house_headroom_and_busy_town_center(self):
        case = initial()
        case['stock']['pop'] = 0
        agent = self.harness()
        agent.step(case, 0)
        self.assertEqual(agent.sent['train_villager'], 0)
        case['stock']['pop'] = 5
        case['tasks']['town_center-1'] = 'action:research_loom'
        agent.step(case, 15)
        self.assertEqual(agent.sent['train_villager'], 0)
        case['tasks']['town_center-1'] = 'idle'
        agent.step(case, 30)
        self.assertEqual(agent.sent['train_villager'], 1)
