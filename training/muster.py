"""Continue the external economy to fixed dates, using the generated military commands."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from tools.generals import KHAN, render
from tools.opening_plan import Plan
from tools.per_vm import Reader
from training.lines import BUILDINGS, COST, NAMES, RESEARCH, SLOT, TIME, UPGRADE
from training.opening_check import FOLDER, TEST
from training.per_eval import setup
from training.workbench import Launcher, RES, REVISION, ROOT, TECH, Workbench

IDS = ('38', '358', '24', '6', '93', '4', '7')
RESEARCH_IDS = ('', 'ri-pikeman', 'ri-crossbow', 'ri-elite-skirmisher')
REF = 1080
CHECKS = (1320, 1500)
SIGHT = ('unseen', 'knights', 'coalition')
EXTRA = {
    'ri-wheel-barrow': ('research_wheelbarrow', 'town_center'),
    'ri-fletching': ('research_fletching', 'blacksmith'),
    'ri-forging': ('research_forging', 'blacksmith'),
    'ri-bow-saw': ('ab_bow_saw', 'lumber_camp'),
    'ri-bodkin-arrow': ('ab_bodkin', 'blacksmith'),
    'ri-bloodlines': ('ab_bloodlines', 'stable')
}
REQUIRES = {'ri-bodkin-arrow': 'ri-fletching', 'ri-bow-saw': 'ri-double-bit-axe'}
FULL_TECH = {**TECH, **EXTRA}
SITE = ('siege_workshop', 'monastery')


def register(game, name, actor, task, duration, costs, creates=None):
    if name in game['actions']:
        raise ValueError('action name collision')
    data = dict(name=name, taskType=task, duration=int(duration),
                costs={k: int(v) for k, v in zip(RES, costs) if v})
    if task == 'research':
        data['repeatable'] = False
    elif task == 'build':
        data['many_workers'] = 'aoe2'
        data['creates'] = {creates: 1}
        game['entities'][creates] = dict(name=creates, kind='building', actions=[])
    elif task == 'train':
        data['creates'] = {creates: 1}
        game['entities'][creates] = dict(name=creates, kind='unit')
        data['costs']['pop'] = 1
        game['population']['consumedByEntityType'][creates] = 1
    else:
        raise ValueError(task)
    game['actions'][name] = data
    game['entities'][actor]['actions'].append(name)


def extend(source):
    game = copy.deepcopy(source)
    for i, name in enumerate(NAMES):
        actor = BUILDINGS[SLOT[i]].replace('-', '_')
        register(game, 'ab_train_'+name, actor, 'train', TIME[i], COST[i], 'ab_'+name)
        if 1 <= i <= 3:
            register(game, 'ab_research_'+name, actor, 'research', RESEARCH[i], UPGRADE[i])
    register(game, 'build_siege_workshop', 'villager', 'build', 40, [0, 200, 0], 'siege_workshop')
    register(game, 'build_monastery', 'villager', 'build', 40, [0, 175, 0], 'monastery')
    register(game, 'ab_train_ram', 'siege_workshop', 'train', 36, [0, 160, 75], 'ab_ram')
    register(game, 'ab_bloodlines', 'stable', 'research', 50, [150, 0, 100])
    register(game, 'ab_bow_saw', 'lumber_camp', 'research', 50, [150, 100, 0])
    register(game, 'ab_bodkin', 'blacksmith', 'research', 35, [200, 0, 100])
    return game


@contextmanager
def sandbox(repo, bun):
    """Private, ephemeral input overlay. Never alter the Workbench checkout or game install."""
    original = Path(repo).resolve()
    version = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=original, text=True).strip()
    if version != REVISION or subprocess.call(['git', 'diff', '--quiet', 'HEAD', '--', 'src', 'data'],
                                              cwd=original):
        raise ValueError('unexpected Workbench sources')
    backend = Workbench.__new__(Workbench)
    backend.bun = str(bun)
    raw = json.loads((original/'data/aoe2-game.json').read_text(encoding='utf8'))
    backend.game = extend(raw)
    with TemporaryDirectory() as tmp:
        backend.repo = folder = Path(tmp)
        (folder/'data').mkdir()
        (folder/'data/aoe2-game.json').write_text(json.dumps(backend.game), encoding='utf8')
        shutil.copytree(original/'src', folder/'src')
        for package in ('chevrotain', '@chevrotain', 'lodash-es'):
            dependency = original/'node_modules'/package
            if dependency.exists():
                shutil.copytree(dependency, folder/'node_modules'/package)
        backend.process = subprocess.Popen(
            [str(bun), 'run', '--no-install', str(ROOT/'tools/workbench_runner.mjs'), str(folder)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf8')
        with backend:
            yield backend


class Muster(Launcher):
    def __init__(self, reader, game, setting, boars):
        super().__init__(reader, game, setting, boars)
        self.sight = 'unseen'
        self.finishes = {}
        self.last_order = -1
        self.forces = np.zeros(len(IDS), int)
        self.six = self.eight = None

    def push(self, action, owner, count=1):
        super().push(action, owner, count)
        self.finishes[action] = self.now+self.source['actions'][action]['duration']

    def ready(self, action):
        return self.now >= self.finishes.get(action, 10**6)

    def available(self, operator, name):
        if operator == 'can-build' and name == 'town-center' and self.counts['town_center']:
            return None
        if operator == 'can-build' and name == 'siege-workshop' and not self.counts['blacksmith']:
            return None
        if operator == 'can-train' and name in IDS:
            i = IDS.index(name)
            if i in (1, 2, 3) and not self.ready('ab_research_'+NAMES[i]):
                return None
            if i >= 4 and self.ready('ab_research_'+NAMES[i-3]):
                return None
            action = 'ab_train_'+NAMES[i]
            actor = BUILDINGS[SLOT[i]].replace('-', '_')
        elif operator == 'can-train' and name == 'battering-ram':
            action, actor = 'ab_train_ram', 'siege_workshop'
        elif operator == 'can-research' and name in RESEARCH_IDS:
            i = RESEARCH_IDS.index(name)
            action, actor = 'ab_research_'+NAMES[i], BUILDINGS[SLOT[i]].replace('-', '_')
        elif operator == 'can-research' and name in EXTRA:
            if name in REQUIRES and not self.ready(FULL_TECH[REQUIRES[name]][0]):
                return None
            action, actor = EXTRA[name]
        else:
            return super().available(operator, name)
        if operator == 'can-research' and self.sent[action]:
            return None
        if self.counts[actor] < 1 or actor in self.busy:
            return None
        costs = self.source['actions'][action]['costs']
        if any(self.stock.get(k, 0)+1e-6 < v for k, v in costs.items()):
            return None
        return action, actor, costs

    def count_army(self, state, now):
        self.now = now
        count = state['counts']
        troops = np.asarray([count.get('ab_'+k, 0) for k in NAMES])
        for i in range(1, 4):
            if self.ready('ab_research_'+NAMES[i]):
                troops[i] += troops[i+3]
                troops[i+3] = 0
        self.forces = troops
        if troops.sum() >= 6 and self.six is None:
            self.six = now
        if troops.sum() >= 8 and self.eight is None:
            self.eight = now

    def snapshot(self, state, now):
        x = super().snapshot(state, now)
        if state['checks'][3] is None:
            return x
        self.count_army(state, now)
        x['current-age',] = 2
        if self.sight == 'coalition':
            x.update({k: v for k, v in setup(1, np.array([1]), (2, 6)).items()
                      if k[0] in ('player-in-game', 'stance-toward', 'players-stance')})
        if now >= REF and self.sight != 'unseen':
            report = np.zeros((1, 9), int)
            report[0, 2] = 4 if self.sight == 'knights' else 3
            x['players-unit-type-count', '38'] = report
            if self.sight == 'coalition':
                archers = np.zeros((1, 9), int)
                archers[0, 6] = 4
                x['players-unit-type-count', '4'] = archers
        for key in SITE:
            x['building-type-count', key.replace('_', '-')] = self.counts[key]
            x['building-type-count-total', key.replace('_', '-')] = self.sent['build_'+key]
        for i, unit in enumerate(IDS):
            x['unit-type-count', unit] = int(self.forces[i])
            if 1 <= i <= 3:
                x['research-completed', RESEARCH_IDS[i]] = self.ready('ab_research_'+NAMES[i])
        x['unit-type-count-total', 'battering-ram'] = self.sent['ab_train_ram']
        x['military-population',] = int(self.forces.sum())+1+self.counts['ab_ram']
        x['population-headroom',] -= int(self.forces.sum())+self.counts['ab_ram']
        return x

    def military(self, state, now):
        self.count_army(state, now)
        upgrades = ['ab_research_'+k for k in NAMES[1:4]]+[t[0] for t in FULL_TECH.values()]
        return dict(stock={k: round(v, 2) for k, v in state['stock'].items() if k in RES or k == 'pop'},
                    people=state['counts']['villager'], rams=state['counts'].get('ab_ram', 0),
                    army=self.forces.tolist(), total=int(self.forces.sum()),
                    value=int((self.forces @ COST).sum()), six=self.six, eight=self.eight,
                    researched=[k for k in upgrades if self.ready(k)],
                    pending=[k for k in upgrades if k in self.finishes and not self.ready(k)],
                    idle=state['idle'], chain=[e for e in self.events if e[1].startswith('ab_')],
                    fallback=len(self.fallbacks))


def start(backend, code, index):
    reference = json.loads((FOLDER/'validation.json').read_text())
    expected = reference['results'][code][index]
    setting, boars, dt = TEST[index]
    agent = Muster(Reader(render(KHAN, None if code == 'base' else Plan(code))), backend.game, setting, boars)
    result = agent.execute(backend, step=dt)
    for key in ('dsl_sha256', 'counts', 'milestones', 'stock', 'debt', 'missing'):
        if expected[key] != result[key]:
            raise ValueError(f'opening changed: {key}, {expected[key]}, {result[key]}')
    if result['warnings'] or result['late'] or not backend.crosscheck(agent.lines, result['time'], agent.report):
        raise ValueError('invalid opening')
    return agent


def continue_play(backend, original, step, sight, checks=CHECKS):
    agent = copy.deepcopy(original)
    agent.sight = sight
    stats = {}
    first = agent.history[-1]['time']+step
    for now in range(first, checks[-1]+1, step):
        state = agent.observe(backend, now)
        if now in checks:
            stats[str(now)] = agent.military(state, now)
            if not backend.crosscheck(agent.lines, now, state):
                raise ValueError('stock check failed')
        if now == checks[-1]:
            break
        agent.step(state, now)
    if len(stats) != len(checks):
        raise ValueError('unobserved checkpoint')
    agent.report = backend.replay(agent.lines, now, full=True)
    result = agent.result(now)
    if agent.report['stock'] != state['stock'] or agent.report['counts'] != state['counts']:
        raise ValueError('final replay differs from online report')
    result.update(military=stats, sight=sight, cli=True)
    return result, agent
