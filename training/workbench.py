"""Causal early-economy harness. Build Order Workbench owns time, stock and queues."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from tools.per_vm import Machine
from training.per_eval import setup

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'd6da5f85a3be0cf9a38b0eb37d3d7ff3389eef86'
RES = ('food', 'wood', 'gold', 'stone')
OPENING = ('advance_feudal_age', 'advance_castle_age')
TECH = {'ri-loom': ('research_loom', 'town_center'), 'feudal-age': (OPENING[0], 'town_center'),
        'castle-age': (OPENING[1], 'town_center'), 'ri-double-bit-axe': ('research_double_bit_axe', 'lumber_camp'),
        'ri-horse-collar': ('research_horse_collar', 'mill')}
STRUCTURES = ('house', 'lumber_camp', 'mill', 'mining_camp', 'barracks', 'blacksmith',
              'market', 'archery_range', 'stable', 'farm', 'town_center')
ACTIONS = {'train': 'can-train', 'build': 'can-build', 'research': 'can-research'}


class Workbench:
    """One local Bun worker. All jobs are synchronous, bounded, and end on context exit."""
    def __init__(self, repo, bun='bun'):
        self.repo = Path(repo).resolve()
        version = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=self.repo, text=True).strip()
        dirty = subprocess.call(['git', 'diff', '--quiet', 'HEAD', '--', 'src', 'data'], cwd=self.repo)
        if version != REVISION or dirty:
            raise ValueError('use a clean reference Build Order Workbench checkout')
        self.game = json.loads((self.repo/'data/aoe2-game.json').read_text(encoding='utf8'))
        self.bun = str(bun)
        self.process = subprocess.Popen(
            [str(bun), 'run', '--no-install', str(ROOT/'tools/workbench_runner.mjs'), str(self.repo)],
            text=True, encoding='utf8', stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
        finally:
            self.process.stdout.close()

    def replay(self, lines, now, full=False):
        self.process.stdin.write(json.dumps(dict(orders='\n'.join(lines)+'\n', until=now, full=full))+'\n')
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        if not raw:
            raise RuntimeError('Workbench exited early')
        state = json.loads(raw)
        if 'error' in state:
            raise ValueError(state['error'])
        if state['debt'] or any(v < -1e-6 for v in state['stock'].values()):
            raise ValueError('unexpected resource debt')
        return state

    def crosscheck(self, lines, now, state):
        """Run the unmodified reference CLI on the finished plan, independently of the bridge."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'plan.dsl'
            path.write_text('\n'.join(lines)+'\n', encoding='ascii')
            result = subprocess.check_output(
                [self.bun, 'run', '--no-install', 'src/index.ts', '--game', 'data/aoe2-game.json',
                 '--build', str(path), '--at', str(now), '--strict'], cwd=self.repo, encoding='utf8', timeout=45)
        stock = {name: float(v) for name, v in re.findall(r'(\w+): ([0-9.]+)', result.splitlines()[0])}
        for key in (*RES, 'pop'):
            if abs(stock[key]-state['stock'].get(key, 0)) > .0051:
                raise ValueError('stock differs from standalone CLI')
        if int(re.search(r'^warnings: (\d+)', result, re.M).group(1)) != len(state['warnings']):
            raise ValueError('warning count differs from CLI')
        marks = re.findall(r'^  (?:clicked|completed) advance_\w+: (.+)$', result, re.M)
        times = [sum(int(i)*s for i, s in zip(v.split(':'), (60, 1))) if ':' in v else None for v in marks]
        if times != state['checks']:
            raise ValueError(f'age targets differ from CLI: {times}')
        return True


def base_lines(setting):
    return ['evaluation 2400', 'debt-floor 0', 'ruleset aoe2', 'setting arabia',
            'setting '+setting+'_efficiency',
            *(f'score time {phase} {action}' for action in OPENING for phase in ('clicked', 'completed')),
            'queue find_starter_sheep', 'queue find_sheep x3']


class Launcher(Machine):
    """Apply a rule's debits before the next rule, as if the first order was accepted.

    Actual scheduling and completion are verified from the Workbench replay, including
    housing, age prerequisites, building duration, travel overhead and occupied queues.
    """
    def __init__(self, reader, game, setting='normal', boars=2):
        super().__init__(reader, 1)
        self.source = game
        self.lines = base_lines(setting)
        self.max_boars = boars
        self.sent = Counter()
        self.events = []
        self.history = []
        self.report = {}
        self.fallbacks = []

    def available(self, operator, name):
        if operator == 'can-build':
            actor = 'villager'
            action = 'build_'+name.replace('-', '_')
            if not self.free:
                return None
        elif operator == 'can-train' and name == 'villager':
            action, actor = 'train_villager', 'town_center'
        elif operator == 'can-research' and name in TECH:
            action, actor = TECH[name]
            if self.sent[action]:
                return None
        else:
            return None
        if action not in self.source['actions']:
            return None
        if actor != 'villager' and (self.counts[actor] < 1 or actor in self.busy):
            return None
        costs = self.source['actions'][action].get('costs', {})
        if any(self.stock.get(k, 0)+1e-6 < cost for k, cost in costs.items()):
            return None
        return action, actor, costs

    def test(self, node):
        if node[0] in ACTIONS.values():
            return self.available(*node) is not None
        return super().test(node)

    def push(self, action, owner, count=1):
        self.sent[action] += 1
        self.lines.append(f'at {self.now} queue {action} using {owner}')
        self.events.append((self.now, action, count))

    def apply(self, key, cmd, mask):
        op, raw = cmd[0], cmd[1:]
        if op not in ACTIONS:
            return super().apply(key, cmd, mask)
        job = self.available(ACTIONS[op], raw[0])
        if job is None:
            raise ValueError('order not executable at scan')
        action, actor, costs = job
        if actor == 'villager':
            owner = self.free.pop(0)
            self.push(action, f'villager {owner}')
            self.values['building-type-count-total', raw[0]] += 1
            self.busy_workers.add(owner)
        else:
            self.push(action, actor)
            self.busy.add(actor)
        for k, cost in costs.items():
            self.stock[k] -= cost
            if k in RES:
                self.values[k+'-amount',] = self.stock[k]
        self.values['housing-headroom',] = self.stock.get('pop', 0)

    def snapshot(self, state, now):
        self.now = now
        self.counts = count = Counter(state['counts'])
        self.stock = dict(state['stock'])
        work = state['tasks']
        self.busy = {k.rsplit('-', 1)[0] for k, label in work.items() if label.startswith('action:')}
        self.worker = {i: work.get(f'villager-{i}', 'idle') for i in range(1, count['villager']+1)}
        self.busy_workers = {i for i, label in self.worker.items() if label.startswith('action:')}
        # Use idle or chopping workers before moving people off food. Do not disturb a farmer
        # if any other worker can construct this building.
        def priority(i):
            status = self.worker[i]
            return (status != 'idle', 'wood' not in status, 'farm_patch' in status, -i)
        self.free = sorted(set(self.worker)-self.busy_workers, key=priority)
        x = setup(1, np.array([1]), (2,))
        x['game-time',] = now
        x['current-age',] = int(state['checks'][1] is not None)
        x['housing-headroom',] = self.stock.get('pop', 0)
        x['population-headroom',] = 199-count['villager']
        x['unit-type-count', 'villager'] = count['villager']
        x['unit-type-count-total', 'villager'] = count['villager']+int(
            work.get('town_center-1') == 'action:train_villager')
        for key in RES:
            x[key+'-amount',] = self.stock.get(key, 0)
        for name in STRUCTURES:
            label = name.replace('_', '-')
            x['building-type-count', label] = count[name]
            x['building-type-count-total', label] = max(count[name], self.sent['build_'+name])
        return x

    def manage(self):
        """Approximate the engine's economic micro using only the script's requested shares."""
        if self.sent['lure_boar'] < self.max_boars and self.free:
            if (self.worker and len(self.worker) >= (8, 14)[self.sent['lure_boar']]
                    and 'villager' not in self.busy):
                who = self.free.pop(0)
                self.push('lure_boar', f'villager {who}')
                self.busy_workers.add(who)
        # Only rebalance every 15s, but an idle worker can be assigned on the next scan.
        ratios = np.array([int(self.sns['sn-'+k+'-gatherer-percentage'][0]) for k in RES])
        if not self.counts['mining_camp']:
            ratios[2] = 0
        ratios[3] = 0
        if ratios.sum() <= 0:
            raise ValueError('missing gatherer shares')
        villagers = [i for i in self.worker if i not in self.busy_workers]
        expected = ratios/ratios.sum()*len(villagers)
        want = np.floor(expected).astype(int)
        leftover = len(villagers)-int(want.sum())
        want[np.argsort(want-expected, kind='stable')[:leftover]] += 1
        # Workbench treats matching selectors as candidates, not as ordered
        # fallbacks. A reachable forest must never satisfy a gold assignment.
        choices = {'food': 'farm_patch boar sheep berries', 'gold': 'gold_mine',
                   'wood': 'forest' if self.counts['lumber_camp'] else 'straggler_trees'}
        # Keep current jobs where possible. Each assignment is an explicit Workbench operation.
        tasks = {k: [] for k in RES}
        new = []
        for i in villagers:
            status = self.worker[i]
            if status.startswith('gather:'):
                tasks[status.split(':')[1]].append(i)
            else:
                new.append(i)
        extra = []
        for j, resource in enumerate(RES):
            group = tasks[resource]
            group.sort(key=lambda i: ('farm_patch' not in self.worker[i], i))
            if self.now % 15 == 0:
                if resource == 'wood' and self.counts['lumber_camp']:
                    for i in group[:want[j]]:
                        if 'straggler_trees' in self.worker[i]:
                            self.lines.append(f'at {self.now} assign villager {i} to forest')
                extra.extend(group[want[j]:])
            want[j] -= min(len(group), want[j])
        free = new+extra
        for i in free:
            target = int(want.argmax())
            if not want[target]:
                raise ValueError('unaccounted gatherer')
            want[target] -= 1
            job = RES[target]
            assign = choices[job]
            if job == 'food' and self.now < 20:
                assign = 'straggler_trees'
            self.lines.append(f'at {self.now} assign villager {i} to {assign}')
        if self.now % 15 == 0 and want.sum():
            raise ValueError('incomplete allocation')

    def step(self, state, now):
        inputs = self.snapshot(state, now)
        self.scan(inputs)
        self.manage()
        self.history.append(dict(time=now, people=self.counts['villager'], stock=state['stock'],
                                 tasks=Counter(self.worker.values()), idle=round(state['idle'], 2)))

    def observe(self, backend, now):
        """Resolve a rejected food assignment without altering any other player decision."""
        state = backend.replay(self.lines, now)
        fallback = False
        for warning in state['warnings']:
            if warning['code'] not in ('RESOURCE_FULL', 'NO_RESOURCE'):
                continue
            matched = re.search(r'DSL line (\d+)\)', warning['message'])
            if not matched:
                raise ValueError('unlocated resource failure')
            k = int(matched.group(1))-1
            previous = self.lines[k]
            if previous.endswith(' to farm_patch boar sheep berries'):
                if self.history and warning['time'] < self.history[-1]['time']:
                    raise ValueError('retroactive assignment')
                self.lines[k] = previous.split(' to ')[0]+' to forest'
                self.fallbacks.append((warning['time'], k+1))
                fallback = True
        return backend.replay(self.lines, now) if fallback else state

    def execute(self, backend, limit=1800, step=5, progress=False):
        if limit % step or 15 % step or not 0 <= self.max_boars <= 2:
            raise ValueError('use a compatible step and horizon')
        for now in range(0, limit+1, step):
            state = self.observe(backend, now)
            if progress and now % 300 == 0:
                print(now, state['counts'], state['stock'], state['checks'], flush=True)
            if state['checks'][-1] is not None or now == limit:
                break
            self.step(state, now)
        self.report = backend.replay(self.lines, now, full=True)
        return self.result(now)

    def result(self, ended):
        report = self.report
        issued, done = Counter(), Counter()
        for event in report['events']:
            if event['to'].startswith('action:'):
                done[event['to'][7:]] += 1
        for _, item, _ in self.events:
            issued[item] += 1
        missing = {k: v-done[k] for k, v in issued.items() if done[k] != v}
        times = [(e['time'], e['to'][7:]) for e in report['events'] if e['to'].startswith('action:')
                 and e['to'][7:] in issued]
        late = Counter(times)-Counter((t, act) for t, act, _ in self.events)
        warnings = Counter(row['code'] for row in report['warnings'])
        return dict(time=ended, n=len(self.history), milestones=report['checks'], jobs=dict(self.sent),
                    first={name: next(t for t, a, _ in self.events if a == name) for name in self.sent},
                    counts=report['counts'], stock=report['stock'], idle=round(report['idle'], 3),
                    lost=round(report['lost'], 3), debt=report['debt'], warnings=warnings,
                    delivery=report['gathered'], missing=missing, late=sum(late.values()),
                    full_food_fallbacks=len(self.fallbacks),
                    dsl_sha256=hashlib.sha256(('\n'.join(self.lines)+'\n').encode()).hexdigest())
