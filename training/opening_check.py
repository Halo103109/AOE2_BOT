"""Frozen factorial opening comparison with separate development and validation conditions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools.generals import CAPTAINS, render
from tools.opening_plan import Plan
from tools.per_vm import Reader
from training.campaign import EXP
from training.lines import COST
from training.series_check import save
from training.workbench import Launcher, REVISION, ROOT, Workbench

FOLDER = EXP/'opening-v1'
TRACES = ROOT/'build'/'workbench'
DEV = (('normal', 2, 5), ('conservative', 1, 5))
TEST = (('normal', 1, 5), ('conservative', 2, 5), ('normal', 2, 3), ('conservative', 0, 5), ('normal', 1, 15))
PLANS = ('base', 'B', 'F', 'W', 'BF', 'BW', 'FW', 'BFW')
VERSION = ('training/workbench.py', 'tools/workbench_runner.mjs', 'tools/opening_plan.py',
           'tools/per_economy.py', 'tools/per_vm.py', 'training/opening_check.py')


def eligible(row):
    count, stock = row['counts'], row['stock']
    recruit = False
    for kind, building in ((0, 'stable'), (4, 'barracks'), (5, 'archery_range'), (6, 'archery_range')):
        if count.get(building, 0) and all(stock[k] >= c for k, c in zip(('food', 'wood', 'gold'), COST[kind])):
            recruit = True
    return bool(row['milestones'][-1] is not None and count['villager'] >= 25 and count.get('barracks', 0)
                and (count.get('stable', 0) or count.get('archery_range', 0)) and stock.get('pop', 0) >= 1
                and not row['debt'] and not row['warnings'] and not row['missing'] and not row['late']
                and recruit and row['cli'])


def time(row):
    return row['milestones'][-1] if row['milestones'][-1] is not None else 1800


def runner_fingerprint():
    return sha256(b''.join((ROOT/p).read_bytes().replace(b'\r\n', b'\n') for p in VERSION)).hexdigest()


def candidate(code):
    """Replay the shipped opening. No emergency is injected in the mobilization study."""
    if code == 'base':
        return render(CAPTAINS[0])
    return render(CAPTAINS[0], Plan(code), emergency=True)


def trial(backend, code, spec, folder=TRACES):
    setting, boars, scan = spec
    key = '-'.join(map(str, (code, *spec)))
    script = candidate(code)
    agent = Launcher(Reader(script), backend.game, setting, boars)
    row = agent.execute(backend, step=scan)
    row.update(code=code, setting=setting, boars=boars, scan=scan, script=sha256(script.encode()).hexdigest(),
               cli=backend.crosscheck(agent.lines, row['time'], agent.report))
    row['ok'] = eligible(row)
    folder.mkdir(exist_ok=True, parents=True)
    (folder/(key+'.dsl')).write_text('\n'.join(agent.lines)+'\n', encoding='ascii', newline='\n')
    save(folder/(key+'.json'), dict(summary=row, history=agent.history,
                                    events=agent.events, warnings=agent.report['warnings'],
                                    fallbacks=agent.fallbacks, activity=agent.report['events']))
    print(key, row['milestones'], 'idle', row['idle'], 'workers', row['counts']['villager'],
          'fallback', row['full_food_fallbacks'], 'eligible', row['ok'], row['warnings'], flush=True)
    return row


def choose(conditions):
    valid = [(sum(time(s) for s in rows), max(time(s) for s in rows),
              len(key) if key != 'base' else 0, key)
             for key, rows in conditions.items() if len(rows) == len(DEV) and all(r['ok'] for r in rows)]
    if not valid:
        raise ValueError('no policy passed development')
    return min(valid)[-1]


def development(backend):
    result = {}
    for key in PLANS:
        result[key] = [trial(backend, key, spec) for spec in DEV]
    return dict(revision=REVISION, fingerprint=runner_fingerprint(), results=result, selected=choose(result))


def confirm(backend, dev):
    key = dev['selected']
    if dev['fingerprint'] != runner_fingerprint() or key != choose(dev['results']) or key == 'base':
        raise ValueError('no verified alternative to test')
    results = {name: [trial(backend, name, spec) for spec in TEST] for name in ('base', key)}
    gain = [time(left)-time(right) for left, right in zip(results['base'], results[key])]
    checks = dict(eligible=all(r['ok'] for r in results[key]), improvement=sum(gain)/len(gain) >= 30,
                  regression=min(gain) >= -30)
    return dict(selected=key, revision=REVISION, fingerprint=runner_fingerprint(), results=results,
                earlier=gain, mean=sum(gain)/len(gain), checks=checks, passed=all(checks.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo', type=Path)
    p.add_argument('--bun', default='bun')
    p.add_argument('--confirm', action='store_true')
    args = p.parse_args()
    FOLDER.mkdir(exist_ok=True, parents=True)
    with Workbench(args.repo, args.bun) as backend:
        if args.confirm:
            report = confirm(backend, json.loads((FOLDER/'development.json').read_text()))
            save(FOLDER/'validation.json', report)
            print(report['earlier'], report['mean'], report['checks'])
        else:
            report = development(backend)
            save(FOLDER/'development.json', report)
            print('selected', report['selected'])
