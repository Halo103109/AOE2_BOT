"""Test a single alternative convention for expired farms after reaching Castle Age."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools.generals import KHAN, render
from tools.opening_plan import Plan
from tools.per_vm import Reader
from training.muster import Muster, SIGHT, continue_play, sandbox
from training.muster_eval import depleted_fields, report
from training.muster_run import PLANS, digest, trace_name
from training.opening_check import FOLDER, TEST
from training.series_check import save
from training.workbench import ROOT

TRACES = ROOT/'build/farms'


def digest_renewal():
    files = [Path(__file__), ROOT/'docs/farm-protocol.md', ROOT/'training/muster_eval.py']
    return sha256(digest().encode()+b''.join(p.read_bytes().replace(b'\r\n', b'\n') for p in files)).hexdigest()


class WithActivity:
    def __init__(self, backend):
        self.backend = backend

    def replay(self, lines, now):
        return self.backend.replay(lines, now, full=True)


class Renew(Muster):
    refresh = False

    def observe(self, backend, now):
        return super().observe(WithActivity(backend) if self.refresh else backend, now)

    def snapshot(self, state, now):
        x = super().snapshot(state, now)
        if self.refresh:
            lost = len(depleted_fields(state['events']))
            working = sum(task == 'gather:food:farm_patch' for task in state['tasks'].values())
            if working > self.counts['farm']-lost or self.sent['build_farm'] < self.counts['farm']:
                raise ValueError('farm accounting failed')
            x['building-type-count', 'farm'] -= lost
            x['building-type-count-total', 'farm'] -= lost
        return x


def run(backend, dest=TRACES):
    reference = json.loads((FOLDER/'validation.json').read_text())['results']
    token = digest_renewal()
    dest.mkdir(exist_ok=True, parents=True)
    for i, (setting, boars, step) in enumerate(TEST):
        for code in PLANS:
            anchor = reference[code][i]
            per = render(KHAN, None if code == 'base' else Plan(code))
            if anchor['script'] != sha256(per.encode()).hexdigest():
                raise ValueError('script mismatch')
            opening = Renew(Reader(per), backend.game, setting, boars)
            baseline = opening.execute(backend, step=step)
            for k in ('dsl_sha256', 'counts', 'milestones', 'stock', 'debt', 'missing', 'late', 'warnings'):
                if anchor[k] != baseline[k]:
                    raise ValueError(f'unmatched opening {k}')
            backend.crosscheck(opening.lines, baseline['time'], opening.report)
            opening.refresh = True
            for sight in SIGHT:
                key = trace_name(code, i, sight)
                row, agent = continue_play(backend, opening, step, sight)
                row.update(code=code, index=i, step=step, setting=setting, boars=boars, opening=anchor['dsl_sha256'],
                           script=anchor['script'], fingerprint=token)
                (dest/(key+'.dsl')).write_text('\n'.join(agent.lines)+'\n', encoding='ascii', newline='\n')
                save(dest/(key+'.json'), dict(summary=row, history=agent.history,
                                              events=agent.events, warnings=agent.report['warnings'],
                                              fallbacks=agent.fallbacks, activity=agent.report['events']))
                last = row['military']['1500']
                print(key, last['total'], last['value'], last['six'], row['warnings'], row['missing'],
                      'late', row['late'], flush=True)
    if digest_renewal() != token:
        raise ValueError('files changed during trial')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path, nargs='?')
    parser.add_argument('--bun', default='bun')
    args = parser.parse_args()
    if args.repo:
        with sandbox(args.repo, args.bun) as engine:
            run(engine)
    data = report(TRACES, digest_renewal())
    print(data['earlier'], data['gates'])
    for c in PLANS:
        print(c, data['tables'][c]['all'])
    save(FOLDER/'farms.json', data)
