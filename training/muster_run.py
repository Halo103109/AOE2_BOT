"""Re-run frozen openings, fork the same state three ways and save external traces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools.generals import KHAN, render
from tools.opening_plan import Plan
from training.muster import SIGHT, continue_play, sandbox, start
from training.opening_check import FOLDER, TEST, runner_fingerprint
from training.series_check import save
from training.workbench import ROOT, REVISION

TRACES = ROOT/'build/muster'
PLANS = ('base', 'BF')


def digest():
    data = [ROOT/'training/muster.py', Path(__file__), ROOT/'docs/muster-protocol.md', FOLDER/'validation.json',
            ROOT/'experiments/lines-v1/kernel.json']
    return sha256(b''.join(p.read_bytes().replace(b'\r\n', b'\n') for p in data)).hexdigest()


def trace_name(code, index, sight):
    return '-'.join((code, str(index), sight))


def run(backend, dest=TRACES):
    reference = json.loads((FOLDER/'validation.json').read_text())
    fingerprint = digest()
    if reference['revision'] != REVISION or reference['fingerprint'] != runner_fingerprint():
        raise ValueError('invalid opening reference')
    dest.mkdir(exist_ok=True, parents=True)
    for index, (setting, boars, step) in enumerate(TEST):
        for code in PLANS:
            per = render(KHAN, None if code == 'base' else Plan(code))
            anchor = reference['results'][code][index]
            if (setting, boars, step) != (anchor['setting'], anchor['boars'], anchor['scan']):
                raise ValueError('wrong condition')
            if anchor['script'] != sha256(per.encode()).hexdigest():
                raise ValueError('wrong script')
            opening = start(backend, code, index)
            for sight in SIGHT:
                key = trace_name(code, index, sight)
                row, agent = continue_play(backend, opening, step, sight)
                row.update(code=code, index=index, step=step, setting=setting, boars=boars,
                           opening=anchor['dsl_sha256'], script=anchor['script'], fingerprint=fingerprint)
                (dest/(key+'.dsl')).write_text('\n'.join(agent.lines)+'\n', encoding='ascii', newline='\n')
                save(dest/(key+'.json'), dict(summary=row, history=agent.history,
                                              events=agent.events, warnings=agent.report['warnings'],
                                              fallbacks=agent.fallbacks, activity=agent.report['events']))
                last = row['military']['1500']
                print(key, last['total'], last['value'], last['six'], row['warnings'], row['missing'],
                      'late', row['late'], flush=True)
    if digest() != fingerprint:
        raise RuntimeError('experiment files changed during run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('--bun', default='bun')
    args = parser.parse_args()
    with sandbox(args.repo, args.bun) as engine:
        run(engine)
