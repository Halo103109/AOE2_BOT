"""Assemble and read back the relay version. The release directory is not a game directory."""
from hashlib import sha256
import json

from tools.commanders_bf import CAPTAINS, PROBES, OUT, build, inputs, script, verify
from tools.per_program import sn
from tools.relay import render
from training.campaign import EXP

NAME = 'AOE2_BOT-Commanders-052'
REPORT = EXP/'commanders-v1/package-052.json'


def evidence():
    source = EXP/'commanders-v1/relay.json'
    results = json.loads(source.read_text())
    if not results['passed'] or not all(results['gates'].values()):
        raise ValueError('signal timing test failed')
    expected = '    '+sn('number-defend-groups', 1)+'\n'
    for item in (*CAPTAINS, *PROBES):
        base = script(item)
        if base.count(expected)!=1 or render(item, False, False)!=base.replace(expected, ''):
            raise ValueError('unexpected change to standard decision rules')
    return dict(inputs(), relay=sha256(source.read_bytes().replace(b'\r\n', b'\n')).hexdigest())


def assemble(dest=OUT):
    return dict(version='0.5.2', evidence=evidence(), play=build(dest/NAME, CAPTAINS, render),
                probes=build(dest/(NAME+'-Probe'), PROBES, render))


def evaluate():
    from training.commanders_check import active_defense, paired
    report = assemble()
    files = verify(OUT/(NAME+'.zip'), CAPTAINS, render)
    logs = verify(OUT/(NAME+'-Probe.zip'), PROBES, render)
    report['check'] = paired(files, logs)
    report['defense'] = {c.name: active_defense(reader) for c, reader in zip(CAPTAINS, files)}
    reference = json.loads((EXP/'opening-v1/commanders-051.json').read_text())
    for key in ('check', 'defense'):
        if json.loads(json.dumps(report[key])) != reference[key]:
            raise ValueError('regular duty changed')
    return report


if __name__ == '__main__':
    from training.series_check import save
    data = evaluate()
    save(REPORT, data)
    print(data['play']['archive_sha256'], data['probes']['archive_sha256'])
