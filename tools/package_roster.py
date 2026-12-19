"""Build both six-personality archives, checking that the three existing scripts are identical."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from tools.commanders_bf import OUT, build, verify
from tools.package_relay import NAME as PREVIOUS, evidence
from tools.relay import render
from tools.roster import LOGGERS, PLAY
from training.campaign import EXP
from training.series_check import save

NAME = 'AOE2_BOT-Commanders-053'
FOLDER = EXP/'commanders-v1'
PACKING = FOLDER/'package-053.json'
SHELF = EXP.parent/'candidates'


def bundles(dest=OUT, name=NAME):
    return tuple(Path(dest)/(name+tag+'.zip') for tag in ('', '-Probe'))


def assemble(dest=OUT):
    report = dict(version='0.5.3', evidence=evidence())
    for key, items, target, previous in zip(('play', 'probes'), (PLAY, LOGGERS),
                                            bundles(dest), bundles(SHELF, PREVIOUS)):
        names = [item.name.lower() for item in items]
        if len(set(names)) != len(names):
            raise ValueError('ambiguous entry')
        report[key] = build(target.with_suffix(''), items, render)
        with ZipFile(previous) as old, ZipFile(target) as current:
            for k in old.namelist():
                if old.read(k) != current.read(k):
                    raise ValueError('changed existing script '+k)
        report[key]['previous_sha256'] = sha256(previous.read_bytes()).hexdigest()
    return report


def read(dest=OUT):
    return tuple(verify(path, items, render) for path, items in zip(bundles(dest), (PLAY, LOGGERS)))


if __name__ == '__main__':
    data = assemble()
    read()
    save(PACKING, data)
    for role in ('play', 'probes'):
        print(role, data[role]['archive_sha256'])
