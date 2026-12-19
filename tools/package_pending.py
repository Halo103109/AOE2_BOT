"""Create a reproducible candidate after the frozen queue experiment. Do not install it."""
from hashlib import sha256
import json

from tools.package_roster import NAME as BASE, OUT, edition, read
from tools.pending import roster
from tools.relay import render
from training.marshal_eval import SEAT
from training.pending_eval import FOLDER, POLICY, REPORT, decide
from training.series_check import save

NAME = 'AOE2_BOT-Commanders-055'
PACKING = FOLDER/'package-055.json'


def selected():
    data = json.loads(REPORT.read_text())
    decision = decide(data['groups'])
    if (decision['gates'] != data['gates'] or decision['chosen'] != data['chosen']
            or sha256(POLICY.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != data['policy_sha256']):
        raise ValueError('selection does not match the frozen evaluation')
    return data['chosen']


def assemble(dest=OUT):
    mode = selected()
    items = roster(mode)
    data = json.loads(REPORT.read_text())
    if sha256(render(items[0][SEAT]).encode()).hexdigest() != data['per_sha256'][mode]:
        raise ValueError('tested script does not match compiler output')
    package = edition(dest, '0.5.5', NAME, items, BASE, ('AB-Saladin.per', 'AB-SaladinLog.per'))
    package.update(selection=mode, policy_sha256=data['policy_sha256'])
    return package


def readers(dest=OUT):
    return read(dest, NAME, roster(selected()))


if __name__ == '__main__':
    report = assemble()
    readers()
    save(PACKING, report)
    print(report['selection'], report['play']['archive_sha256'], report['probes']['archive_sha256'])
