"""Build a queue-aware 0.5.6 only if all preregistered sentry tests passed."""
from hashlib import sha256
import json

from tools.package_pending import NAME as BASE, selected
from tools.package_roster import OUT, edition, read
from tools.pending import roster
from tools.relay import render
from training.sentry_eval import DEF_CASES, FFA_CASES, OUT as FOLDER, PROTOCOL, gates
from training.series_check import save

NAME = 'AOE2_BOT-Commanders-056'
PACKING = FOLDER/'package-056.json'
SOURCE = FOLDER/'results.json'


def generate(captain):
    return render(captain, sentry=True)


def validate(report):
    if (report['pilot'] or report['protocol'] != PROTOCOL or report['per_cell'] != 512
            or report['ffa_n'] != 4096 or set(report['defense']) != set(DEF_CASES)
            or set(report['ffa']) != set(FFA_CASES)
            or any(v['starts'] != 10240 for v in report['defense'].values())
            or any(v['starts'] != 4096 for v in report['ffa'].values())):
        raise ValueError('incomplete formal assessment')
    decision = gates(report['defense'], report['ffa'])
    if not decision['passed'] or decision != report['decision']:
        raise ValueError('failed warning study')


def assemble(dest=OUT):
    validate(json.loads(SOURCE.read_text(encoding='utf8')))
    sets = roster(selected())
    revised = tuple(item.name+'.per' for group in sets for item in group)
    report = edition(dest, '0.5.6', NAME, sets, BASE, revised, producer=generate)
    report['evidence']['sentry'] = sha256(SOURCE.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return report


def readers(dest=OUT):
    return read(dest, NAME, roster(selected()), producer=generate)


if __name__ == '__main__':
    package = assemble()
    readers()
    save(PACKING, package)
    print(package['play']['archive_sha256'], package['probes']['archive_sha256'])
