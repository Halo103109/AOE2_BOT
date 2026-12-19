"""Build an isolated 0.5.7 control for duplicate alarm responses. No installation."""
from tools.package_pending import selected
from tools.package_roster import OUT, edition, read
from tools.package_sentry import NAME as PRIOR, FOLDER, SOURCE, validate
from tools.pending import roster
from tools.relay import render
from training.series_check import save
import json

NAME = 'AOE2_BOT-Commanders-057'
PACKING = FOLDER/'package-057.json'


def generate(captain):
    return render(captain, sentry=True, once=True)


def assemble(dest=OUT):
    validate(json.loads(SOURCE.read_text()))
    sets = roster(selected())
    revised = tuple(item.name+'.per' for group in sets for item in group)
    return edition(dest, '0.5.7', NAME, sets, PRIOR, revised, producer=generate)


def readers(dest=OUT):
    return read(dest, NAME, roster(selected()), producer=generate)


if __name__ == '__main__':
    report = assemble()
    readers()
    save(PACKING, report)
    print(report['play']['archive_sha256'], report['probes']['archive_sha256'])
