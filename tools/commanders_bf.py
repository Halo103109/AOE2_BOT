"""Build the validated economy revision of the three static commanders."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from tools.export_per import AI, build
from tools.generals import CAPTAINS, PROBES, render
from tools.opening_plan import Plan
from tools.per_vm import Reader
from training.muster_eval import evaluate
from training.opening_check import FOLDER

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'build'
PACKAGE = 'AOE2_BOT-Commanders-051'


def script(captain):
    return render(captain, Plan('BF'), emergency=True)


def inputs():
    per = sha256(script(CAPTAINS[0]).encode()).hexdigest()
    hashes = {}
    for name in ('muster', 'farms'):
        path = FOLDER/(name+'.json')
        data = json.loads(path.read_text())
        test = evaluate(data['results'])
        if not test['passed'] or test['gates'] != data['gates']:
            raise ValueError('mobilization regression')
        for row in data['results']:
            if not row['cli'] or row['warnings'] or row['late'] or row['debt'] or row['missing']:
                raise ValueError('invalid order')
            if row['code']=='BF' and row['script'] != per:
                raise ValueError('tested PER differs from package')
        hashes[name] = sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    path = ROOT/'experiments/waves-v1/results.json'
    waves = json.loads(path.read_text())
    if (not waves['approved'] or not waves['decision']['pass_defense']
            or waves['decision']['selected'] != 'lines' or not waves['ffa']['passed']):
        raise ValueError('no approved emergency production policy')
    hashes['waves'] = sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return hashes


def assemble(dest=OUT):
    return dict(release='0.5.1', evidence=inputs(), play=build(dest/PACKAGE, CAPTAINS, script),
                probes=build(dest/(PACKAGE+'-Probe'), PROBES, script))


def verify(archive, items, producer=script):
    with ZipFile(archive) as z:
        if z.testzip() or len(z.namelist()) != 2*len(items):
            raise ValueError('incomplete archive')
        result = []
        for c in items:
            body = z.read((AI/(c.name+'.per')).as_posix())
            if (z.read((AI/(c.name+'.ai')).as_posix()) != b'' or
                    body != producer(c).replace('\n', '\r\n').encode('ascii')):
                raise ValueError('unexpected files')
            result.append(Reader(body.decode('ascii')))
    return result


if __name__ == '__main__':
    print(json.dumps(assemble(), indent=2))
