"""Check one real export end to end on the reader's side. Reads files only: no game, no fit, no PyTorch.

The folder is what `tools/referee_export.py accept` wrote: `data`, `fixture`, `sealed` and `registry`.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

from training.loop.protocol import digest, encode, require
from training.referee_data import package, registry as studies, schema

from . import contract, study

_watched, _seen = [], []


def _hook(event, args):
    if _watched and event == 'open' and isinstance(args[0], (str, bytes, Path)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).absolute()
        if path.parent in _watched and path.name != package.MANIFEST:
            _seen.append(path.name)


class Watch:
    """Counts every open of a row file below the given packages, whichever library asks."""
    installed = False

    def __init__(self, *folders):
        self.folders = [Path(f).absolute() for f in folders]

    def __enter__(self):
        if not Watch.installed:
            sys.addaudithook(_hook)     # cannot be removed, idle outside a with block
            Watch.installed = True
        _watched[:], _seen[:] = self.folders, []
        self.opened = _seen
        return self

    def __exit__(self, *exc):
        self.opened = list(_seen)
        _watched.clear()


def reseal(source, target, change):
    """A copy whose manifest and rows were edited and then hashed again, as a careless repair would do."""
    m = package._parse((Path(source)/package.MANIFEST).read_bytes())
    rows = {k: list(package.rows(source, k, m['files'][k])) for k in package.FILES}
    change(m, rows)
    target = Path(target)
    target.mkdir(parents=True)
    m['files'] = {k: dict(name=n, **package.store_rows(target/n, rows[k])) for k, n in package.FILES.items()}
    body = {k: v for k, v in m.items() if k != 'package'}
    (target/package.MANIFEST).write_bytes(encode(dict(body, package=digest(body)))+b'\n')
    return target


def as_win(m, rows):
    """Label one clock ending as a conquest and leave its evidence alone."""
    key = next(r['match_id'] for r in rows['labels'] if r['reason'] == 'time_limit')
    for row, result in zip((r for r in rows['labels'] if r['match_id'] == key), ('win', 'loss')):
        row.update(outcome=result, reason='conquest')


def zero_session(m, rows):
    for row in rows['labels']:
        row['evidence']['session'] = '0'*64


def other_end(m, rows):
    for row in rows['labels']:
        row['end_tick'] -= 1


def unknown_column(m, rows):
    m['feature_names'][m['feature_names'].index('stock.food')] = 'collector.status_code'


def unknown_schema(m, rows):
    m['feature_schema'] = 'aoe2.referee.features.v1/'+'0'*64


def wrong_engine(m, rows):
    m['engine']['revision'] = '0'*40


DAMAGE = (('timeout relabelled as a win', as_win, 'contradictory label'),
          ('zeroed session evidence', zero_session, 'another recording'),
          ('moved end tick', other_end, 'another tick'),
          ('unregistered column', unknown_column, 'registered schema'),
          ('unregistered feature schema', unknown_schema, 'unregistered feature schema'),
          ('another engine revision', wrong_engine, 'registered one'))


def run(folder, output):
    """{ok, checks, holds}. A short export must be refused for fitting, and that refusal is a pass."""
    folder, output = Path(folder).resolve(), Path(output).absolute()
    require(not output.exists(), 'the output already exists')
    data, scenes, sealed = (folder/n for n in ('data', 'fixture', 'sealed'))
    checks = []

    def check(name, ok, detail=None):
        checks.append(dict(check=name, ok=bool(ok), **({} if detail is None else dict(detail=detail))))

    def refused(name, message, act):
        try:
            act()
        except ValueError as exc:
            check(name, message in str(exc), str(exc)[:200])
        else:
            check(name, False, 'accepted')
    with Watch(sealed) as watch:
        real = contract.load(data)
        check('real export is readable', len(real) and real.values.shape[1:] == (2, len(schema.FEATURE_NAMES)),
              dict(frames=len(real), coverage={k: v['outcomes'] for k, v in real.coverage['splits'].items()}))
        held = study.Study(data, study.load_plan(), output/'out')
        report = held.describe()
        check('thin real data is held', report['holds'], report['holds'])
        refused('thin real data is not fitted', 'fit held', held.fit)
        refused('scenes are not formal data', 'not accepted here', lambda: contract.manifest(scenes))
        refused('real data is not a fixture', 'not accepted here', lambda: contract.manifest(data, synthetic=True))
        public = contract.load(scenes, synthetic=True)
        check('scenes keep their natural result', (public.target >= 0).any() and (public.target < 0).any())
        for i, (name, change, message) in enumerate(DAMAGE):
            bad = reseal(data, output/f'damaged-{i}', change)
            refused(name+' stops the exporter', message, lambda: package.verify(bad))
            refused(name+' stops the reader', message, lambda: contract.load(bad))
            refused(name+' stops the study', message,
                    lambda: study.Study(bad, study.load_plan(), output/'out').prepare())
        registry = studies.Registry(folder/'registry')
        check('sealed package names its registry', contract.manifest(sealed, synthetic=True).seal == registry.id)
        refused('sealed package is not training data', 'sealed',
                lambda: study.Study(sealed, study.load_plan(), output/'out', synthetic=True))
        refused('sealed package needs a receipt', 'sealed',
                lambda: contract.load(sealed, (contract.SEALED,), synthetic=True, registry=registry))
        refused('sealed package is not verified again', 'stay closed', lambda: package.verify(sealed))
    check('sealed rows were never opened', not watch.opened, watch.opened)
    check('nothing was published for refused data', not (output/'out').exists())
    for path in output.glob('damaged-*'):
        shutil.rmtree(path)
    return dict(ok=all(c['ok'] for c in checks), checks=checks, holds=report['holds'])
