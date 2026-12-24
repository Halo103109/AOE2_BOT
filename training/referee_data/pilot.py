"""A small public study, recorded for real and collected with interruptions. Run it on Dot only.

record() runs inside the isolated worker and steps the simulator through the study's own reference
stage: recorded games, value, imitation and Q data. run() then collects the same parent games for the
referee. Four-minute games end on the clock, so this proves the path and supplies no supervision.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import shutil

from training.loop.protocol import require

from . import batches, collection, package, replay

FAMILIES = 2
BATCH = 5


def plan():
    from training.loop import study
    p = study.load_plan()
    p.update(name='referee-pilot', salt='referee-pilot-v1', first_seed=9400)
    p['cases'] = [dict(name='open-duel', lineup=['@', '?'], game=dict(
        teams=[1, 2], terrain='open', interval=3, hz=2, limit_s=240))]
    p['settings'].update(economy_s=120, probes=[60], alternatives=3)
    p['gate'].update(min_families=FAMILIES, draws=100)
    p['families'] = dict.fromkeys(p['families'], FAMILIES)
    p['policy'].update(updates=1, families_per_update=FAMILIES, dev_per_update=1)
    p['learner'].update(min_families=FAMILIES, device='cpu', width=8)
    return p


def record(folder, build):
    """Play the open reference partitions, stopping once after the first training opening."""
    from training.loop.experiment import Experiment
    from training.loop.study import Study
    frozen = Study(plan())
    require(frozen.engine == build, 'the study runs on another build')
    seen = []
    run = Experiment(frozen, folder/'rl-loop', progress=seen.append)
    first = len(run.preview()['games'])
    run.reference()
    return dict(home=str(run.home), first=first, played=sum(not r['cached'] for r in seen),
                resumed=sum(r['cached'] for r in seen))


def _tree(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file()}


def run(engine, output, *, timeout=7200):
    """Record, stop, continue, compare. PASSED only if every check held."""
    engine, output = Path(engine).absolute(), Path(output).absolute()
    require(not output.exists() and not replay.bridge._under(output, engine), 'need a new folder outside the engine')
    output.mkdir(parents=True)
    checks = []

    def check(name, ok, detail=None):
        checks.append(dict(check=name, ok=bool(ok), **({} if detail is None else dict(detail=detail))))

    def refused(name, reason, act):
        try:
            act()
        except (replay.Refused, ValueError) as exc:
            check(name, reason in str(exc), str(exc)[:300])
        else:
            check(name, False, 'accepted')
    made = replay.isolated(engine, dict(task='pilot', folder=str(output)), timeout=timeout)
    home, cache = Path(made['home']), output/'cache'
    check('recording continued after a stop', made['resumed'] == made['first'] > 0, made)
    before = _tree(home.parent)
    sealed = collection.plan_sealed(home, FAMILIES)
    check('sealed schedule has known controllers only', not set(sealed['controllers']) & set(
        sealed['diagnostic']['controllers']), sealed['controllers'])
    options = dict(engine=engine, cache=cache, batch=BATCH, timeout=timeout, sealed_schedule=sealed)
    # The first batch passes the tiny limit. The next one must not start.
    refused('collection stops at its limit', 'cache_limit_reached',
            lambda: collection.collect(home, output/'collected', max_cache_bytes=1, **options))
    check('a stop publishes nothing', not (output/'collected').exists())
    kept = collection.audit(home, cache=batches.Cache(cache))
    done = sum(c['states']['verified'] for c in kept['counts'].values())
    check('finished games survive the stop', done == BATCH, done)
    report = collection.collect(home, output/'collected', **options)
    planned = sum(c['inside'] for c in report['counts'].values())
    check('only the rest was replayed', (report['budget']['reused'], report['budget']['replayed'])
          == (BATCH, planned-BATCH), report['budget'])
    check('every planned game is there', report['complete'], report['holds'])
    ledger = collection.confirm(output/'collected')
    whole = replay.export(engine, collection.request(home, ledger), output/'whole', base=home, timeout=timeout)
    check('one-piece export works', whole['status'] == 'EXPORTED', whole)
    if whole['status'] == 'EXPORTED':
        check('batches and one piece have the same bytes', all(
            (output/'whole'/n).read_bytes() == (output/'collected'/'package'/n).read_bytes()
            for n in (package.MANIFEST, *package.FILES.values())))
    again = collection.collect(home, output/'again', **options)
    check('a repeat replays nothing', again['budget']['replayed'] == 0 and again['summary'] == report['summary'])
    check('the recorded study is unchanged', _tree(home.parent) == before)
    # The same rows in the study's own data: the parent game serves both and neither changes it.
    check('policy, value and Q data exist for the same games', all(
        ledger['heads'][k]['counts']['train'] is not None for k in ('value', 'clone', 'q')),
        {k: v['holds'] for k, v in ledger['heads'].items()})
    copy = output/'damaged'/home.name
    shutil.copytree(home, copy)
    lost = next(r for r in ledger['rows'] if r['state'] == 'verified')
    shutil.rmtree(copy/'reference'/lost['split']/'games'/lost['key'])
    refused('a deleted game stops the collection', 'missing-games/'+lost['split'],
            lambda: collection.collect(copy, output/'incomplete', **options))
    return dict(status='PASSED' if all(c['ok'] for c in checks) else 'FAILED', checks=checks, report=report)
