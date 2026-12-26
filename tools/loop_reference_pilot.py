"""Collect one small frozen reference pilot for pi, V and Q, a few games at a time.

    python -m tools.loop_reference_pilot preview --plan FILE --engine DIR --profile DIR
    python -m tools.loop_reference_pilot freeze  --plan FILE --engine DIR --profile DIR --data-root DIR
    python -m tools.loop_reference_pilot collect --plan FILE --engine DIR --profile DIR --data-root DIR --upto 4
    python -m tools.loop_reference_pilot replay  --plan FILE --engine DIR --profile DIR --data-root DIR [--branches]
    python -m tools.loop_reference_pilot report  STUDY

The whole schedule is frozen before the first game. --upto N means the first N games of that
order, so repeating a command resumes it and no game can be chosen by its result. Games go into
the ordinary reference archive under the ordinary keys. A partition gets its results and
datasets only when every one of its games exists.

A failed game keeps its record and its place in the denominator. It is tried again only with
--retry-failed. replay plays recorded games again from their own tape and compares every step, the
ending, both accounts and the seat rows, with --branches also every Q fork. report needs no
simulator and changes nothing.

A proof counts only if it says exactly what the archive of its game says, for a parent game or for its
forks. A parent proof in the folder of the fork proofs is no fork proof, and is named in the report.

A plan with this purpose cannot fit, qualify or open a test, whatever the report says.

tools/loop_open_study.py collects its diagnostic cells and its formal study through these same
functions. Besides pilots they accept only a formal plan that a committed open study sheet composes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from training.loop import archive, games, proof
from training.loop.__main__ import data_root, emit
from training.loop.branches import attempt_record
from training.loop.experiment import Experiment
from training.loop.pool import build_id
from training.loop.protocol import NATURAL, digest, recorded, require
from training.loop.study import PILOT
from training.open_data import migration, proofs, sheet as sheets


def _sibling(name):
    # AOE2_sim has its own tools package. Load this repository's file by its path.
    spec = spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference, support = _sibling('loop_reference'), _sibling('loop_support')
SPLITS = reference.SPLITS
SCHEMA = 'ab.loop.reference-pilot.v1'
# Folders that only a later stage writes. A pilot must never have one.
LATER = ('reference/test', 'heads', 'policy', 'qualification', 'validation', 'imitation.json.gz')


def _jobs(frozen):
    """The frozen order: whole openings of train, then dev, then calibration. Needs no engine."""
    p = frozen['plan']
    return [j for split in SPLITS for j in games.schedule(
        p['cases'], frozen['openings'][split], [p['teach']], p['known'],
        salt=p['salt'], split=split, stage='reference')]


def _order(frozen, jobs):
    return dict(schema=SCHEMA, study=digest(frozen), jobs=[digest(j) for j in jobs])


def _pilot(frozen):
    """A pilot, or the formal study of a committed sheet, which has no purpose field."""
    plan = frozen['plan']
    require(plan.get('purpose') == PILOT or sheets.owner(plan), 'not a reference pilot plan')
    return frozen


def preview(study):
    """What a freeze would fix. Writes and plays nothing."""
    frozen, facts = _pilot(study.frozen), study.describe()
    jobs = _jobs(frozen)
    require(jobs == [j for s in SPLITS for j in study.reference_jobs(s)], 'schedule differs from the study')
    probes = len(facts['intervention_probes'])+facts['screen_probe']
    forked = sum(j['split'] != 'calibration' for j in jobs)
    return dict(schema=SCHEMA, status='preview', study=study.id, order=digest(_order(frozen, jobs)),
                plan=digest(frozen['plan']), simulator=facts['simulator'], profile=facts['profile'], code=build_id(),
                games=len(jobs), by_split=dict(Counter(j['split'] for j in jobs)),
                openings={s: frozen['openings'][s] for s in SPLITS},
                opponents={n: study.pool().policy_id(n) for n in frozen['plan']['known']},
                max_forks=forked*probes*frozen['plan']['settings']['alternatives'],
                sealed={k: len(v) for k, v in frozen['openings'].items() if k not in SPLITS},
                first=[dict(seed=j['seed'], opponent=j['opponent'], reverse=j['reverse'], job=digest(j))
                       for j in jobs[:4]])


def freeze(run):
    """Fix the study, its openings, the order and the code before any game."""
    frozen = _pilot(run.study.frozen)
    run.freeze()
    order = dict(_order(frozen, _jobs(frozen)), code=build_id())
    migration.recheck(run)
    archive.write(run.home/'pilot'/'order.json.gz', order)
    return dict(preview(run.study), status='frozen', home=str(run.home))


def _claim(run):
    """The exact frozen schedule on the exact frozen code, or an error."""
    frozen = _pilot(run.study.frozen)
    run._permit('reference')        # before any game, also for a replay
    jobs = _jobs(frozen)
    path = run.home/'pilot'/'order.json.gz'
    require(path.is_file(), 'freeze this pilot first')
    require(archive.read(path) == dict(_order(frozen, jobs), code=build_id()), 'frozen for other code or games')
    return jobs


def _settings(root):
    return archive.read(root/'schedule.json.gz')


def _folder(root, spec, job):
    return root/'games'/digest(dict(pool=spec['pool'], job=job, options=spec['settings']))


def _state(home, frozen, job):
    """(summary or None, failure records) of one scheduled game."""
    root = home/'reference'/job['split']
    if not (root/'schedule.json.gz').is_file():
        return None, []
    spec = _settings(root)
    require(spec['pool'] == frozen['pool'] and spec['engine'] == frozen['engine']
            and spec['jobs'] == [j for j in _jobs(frozen) if j['split'] == job['split']],
            'archive of another schedule')
    folder = _folder(root, spec, job)
    failed = [archive.read(p) for p in sorted(folder.glob('failed-*.json.gz'))]
    require(all(f['job'] == job for f in failed), 'failure of another game')
    if not (folder/'summary.json.gz').is_file():
        return None, failed
    s = archive.read(folder/'summary.json.gz')
    require(s['job'] == job and s['pool'] == frozen['pool'] and s['engine'] == frozen['engine']
            and s['artifact'] == folder.name, 'summary of another game')
    for role, seat in (('subject', job['seat']), ('opponent', job['against'])):
        require(s[role]['target'] == recorded(s, seat), 'label without its terminal cause')
    return s, failed


def _later(home):
    return [name for name in LATER if (home/name).exists()]


def _part(jobs, upto, split):
    """The first games of the frozen order, or of one partition in that order."""
    jobs = [j for j in jobs if split is None or j['split'] == split]
    require(type(upto) is int and 0 < upto <= len(jobs), f'--upto takes 1 to {len(jobs)}')
    return jobs[:upto]


def collect(run, upto, *, retry=False, split=None, stop=None, brief=False):
    """Play the missing games among the first upto. Finish every partition that became complete.

    stop is asked before each new game and may end the call there. brief returns counts only and does
    not read finished partitions again, which matters for hundreds of games.
    """
    jobs, frozen = _claim(run), run.study.frozen
    require(not _later(run.home), 'a later stage already used this study')
    for job in _part(jobs, upto, split):
        done, failed = _state(run.home, frozen, job)
        if done or failed and not retry:
            continue
        if stop is not None and stop():
            break
        migration.recheck(run)
        try:
            run._reference_games(job['split'], select=[digest(job)])
        except Exception as e:
            # archive wrote the failure record. Anything it did not record stops the run.
            if len(_state(run.home, frozen, job)[1]) == 0:
                raise
            emit(dict(stage='failed', job=digest(job), error=type(e).__name__, reason=str(e)[:512]))
    for name in SPLITS if split is None else [split]:
        if brief and (run.home/'reference'/name/'counts.json.gz').is_file():
            continue
        if all(_state(run.home, frozen, j)[0] for j in jobs if j['split'] == name):
            run._reference(name)
    return progress(run.home, frozen) if brief else report(run.home)


def progress(home, frozen):
    """How far each partition is. Opens summaries only."""
    out, order = {}, _frozen_order(home)
    for split in SPLITS:
        states = [_state(home, frozen, j) for j in _jobs(frozen) if j['split'] == split]
        played = [s for s, _ in states if s]
        out[split] = dict(scheduled=len(states), played=len(played), failed=sum(not s and bool(f) for s, f in states),
                          unresolved=sum(s['ending'] not in NATURAL for s, _ in states if s),
                          finished=(home/'reference'/split/'counts.json.gz').is_file(),
                          # Without the evidence, which `report` compares as well.
                          **{folder: sum(proofs.problem(home, frozen, order, s['job'], s, role) is None for s in played)
                             for role, folder in proofs.FOLDERS.items()})
    return dict(study=digest(frozen), home=str(home), splits=out)


def replay(run, upto, *, branches=False, split=None, stop=None, brief=False):
    """Prove recorded games by playing their tape again. A difference raises, and so does a file that is no proof."""
    jobs, frozen, pool = _claim(run), run.study.frozen, run.study.pool()
    order, role = _frozen_order(run.home), proofs.FORKS if branches else proofs.PARENT
    for job in _part(jobs, upto, split):
        s, _ = _state(run.home, frozen, job)
        if s is None:
            continue
        path = run.home/'pilot'/proofs.FOLDERS[role]/f'{digest(job)}.json.gz'
        why = proofs.problem(run.home, frozen, order, job, s, role, lambda s=s: _evidence(run.home, s))
        require(why in (None, 'missing'), f'{path} is no proof of this game: {why}. Look at it and move it away first')
        if why is None:
            continue
        if stop is not None and stop():
            break
        migration.recheck(run)
        found = proof.prove(run.home/'reference'/job['split'], pool, s, branches=branches,
                            options=proof.planned_options(run, job['split']))
        wanted = proofs.expected(frozen, order, job, s, role, _evidence(run.home, s))
        other = proofs.differs(wanted, found, whole=False)
        require(not other, f'the replay and the archive disagree: {", ".join(other)}')
        migration.recheck(run)
        archive.write(path, wanted)
        emit(dict(stage='replayed', job=digest(job), **{k: found[k] for k in ('ending', 'probes', 'forks')}))
    return progress(run.home, frozen) if brief else report(run.home)


def _forks(folder, summary):
    """Every probe of one game: why it gave no comparison, or what its arms paid for and how they ended."""
    groups = {}
    if summary['job']['split'] != 'calibration':
        inputs = archive.read(folder/'recording.json.gz', summary['recording'])
        groups = {g[0]['start']: g for g in inputs['q']}
    out = []
    for p in summary['probes']:
        row = dict(requested=p['requested'], status=p['status'])
        if p['status'] == 'branched':
            verdict, group = p['comparison'], groups[p['start']]
            require(digest([attempt_record(r) for r in group]) == p['attempts'], 'recorded forks differ')
            kept = [r for r in group if r['action'] in verdict['actions']]
            row.update(tick=p['tick'], status=verdict['status'], refused=verdict['refused'],
                       arms=[dict(action=r['action'], target=r['target'], ending=r['execution']['ending'],
                                  paid=r['execution']['charged'], rejected=r['execution']['rejected'],
                                  compared=r in kept) for r in group],
                       contrast=len({r['target'] for r in kept}) > 1)
        out.append(row)
    return out


def _why_no_q(rows):
    """Reasons over all probes. Nothing here is a label."""
    out = Counter()
    for r in rows:
        if r['status'] == 'refused':
            out.update('refused/'+reason for reason in set(r['refused'].values()))
        else:
            out[r['status']] += 1
    return dict(sorted(out.items()))


def _frozen_order(home):
    path = home/'pilot'/'order.json.gz'
    require(path.is_file(), 'no frozen order beside this study')
    return archive.read(path)


def _evidence(home, summary):
    return archive.read(home/'reference'/summary['job']['split']/'games'/summary['artifact']/'evidence.json.gz',
                        summary['evidence'])


def _replayed(home, frozen, job, summary):
    """{role: None for a valid proof, 'missing', or why the file there proves nothing}."""
    @lru_cache(maxsize=1)
    def evidence():
        return _evidence(home, summary)
    order = _frozen_order(home)
    return {role: proofs.problem(home, frozen, order, job, summary, role, evidence) for role in proofs.FOLDERS}


def _game(home, frozen, position, job):
    s, failed = _state(home, frozen, job)
    row = dict(position=position, job=digest(job), **{k: job[k] for k in (
        'split', 'family', 'seed', 'opponent', 'reverse', 'seat')},
        state='played' if s else 'failed' if failed else 'pending',
        failures=[dict(error=f['error'], reason=f['reason']) for f in failed])
    if s is None:
        return row
    root, proved = home/'reference'/job['split'], _replayed(home, frozen, job, s)
    sides = {role: {k: s[role][k] for k in ('target', 'military', 'losses', 'workers', 'income', 'issued', 'paid',
                                            'completed', 'refused')} for role in ('subject', 'opponent')}
    return dict(row, sides=sides, natural=s['ending'] in NATURAL, status=s['status'], ending=s['ending'], seconds=s['seconds'],
                probes=_forks(_folder(root, _settings(root), job), s),
                traces={role: {k: s[role][k] for k in ('accepted_trace', 'paid_trace')}
                        for role in ('subject', 'opponent')},
                # Enough to find, check and replay this very game later, for any other head.
                source=dict({k: s[k] for k in ('match', 'hash', 'evidence', 'recording', 'artifact', 'source')},
                            summary=digest(s)),
                replayed=proved[proofs.PARENT] is None, forks_replayed=proved[proofs.FORKS] is None,
                rejected_proofs={k: v for k, v in proved.items() if v not in (None, 'missing')})


def _repeats(played):
    """Games that add no independent evidence. They stay in every denominator."""
    def same(key):
        groups = defaultdict(list)
        for g in played:
            groups[key(g)].append(g['position'])
        return [v for v in groups.values() if len(v) > 1]
    pairs = defaultdict(dict)
    for g in played:
        pairs[g['split'], g['seed'], g['reverse'], g['seat']][g['opponent']] = g['traces']['opponent']['paid_trace']
    full = [p for p in pairs.values() if len(p) > 1]
    return dict(same_session=same(lambda g: g['source']['hash']),
                same_subject_orders=same(lambda g: g['traces']['subject']['accepted_trace']),
                same_subject_payments=same(lambda g: g['traces']['subject']['paid_trace']),
                matched_openings=len(full),
                opponents_paid_alike=sum(len(set(p.values())) < len(p) for p in full))


def _tally(rows):
    played = [g for g in rows if g['state'] == 'played']
    probes = [p for g in played for p in g['probes']]
    return dict(scheduled=len(rows), **{k: sum(g['state'] == k for g in rows) for k in ('played', 'failed', 'pending')},
                natural=sum(g['natural'] for g in played), unresolved=sum(not g['natural'] for g in played),
                endings=dict(Counter(g['status']+'/'+g['ending'] for g in played)),
                outcomes=dict(Counter(g['sides']['subject']['target'] for g in played)),
                families=len({g['family'] for g in played}),
                natural_families=len({g['family'] for g in played if g['natural']}),
                replayed=sum(g['replayed'] for g in played), forks_replayed=sum(g['forks_replayed'] for g in played),
                q=dict(probes=len(probes), comparable=sum(p['status'] == 'comparable' for p in probes),
                       contrasts=sum(p.get('contrast', False) for p in probes),
                       contrast_families=len({g['family'] for g in played for p in g['probes'] if p.get('contrast')}),
                       families=len({g['family'] for g in played for p in g['probes'] if p['status'] == 'comparable'}),
                       other=_why_no_q([p for p in probes if p['status'] != 'comparable'])))


def report(home):
    """All scheduled games with their real endings and reasons. Reads only train, dev and calibration."""
    home = Path(home)
    frozen = _pilot(archive.read(home/'protocol.json.gz'))
    opened, pilot = _later(home), frozen['plan'].get('purpose') == PILOT
    require(not opened or not pilot, f'a later stage touched this pilot: {", ".join(opened)}')
    jobs = _jobs(frozen)
    order = archive.read(home/'pilot'/'order.json.gz')
    require({k: v for k, v in order.items() if k != 'code'} == _order(frozen, jobs), 'frozen for other games')
    rows = [_game(home, frozen, i, j) for i, j in enumerate(jobs, 1)]
    played = [g for g in rows if g['state'] == 'played']
    parts = {s: _tally([g for g in rows if g['split'] == s]) for s in SPLITS}
    complete = [s for s in SPLITS if parts[s]['played'] == parts[s]['scheduled']]
    heads = support.report(home)
    return dict(schema=SCHEMA, status='complete' if len(complete) == len(SPLITS) else 'partial',
                study=digest(frozen), purpose=frozen['plan'].get('purpose'), order=digest(_order(frozen, jobs)),
                code=order['code'],
                simulator=frozen['plan'].get('engine'), profile=frozen['profile'], reference=frozen['reference'],
                engine=frozen['engine'], pool=frozen['pool'],
                total=_tally(rows), splits=parts, complete=complete, repeats=_repeats(played), games=rows,
                unresolved=[{k: g[k] for k in ('position', 'opponent', 'seconds', 'status', 'ending', 'sides')}
                            for g in played if not g['natural']],
                heads={k: {f: h[f] for f in ('status', 'blocked_by', 'not_advised', 'warnings', 'limits')}
                       for k, h in heads['heads'].items()}, evidence=heads['errors'],
                sealed=dict(openings={k: len(v) for k, v in frozen['openings'].items() if k not in SPLITS},
                            opened='reference/test' in opened), later_stages=opened,
                training_eligible=False, reason='a pilot measures data quality, it never starts a fit' if pilot else
                'this report admits nothing, see the quality command of tools/loop_open_study.py')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_reference_pilot', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('preview', 'freeze', 'collect', 'replay'):
        sub = stages.add_parser(name)
        for option in ('plan', 'engine', 'profile'):
            sub.add_argument('--'+option, type=Path, required=True)
        if name != 'preview':
            sub.add_argument('--data-root', type=Path)
        if name in ('collect', 'replay'):
            sub.add_argument('--upto', type=int, default=4, help='the first N games of the frozen order')
        if name == 'collect':
            sub.add_argument('--retry-failed', action='store_true')
        if name == 'replay':
            sub.add_argument('--branches', action='store_true', help='also play every Q fork again')
    stages.add_parser('report').add_argument('study', type=Path, help='folder with protocol.json.gz')
    args = parser.parse_args(argv)
    if args.stage == 'report':
        emit(report(args.study))
        return
    reference.use_engine(args.engine)
    study = reference.build(args.plan, args.profile)
    if args.stage == 'preview':
        emit(preview(study))
        return
    # One worker. Two processes must not collect the same pilot at the same time.
    run = Experiment(study, data_root(args.data_root)/'training'/reference.ROOT, progress=emit)
    if args.stage == 'freeze':
        emit(freeze(run))
        return
    # Rebuilds the study from its inputs and compares it with the frozen one before any write.
    reference.prepare(run.home, 'train', plan=args.plan, engine=args.engine, profile=args.profile)
    emit(collect(run, args.upto, retry=args.retry_failed) if args.stage == 'collect'
         else replay(run, args.upto, branches=args.branches))


if __name__ == '__main__':
    main()
