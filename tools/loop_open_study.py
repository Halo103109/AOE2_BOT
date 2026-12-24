"""Open data preparation of one committed sheet: diagnostic cells first, then the formal reference study.

    python -m tools.loop_open_study preview [--output NEW_FILE]
    python -m tools.loop_open_study freeze  --engine DIR --profile DIR --data-root DIR [--part formal]
    python -m tools.loop_open_study collect --part PART --engine DIR --profile DIR --data-root DIR
                                            [--split S] [--upto N] [--max-games N] [--max-minutes M] [--retry-failed]
    python -m tools.loop_open_study replay  --part PART ... [--branches]
    python -m tools.loop_open_study status  --data-root DIR
    python -m tools.loop_open_study quality --data-root DIR [--collection DIR] [--output NEW_FILE]
    python -m tools.loop_open_study fit     --heads clone value ... --collection DIR

PART is the name of a diagnostic cell or `formal`. Every command takes --sheet, by default
experiments/learning/open-study-v1.json. preview, status and quality need no simulator and play nothing.

The sheet fixes all openings, opponents, time limits, probes and rules before the first game. Cells
are collected strictly in its order. One stops as soon as its missing games could no longer let it
pass. The formal study can be frozen only after the rules selected its cell, and freezing also plans
the referee's own sealed openings without recording or opening any.

Games are real and slow. Run them on Dot. A stopped call resumes with the same command. Two processes
may collect the formal study at once only with different --split.

quality judges every head by itself. fit repeats that judgement and starts only heads that pass. A
diagnostic cell never fits. training.loop and every other command ask the same rules before they play or
fit the formal study (training/open_data/gate.py), so none of them leads around this one.

Cells that an earlier registered revision recorded are read and judged here, with the proofs it made. They
are continued with that revision only. All cells of a sheet belong to one producer.

No command here opens a test, qualification or sealed game.
"""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import time

from training.loop import archive
from training.loop.__main__ import data_root, emit
from training.loop.experiment import Experiment
from training.loop.protocol import digest, load, require, save
from training.open_data import admission, decision, gate, proofs, sheet as sheets
from training.referee_data import tasks


def _sibling(name):
    # AOE2_sim has its own tools package. Load this repository's file by its path.
    spec = spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot = _sibling('loop_reference_pilot')
FORMAL = 'formal'
SEALED = 'sealed-schedule.json'
REGISTRATION = 'ab.loop.open-registration.v2'


# --- what the sheet fixes ---

def preview(sheet):
    """Every study this sheet can lead to, with upper bounds. The formal study has the same openings in each variant."""
    cells = {c['name']: sheets.scale(sheets.cell(sheet, c['name'])) for c in sheet['matrix']['cells']}
    formal = [dict(cell=name, mode=mode, **sheets.scale(plan)) for name, mode, plan in sheets.variants(sheet)]
    f = sheet['formal']
    return dict(status='preview', sheet=digest(sheet), opponents=sheet['common']['known'], rules=sheet['matrix']['rules'],
                cells=cells, formal=formal, sealed_families=f['sealed_families'], fork_proof_families=f['fork_proof_families'],
                bounds=dict(matrix_parents=sum(c['max_parents'] for c in cells.values()),
                            matrix_forks=sum(c['max_forks'] for c in cells.values()),
                            formal_parents=max(v['max_parents'] for v in formal),
                            formal_forks=max(v['max_forks'] for v in formal)))


def schedule(sheet):
    """One line per planned game, for reading before anything is frozen."""
    plans = {c['name']: sheets.cell(sheet, c['name']) for c in sheet['matrix']['cells']}
    plans[FORMAL] = sheets.formal(sheet, sheet['matrix']['cells'][0]['name'], sheets.FULL)
    return {name: [dict(position=i, **{k: j[k] for k in ('split', 'seed', 'opponent', 'reverse', 'seat')})
                   for i, j in enumerate(sheets.jobs(plan), 1)] for name, plan in plans.items()}


# --- what is on disk ---

def _base(root):
    return data_root(root)/'training'/pilot.reference.ROOT


def _home(base, plan):
    """The folder of exactly this plan, or None."""
    found = []
    for path in sorted(base.glob(plan['name']+'-*/protocol.json.gz')):
        frozen = archive.read(path)
        if frozen['plan'] == plan:
            require(path.parent.name == f'{plan["name"]}-{digest(frozen)[:16]}', 'folder of another study')
            found.append(path.parent)
    require(len(found) < 2, f'{plan["name"]} was frozen on two builds, use another data root')
    return found[0] if found else None


def _producer(home):
    """(who recorded this study, its code). Every study read here has its frozen order beside it."""
    frozen, order = archive.read(home/'protocol.json.gz'), pilot._frozen_order(home)
    require({k: v for k, v in order.items() if k != 'code'} == pilot._order(frozen, pilot._jobs(frozen)),
            'frozen for other games')
    return proofs.producer(frozen, order), order['code']


def _cells(sheet, base):
    return {c['name']: _home(base, sheets.cell(sheet, c['name'])) for c in sheet['matrix']['cells']}


def diagnosed(sheet, base):
    """The code of all frozen cells of the sheet, or None. Cells of two producers are no one diagnosis."""
    found = [(name, *_producer(home)) for name, home in _cells(sheet, base).items() if home]
    for name, who, _ in found:
        require(who, f'{name} was recorded by a producer that is not registered here')
    require(len({digest(code) for *_, code in found}) < 2, 'the cells were frozen by two producers')
    return found[0][2] if found else None


def _own(sheet, base):
    """Only the producer that froze the cells may freeze or play any of them."""
    for name, home in _cells(sheet, base).items():
        who = 'current' if home is None else _producer(home)[0]
        require(who == 'current', f'{name} was frozen by revision {who}, continue the cells with that checkout')


class Watch:
    """The rows of one cell, each finished game read once."""
    def __init__(self, sheet, name, home):
        self.home, self.frozen = home, archive.read(home/'protocol.json.gz')
        self.jobs, self.kept = pilot._jobs(self.frozen), {}
        self.rules = sheet['matrix']['rules']
        self.probes = len(self.frozen['plan']['settings']['probes'])

    def rows(self):
        for i, job in enumerate(self.jobs, 1):
            if self.kept.get(i, {}).get('state') != 'played':
                self.kept[i] = self._read(i, job)
        return [self.kept[i] for i in range(1, len(self.jobs)+1)]

    def _read(self, i, job):
        row = pilot._game(self.home, self.frozen, i, job)
        if row['state'] != 'played':
            return row
        source = row['source']
        evidence = archive.read(self.home/'reference'/job['split']/'games'/source['artifact']/'evidence.json.gz',
                                source['evidence'])
        return dict(row, trajectory=tasks.trajectory(evidence['snapshot']['body']))

    def verdict(self):
        return decision.verdict(self.rows(), self.rules, self.probes)


def verdicts(sheet, base):
    out = {}
    diagnosed(sheet, base)
    for c in sheet['matrix']['cells']:
        home = _home(base, sheets.cell(sheet, c['name']))
        played = home is not None and any((home/'reference').glob('*/games/*/summary.json.gz'))
        require(home is None or not pilot._later(home), 'a later stage touched this diagnostic cell')
        out[c['name']] = Watch(sheet, c['name'], home).verdict() if played else None
    return out


def status(sheet, base):
    found = verdicts(sheet, base)
    step = decision.decide(sheet, found)
    home = _formal(sheet, base, step)[1] if step['status'] == 'selected' else None
    return dict(step, cells=found, formal=home and str(home))


def _formal(sheet, base, step):
    """(plan, folder or None) of the one formal study that the diagnosis selected."""
    require(step['status'] == 'selected', f'the diagnosis selected no formal study yet: {step["status"]}')
    plan = sheets.formal(sheet, step['cell'], step['mode'])
    return plan, _home(base, plan)


def decided(sheet, base):
    """The one next step by the rules, from the files of all cells."""
    names = [c['name'] for c in sheet['matrix']['cells']]
    return gate.once(('decided', digest(sheet), str(base)), [p for n in names for p in sorted(base.glob(n+'-*'))],
                     lambda: decision.decide(sheet, verdicts(sheet, base)))


# --- freeze, collect, replay ---

def _experiment(plan, args, base):
    pilot.reference.use_engine(args.engine)
    return Experiment(pilot.reference.build(plan, args.profile), base, progress=emit)


def freeze_formal(sheet, run, step):
    """Fix the study, its order and the referee's sealed openings. Records and opens no game."""
    from training.referee_data import collection
    # Written first: without it neither this nor any other command may freeze the study.
    selected = gate.selection(sheet, run.study.id, step, diagnosed(sheet, run.base))
    archive.write(run.home/'open'/gate.SELECTION, selected)
    out = pilot.freeze(run)
    path = run.home/'open'/SEALED
    if path.exists():
        collection.check_sealed_schedule(load(path), collection.Frozen.open(run.home))
    else:
        save(path, collection.plan_sealed(run.home, sheet['formal']['sealed_families']))
    archive.write(run.home/'open'/gate.REGISTRATION, dict(
        schema=REGISTRATION, sheet=digest(sheet), study=run.study.id, cell=step['cell'], mode=step['mode'],
        decision=step, selection=digest(selected), sealed=digest(load(path))))
    return dict(out, sealed_schedule=str(path))


def freeze(sheet, args, base):
    if args.part == FORMAL:
        step = decided(sheet, base)
        plan, home = _formal(sheet, base, step)
        run = _experiment(plan, args, base)
        require(home in (None, run.home), f'{home} holds this study from another producer, use another data root')
        return freeze_formal(sheet, run, step)
    names = [c['name'] for c in sheet['matrix']['cells']]
    require(args.part is None or args.part in names, 'no such part of this sheet')
    _own(sheet, base)
    # Reserves openings only. Which cell may play is decided later, by the rules.
    return dict(status='frozen', cells=[pilot.freeze(_experiment(sheets.cell(sheet, n), args, base))
                                        for n in names if args.part in (None, n)])


class Budget:
    """Ends a call before the next new game. A running game is never cut."""
    def __init__(self, games=None, minutes=None, also=None):
        require(games is None or games > 0, 'invalid game budget')
        require(minutes is None or minutes > 0, 'invalid time budget')
        self.games, self.also, self.started, self.why = games, also, 0, None
        self.until = None if minutes is None else time.monotonic()+60*minutes

    def __call__(self):
        if self.games is not None and self.started >= self.games:
            self.why = 'max-games'
        elif self.until is not None and time.monotonic() >= self.until:
            self.why = 'max-minutes'
        elif self.also is not None and self.also():
            self.why = 'cell-decided'
        self.started += self.why is None
        return self.why is not None


def _run(sheet, args, base):
    """(experiment, watch or None) of a frozen part, rebuilt from its inputs and compared before any write."""
    if args.part == FORMAL:
        plan, home = _formal(sheet, base, decided(sheet, base))
        watch = None
    else:
        plan = sheets.cell(sheet, args.part)
        home = _home(base, plan)
        _own(sheet, base)
        watch = home and Watch(sheet, args.part, home)
    require(home is not None, 'freeze this part first')
    if args.part == FORMAL:
        registered(sheet, home)
    return pilot.reference.prepare(home, 'train', plan=plan, engine=args.engine, profile=args.profile,
                                   progress=emit), watch


def _scope(run, args):
    count = sum(args.split in (None, j['split']) for j in pilot._jobs(run.study.frozen))
    return dict(upto=count if args.upto is None else args.upto, split=args.split, brief=True)


def collect(sheet, args, base):
    if args.part != FORMAL:
        step = decided(sheet, base)
        require(step['next'] == args.part, f'the rules do not allow this cell now, next: {step["next"] or step["status"]}')
    run, watch = _run(sheet, args, base)
    budget = Budget(args.max_games, args.max_minutes, watch and (lambda: decision.finished(watch.verdict())))
    done = pilot.collect(run, retry=args.retry_failed, stop=budget, **_scope(run, args))
    return dict(done, started=budget.started, stopped=budget.why, verdict=watch and watch.verdict())


def replay(sheet, args, base):
    run, watch = _run(sheet, args, base)
    budget = Budget(args.max_games, args.max_minutes)
    done = pilot.replay(run, branches=args.branches, stop=budget, **_scope(run, args))
    # A row read before its proof existed says so. Read the finished rows once more.
    return dict(done, started=budget.started, stopped=budget.why,
                verdict=watch and Watch(sheet, args.part, watch.home).verdict())


# --- what each head may do ---

def registered(sheet, home):
    """The registration written before the first formal game, still true for the files beside it."""
    record = archive.read(home/'open'/gate.REGISTRATION)
    frozen = archive.read(home/'protocol.json.gz')
    require(record['schema'] == REGISTRATION and record['sheet'] == digest(sheet) and record['study'] == digest(frozen)
            and frozen['plan'] == sheets.formal(sheet, record['cell'], record['mode'])
            and record['selection'] == digest(archive.read(home/'open'/gate.SELECTION))
            and record['sealed'] == digest(load(home/'open'/SEALED)), 'the registration describes another study')
    require(_producer(home)[0] == 'current', 'formal data of another producer, it is never joined with this one')
    return record


def _referee(home, folder):
    """Why the referee's own formal fit may not start. Its thresholds are those of its own plan."""
    if folder is None:
        return ['no-collection-proof']
    from training.referee_value import study as referee
    run = referee.Study(folder/'package', referee.load_plan(), folder.parent/'unused', collection=folder, sources=home)
    why = list(run.describe()['formal']['reasons'])
    plan = run.collection['sealed_schedule']
    if plan is None or digest(plan) != digest(load(home/'open'/SEALED)):
        why.append('other-sealed-schedule')
    return why


def _reports(home, folder):
    """Everything a verdict needs, read from the study and the collection. A later stage changes none of it."""
    from training.referee_data import joint
    roots = [home/'protocol.json.gz', *(home/'reference'/s for s in pilot.SPLITS), home/'pilot',
             home/'open'/gate.REGISTRATION, home/'open'/SEALED, *([folder] if folder else [])]
    return gate.once(('reports', str(home), str(folder)), roots, lambda: (
        pilot.report(home), joint.report(home, folder), pilot.support.report(home), _referee(home, folder)))


def quality(sheet, base, folder=None):
    """The report before any formal fit: counts, reasons and one verdict per head. Starts nothing."""
    step = decided(sheet, base)
    plan, home = _formal(sheet, base, step)
    require(home is not None, 'the formal study is not frozen')
    folder = folder and Path(folder).resolve()
    record = registered(sheet, home)
    collected, shared, support, referee = _reports(home, folder)
    verdict = admission.judge(sheet, plan=plan, registration=record, decision=step, collected=collected, joint=shared,
                              support=support, referee=referee)
    return dict(status='COMPLETE' if len(verdict['admitted']) == len(admission.HEADS) else 'INCOMPLETE', home=str(home),
                admission=verdict, partitions=shared['partitions'], seats=collected['splits'],
                repeats=collected['repeats'], problems=shared['problems'], rejected_proofs=[
                    dict(position=g['position'], split=g['split'], **g['rejected_proofs'])
                    for g in collected['games'] if g.get('rejected_proofs')], limits={
                    k: h['limits'] for k, h in support['heads'].items()})


def fit(sheet, args, base):
    """Start the asked policy, value and Q fits, if every one of them is admitted now."""
    found = quality(sheet, base, args.collection)
    admission.allow(found['admission'], args.heads)
    run, _ = _run(sheet, argparse.Namespace(part=FORMAL, engine=args.engine, profile=args.profile), base)
    record = gate.admitted(found['admission'], args.heads, args.collection and Path(args.collection).resolve())
    archive.write(run.home/'open'/f'admission-{digest(record)[:16]}.json.gz', record)
    return dict(status='fitted', heads=run.fit_heads(tasks=tuple(args.heads), parallel=args.parallel_heads))


def arguments(argv):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_open_study', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('preview', 'freeze', 'collect', 'replay', 'status', 'quality', 'fit'):
        sub = stages.add_parser(name)
        sub.add_argument('--sheet', type=Path, default=sheets.DEFAULT)
        if name != 'preview':
            sub.add_argument('--data-root', type=Path)
        if name in ('freeze', 'collect', 'replay', 'fit'):
            sub.add_argument('--engine', type=Path, required=True)
            sub.add_argument('--profile', type=Path, required=True)
        if name in ('freeze', 'collect', 'replay'):
            sub.add_argument('--part', required=name != 'freeze', help='a cell of the sheet, or formal')
        if name in ('collect', 'replay'):
            sub.add_argument('--split', choices=pilot.SPLITS)
            sub.add_argument('--upto', type=int, help='only the first N games of the frozen order, or of --split')
            sub.add_argument('--max-games', type=int, help='start at most N new games in this call')
            sub.add_argument('--max-minutes', type=float, help='start no new game after this time')
        if name == 'collect':
            sub.add_argument('--retry-failed', action='store_true')
        if name == 'replay':
            sub.add_argument('--branches', action='store_true', help='also play every Q fork again')
        if name in ('preview', 'quality'):
            sub.add_argument('--output', type=Path, help='new file: every planned game, or the whole report')
        if name in ('quality', 'fit'):
            sub.add_argument('--collection', type=Path, help='the referee data collected from this study')
        if name == 'fit':
            sub.add_argument('--heads', nargs='+', required=True, choices=admission.SEATS)
            sub.add_argument('--parallel-heads', type=int, default=1)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    sheet = sheets.load(args.sheet)
    require(args.stage in ('preview', 'status') or sheets.FOLDER in Path(args.sheet).resolve().parents,
            'only a committed sheet may be used')
    if args.stage == 'preview':
        if args.output is not None:
            require(not args.output.exists(), 'the output already exists')
            args.output.write_text(json.dumps(schedule(sheet), indent=1), encoding='utf8')
        print(json.dumps(preview(sheet), indent=2))
        return 0
    base = _base(args.data_root)
    if args.stage == 'status':
        print(json.dumps(status(sheet, base), indent=2))
        return 0
    if args.stage == 'quality':
        require(args.output is None or not args.output.exists(), 'the output already exists')
        found = quality(sheet, base, args.collection)
        if args.output is not None:
            save(args.output, found)
        print(json.dumps(found, indent=2, sort_keys=True))
        return 0 if found['status'] == 'COMPLETE' else 3
    emit(dict(freeze=freeze, collect=collect, replay=replay, fit=fit)[args.stage](sheet, args, base))
    return 0


if __name__ == '__main__':
    sys.exit(main())
