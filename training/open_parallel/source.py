"""The code that owns a recorded study, and one frozen part of it.

The producer is this checkout, or the clean checkout of a registered earlier revision. All of its
packages come from that one folder. Neither its files nor its modules are changed.
"""
from __future__ import annotations

from argparse import Namespace
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys

OWN = Path(__file__).resolve().parents[2]
# Earlier producers whose unfinished diagnosis may be continued: revision -> digest of its training/loop.
EARLIER = {'52e5426e4158b34be2e2a225127cae9f64ab4703': 'fc0b8b75755b340b6633433c789dffaeb5f1662f281000b81e04c7f0fe521f1d'}
GAME, PARENT, FORKS = 'game', 'parent', 'forks'
KINDS = (GAME, PARENT, FORKS)
FOLDERS = {PARENT: 'replayed', FORKS: 'replayed-forks'}
SCHEDULE = 'schedule.json.gz'
FILES = ('evidence.json.gz', 'recording.json.gz', 'summary.json.gz')     # one recorded game, no more and no less
COPIES = ('protocol.json.gz', 'pilot/order.json.gz')                    # what a stage has beside its results


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _git(root, *args):
    done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def checkout(root):
    """(folder, revision or None, whether tracked files were changed). An earlier producer must be exact."""
    root = Path(root).resolve()
    head = _git(root, 'rev-parse', 'HEAD')
    changed = _git(root, 'status', '--porcelain', '--untracked-files=no')
    if root != OWN:
        require(head in EARLIER, f'{root} is no registered producer checkout, found revision {head}')
        require(changed == '', f'{root} has changed files, use a clean checkout of {head[:8]}')
    return root, head, changed != ''


class Source:
    """The modules of one producer, loaded once per process."""
    def __init__(self, root=OWN):
        self.root, self.revision, self.changed = checkout(root)
        for name, module in list(sys.modules.items()):
            require(name.partition('.')[0] != 'training' or name == 'training' or self._mine(module),
                    f'{name} was already loaded from another checkout')
        # Neither this checkout nor its tools folder may fill a gap in an older producer.
        sys.path[:] = [str(self.root), *(p for p in sys.path
                                         if Path(p or '.').resolve() not in (OWN, OWN/'tools', self.root, self.root/'tools'))]
        if not any(name.startswith('training.') for name in sys.modules):
            sys.modules.pop('training', None)       # a namespace that was looked up on the old path
        self.tool = self._tool()
        self.pilot, self.sheets, self.decision = self.tool.pilot, self.tool.sheets, self.tool.decision
        self.archive, self.digest = self.tool.archive, self.tool.digest
        self.proof, self.pool = (import_module('training.loop.'+n) for n in ('proof', 'pool'))
        self.seats = import_module('training.referee_data.seats')
        # Only the producer after the earlier ones checks proofs as a whole.
        self.proofs = getattr(self.pilot, 'proofs', None)
        for name, module in list(sys.modules.items()):
            require(not name.startswith('training.') or self._mine(module), f'{name} is not from {self.root}')
        self.loop = self.pool._tree(self.root/'training/loop')
        require(self.root == OWN or self.loop == EARLIER[self.revision], 'the producer has other files than its revision')

    def _mine(self, module):
        path = getattr(module, '__file__', None)
        return path is not None and self.root in Path(path).resolve().parents

    def _tool(self):
        spec = spec_from_file_location('loop_open_study', self.root/'tools/loop_open_study.py')
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def base(self, data_root):
        return self.tool._base(data_root)

    def describe(self):
        return dict(root=str(self.root), revision=self.revision, changed=self.changed, loop=self.loop)


def pilot_plan(source, path):
    """A plan without a sheet. A cell has rules about its turn and its end, which a plan file would hide."""
    plan, sheets, digest = json.loads(Path(path).read_bytes()), source.sheets, source.digest
    require(plan.get('purpose') == 'reference-pilot', 'a plan file must be a pilot, name a formal study by its sheet')
    for known in sorted(sheets.FOLDER.glob('open-study-*.json')):
        s = sheets.load(known)
        require(all(digest(plan) != digest(sheets.cell(s, c['name'])) for c in s['matrix']['cells']),
                'this plan is a cell of a sheet, use --part so that its rules apply')
    return plan


class Part:
    """One frozen study: a cell of a committed sheet, its formal study, or a pilot plan without a sheet.

    engine=None gives a view for reports. It can neither play nor check a worker's files.
    """
    def __init__(self, source, base, *, sheet=None, part=None, plan=None, engine=None, profile=None):
        self.source, self.base, self.name = source, Path(base), part
        tool, sheets = source.tool, source.sheets
        self.watch = None
        if plan is not None:
            self.sheet, wanted = None, pilot_plan(source, plan)
        else:
            self.path = Path(sheet or sheets.DEFAULT).resolve()
            require(sheets.FOLDER in self.path.parents, 'only a committed sheet may be used')
            self.sheet = sheets.load(self.path)
            wanted = (tool._formal(self.sheet, self.base, self.step())[0] if part == tool.FORMAL
                      else sheets.cell(self.sheet, part))
        self.home = tool._home(self.base, wanted)
        require(self.home is not None, 'freeze this part first')
        self.run = None
        if engine is None:
            pass
        elif self.sheet is None:
            self.run = source.pilot.reference.prepare(self.home, 'train', plan=wanted, engine=engine, profile=profile)
        else:
            self.run, _ = tool._run(self.sheet, Namespace(part=part, engine=engine, profile=profile), self.base)
        if self.sheet is not None and part != tool.FORMAL:
            self.watch = tool.Watch(self.sheet, part, self.home)
        self.frozen = source.archive.read(self.home/'protocol.json.gz')
        self.order = source.archive.read(self.home/'pilot/order.json.gz')
        self.jobs = source.pilot._jobs(self.frozen)
        self.keys = [source.digest(j) for j in self.jobs]
        require(self.order['jobs'] == self.keys, 'frozen for other games')
        self._plans = {}

    def binding(self):
        return dict(study=self.source.digest(self.frozen), code=self.order['code'])

    # --- the producer's own rules ---

    def step(self):
        tool = self.source.tool
        return (getattr(tool, 'decided', None) or tool._step)(self.sheet, self.base)

    def allow(self):
        """The rules of the sheet still ask for games of this part."""
        if self.watch is not None:
            step = self.step()
            require(step['next'] == self.name, 'the rules do not allow this cell now, next: '
                    f'{step["next"] or step["status"]}')

    def others(self):
        """The other cells of the sheet that hold recorded games. The rules read all of them to name the next cell."""
        names = [c['name'] for c in self.sheet['matrix']['cells']] if self.sheet is not None else []
        homes = {n: self.source.tool._home(self.base, self.source.sheets.cell(self.sheet, n))
                 for n in names if n != self.name}
        return [self.cell(n) for n, home in homes.items()
                if home is not None and any((home/'reference').glob('*/games/*/summary.json.gz'))]

    def cell(self, name, **options):
        """Another cell of this sheet, for reading only. With engine and profile its games can be inspected."""
        return Part(self.source, self.base, sheet=self.path, part=name, **options)

    def claim(self):
        """What the producer asks before every game: the frozen order, its code and the right to play."""
        pilot = self.source.pilot
        require(pilot._claim(self.run) == self.jobs, 'the schedule differs from the frozen order')
        self.run._permit('reference')
        require(not pilot._later(self.home), 'a later stage already used this study')

    def scope(self, upto, split):
        """Positions in the frozen order that this call may work on."""
        count = sum(split in (None, j['split']) for j in self.jobs)
        chosen = self.source.pilot._part(self.jobs, count if upto is None else upto, split)
        where = {k: i for i, k in enumerate(self.keys, 1)}
        return [where[self.source.digest(j)] for j in chosen]

    def verdict(self, staged=None):
        """The judgement of the published games, or as if these staged rows were published too."""
        if self.watch is None:
            return None
        rows = [(staged or {}).get(row['position'], row) for row in self.watch.rows()]
        return self.source.decision.verdict(rows, self.watch.rules, self.watch.probes)

    def finished(self, staged=None):
        """The stop rule. Another finished game can only turn it from no to yes, never back."""
        found = self.verdict(staged)
        return found is not None and self.source.decision.finished(found)

    # --- games ---

    def state(self, position, home=None):
        """'played', 'failed' or None, by the producer's reader."""
        s, failed = self.source.pilot._state(home or self.home, self.frozen, self.jobs[position-1])
        return 'played' if s else 'failed' if failed else None

    def summary(self, position):
        return self.source.pilot._state(self.home, self.frozen, self.jobs[position-1])[0]

    def recorded(self):
        """{position: folder} of the games that the producer calls played. Needs no engine."""
        found = ((i, job, self.summary(i)) for i, job in enumerate(self.jobs, 1))
        return {i: self.home/'reference'/job['split']/'games'/s['artifact'] for i, job, s in found if s}

    def broken(self, recorded=None):
        """Positions that the producer calls played although a file of the game is missing. Needs no engine."""
        recorded = self.recorded() if recorded is None else recorded
        return [i for i, folder in recorded.items() if not all((folder/n).is_file() for n in FILES)]

    def options(self, split):
        """The settings with which the producer itself records this partition."""
        if split not in self._plans:
            self._plans[split] = self.source.proof.planned_options(self.run, split)
        return self._plans[split]

    def schedule(self, split):
        pool = self.run.study.pool()
        return dict(jobs=self.run.study.reference_jobs(split), pool=pool.identity, entries=pool.entries,
                    engine=pool.engine, settings=self.options(split))

    def prepare_stage(self, stage):
        """The two small files by which the producer's readers recognize a study folder."""
        write = self.source.archive.write
        for name, value in zip(COPIES, (self.frozen, self.order)):
            write(stage/name, value)

    def row(self, position, stage):
        """One staged game as the producer's report shows it, which also checks its forks."""
        job = self.jobs[position-1]
        if self.watch is None:
            return self.source.pilot._game(stage, self.frozen, position, job)
        return self.source.tool.Watch(self.sheet, self.name, stage)._read(position, job)

    def folder(self, position):
        """Where this game belongs inside a study, by its frozen job and the producer's own settings."""
        job = self.jobs[position-1]
        key = self.source.digest(dict(pool=self.frozen['pool'], job=job, options=self.options(job['split'])))
        return Path('reference')/job['split']/'games'/key

    def manifest(self, position, stage):
        """The exact result files of this stage: a whole recording, or one failure record. Anything else is refused."""
        folder = self.folder(position)
        there = {p.relative_to(stage).as_posix(): p for p in stage.rglob('*') if p.is_symlink() or not p.is_dir()}
        odd = sorted(k for k, p in there.items() if p.is_symlink() or not p.is_file())
        require(not odd, f'no ordinary files: {", ".join(odd)}')
        failed = [k for k in there if Path(k).parent == folder and Path(k).name.startswith('failed-')]
        names = [Path(k).name for k in failed] if len(failed) == 1 and (folder/FILES[-1]).as_posix() not in there else FILES
        wanted = {(folder.parents[1]/SCHEDULE).as_posix(), *((folder/n).as_posix() for n in names)}
        self._exact(there, wanted | set(COPIES), 'the staged files')
        for name, value in zip(COPIES, (self.frozen, self.order)):
            require(self.source.digest(self.source.archive.read(there[name])) == self.source.digest(value),
                    f'{name} of another study')
        return wanted

    @staticmethod
    def _exact(found, wanted, what):
        missing, more = sorted(set(wanted)-set(found)), sorted(set(found)-set(wanted))
        require(not missing and not more, f'{what} are not exactly those of this job, missing: '
                f'{", ".join(missing) or "none"}, not expected: {", ".join(more) or "none"}')

    def inspect(self, position, home):
        """Prove from the files that this is the frozen game, as far as that is possible without playing it.

        A summary only names its job. Who really played, from which seats, opening, seed, mirror and rules is
        in the sealed recording, so that is compared by the producer's own replay setup with the frozen job.
        Then the producer's own reader compares every seat row and fork with the decisions of that recording.
        """
        archive, digest, proof = self.source.archive, self.source.digest, self.source.proof
        job, folder = self.jobs[position-1], self.folder(position)
        root, options, pool = home/'reference'/job['split'], self.options(job['split']), self.run.study.pool()
        require(digest(archive.read(root/SCHEDULE)) == digest(self.schedule(job['split'])), 'recorded under another schedule')
        s, _ = self.source.pilot._state(home, self.frozen, job)
        require(s is not None and s['artifact'] == folder.name, 'not a recording of this game')
        stored = archive.read(home/folder/'recording.json.gz', s['recording'])
        _, evidence = proof.evidence(root, pool, s)
        proof.reopen(pool, job, options, evidence['snapshot'], s['match'])
        body = evidence['snapshot']['body']
        require(body['branch'] == s['match'] and body['source'] == s['source']
                and not any(f['forced'] for f in body['tape']), 'not the natural game of this job')
        self.source.seats.check(stored, evidence, s, job, options)

    def check_game(self, position, stage, files):
        """Accept only the complete recording of exactly this job, or its failure record. Returns its row.

        files are the names that the worker reported. They must be the names that this job has to leave.
        """
        self._exact(files, self.manifest(position, stage), 'the reported files')
        archive, digest, job = self.source.archive, self.source.digest, self.jobs[position-1]
        s, failed = self.source.pilot._state(stage, self.frozen, job)
        if s is not None:
            self.inspect(position, stage)
            return self.row(position, stage)
        require(digest(archive.read(stage/'reference'/job['split']/SCHEDULE)) == digest(self.schedule(job['split'])),
                'staged under another schedule')
        require(len(failed) == 1 and set(failed[0]) == {'job', 'pool', 'error', 'reason'}
                and failed[0]['pool'] == self.frozen['pool']
                and (self.folder(position)/f'failed-{digest(failed[0])}.json.gz').as_posix() in files,
                'neither a game nor its failure record')
        return self.row(position, stage)

    # --- proofs ---

    def proof_path(self, position, role):
        return Path('pilot')/FOLDERS[role]/f'{self.keys[position-1]}.json.gz'

    def proof(self, position, role):
        """The only proof this recorded game can have in this role, from its archive."""
        job, s = self.jobs[position-1], self.summary(position)
        require(s is not None, 'no recorded game to prove')
        archive, digest = self.source.archive, self.source.digest
        document = archive.read(self.home/'reference'/job['split']/'games'/s['artifact']/'evidence.json.gz', s['evidence'])
        if self.source.proofs is not None:
            return self.source.proofs.expected(self.frozen, self.order, job, s, role, document)
        return dict(summary=digest(s), match=s['match'], snapshot=document['snapshot']['sha256'], ending=s['ending'],
                    frames=len(document['snapshot']['body']['tape']), decisions=len(document['decisions']),
                    probes=len(document['branches']), branches=role == FORKS,
                    forks=sum(map(len, document['branches'])) if role == FORKS else 0)

    def proved(self, position, role, home=None):
        """Whether the proof exists. Any other content of that file is an error, as in the original replay."""
        path = (home or self.home)/self.proof_path(position, role)
        if not path.is_file():
            return False
        require(self.source.digest(self.source.archive.read(path)) == self.source.digest(self.proof(position, role)),
                f'{path} is no proof of this game. Look at it and move it away first')
        return True

    def trusted(self, position):
        """Raise if the producer would take a file for a fork proof of this game that is none."""
        if self.source.proofs is None:
            self.proved(position, FORKS)
