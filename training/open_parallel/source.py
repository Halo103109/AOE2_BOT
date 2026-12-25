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
            path = Path(sheet or sheets.DEFAULT).resolve()
            require(sheets.FOLDER in path.parents, 'only a committed sheet may be used')
            self.sheet = sheets.load(path)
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
        write(stage/'protocol.json.gz', self.frozen)
        write(stage/'pilot/order.json.gz', self.order)

    def row(self, position, stage):
        """One staged game as the producer's report shows it, which also checks its forks."""
        job = self.jobs[position-1]
        if self.watch is None:
            return self.source.pilot._game(stage, self.frozen, position, job)
        return self.source.tool.Watch(self.sheet, self.name, stage)._read(position, job)

    def check_game(self, position, stage):
        """Accept only the complete recording of exactly this job, or its failure record. Returns its row."""
        archive, digest, job = self.source.archive, self.source.digest, self.jobs[position-1]
        root = stage/'reference'/job['split']
        require(digest(archive.read(root/'schedule.json.gz')) == digest(self.schedule(job['split'])),
                'staged under another schedule')
        key = digest(dict(pool=self.frozen['pool'], job=job, options=self.options(job['split'])))
        require([p.name for p in (root/'games').iterdir()] == [key], 'staged files of another game')
        s, failed = self.source.pilot._state(stage, self.frozen, job)
        require(s is None or not failed, 'a game and its failure at once')
        if s is None:
            require(failed, 'neither a game nor a failure')
            return self.row(position, stage)
        folder = root/'games'/key
        require(sorted(p.name for p in folder.iterdir()) == ['evidence.json.gz', 'recording.json.gz', 'summary.json.gz'],
                'a recording has exactly three files')
        archive.read(folder/'recording.json.gz', s['recording'])
        _, evidence = self.source.proof.evidence(root, self.run.study.pool(), s)
        starts = [p for p in evidence['probes'] if p['status'] == 'branched']
        require(digest(evidence['probes']) == digest(s['probes']) and len(starts) == len(evidence['branches'])
                and evidence['snapshot']['body']['branch'] == s['match'], 'the evidence of another game')
        asked = self.options(job['split'])['probes'] if job['split'] != 'calibration' else []
        require(sorted(p['requested'] for p in s['probes'] if p['requested'] is not None) == sorted(asked),
                'a planned probe is missing')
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
