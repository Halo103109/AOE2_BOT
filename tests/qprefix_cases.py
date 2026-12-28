"""Invented Q branches over the public continuity fixture. No replay or simulator."""
from copy import deepcopy
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from continuity.source import Prefix
from qprefix import __main__ as cli
from rolling import snapshot
from tests import test_continuity as toy
from tests.loop_cases import executed
from tests.test_rolling import approved, tiny
from training.loop import archive, branches, comparison, data, games, rewards
from training.loop.protocol import digest, sealed, unseal
from training.open_data import proofs


def sparse(split, slot):
    """One measured start per informative family, 24 train rows in one batch."""
    n = 8 if split == 'train' else 4
    return 'different' if slot < 8*n and slot % 8 == 0 else None


def pattern(split, slot):
    """Reproduce the specified counts with invented menus, never actual recordings."""
    if slot >= 64:
        return 'different' if slot % 8 == 0 else None
    if split == 'train':
        if slot >= 60:
            return None
        if slot >= 42 and slot not in (48, 49, 56, 57):
            return 'same-payment'
        return 'different' if slot < 26 and slot % 8 < 4 else 'equal'
    if slot % 8 >= 6:
        return None
    if slot % 8 == 5:
        return 'unresolved' if slot < 16 else 'same-payment'
    return 'different' if slot < 32 and slot % 8 < 2 else 'equal'


def game(frozen, job, position, cases=pattern):
    summary, ev, stored = toy.toy_game(frozen, job)
    match, seat, split = summary['match'], job['seat'], job['split']
    probes, rows, groups = [], [], []
    for i, t in enumerate(frozen.settings(split)['probes']):
        slot = 2*position+i
        kind = cases(split, slot)
        if kind is None:
            probes.append(dict(requested=t, status='not-reached'))
            continue
        tick = 2*t
        row = deepcopy(ev['decisions'][0])
        row.update(tick=tick, counter=i, id=digest([match, seat, tick, i]))
        row['state']['map'] = [[0]*len(plane) for plane in row['state']['map']]
        if split != 'train' or slot not in (58, 59):
            row['mask'][2:4] = [True, True]
            row['state']['choices'].extend([2, 3])
            options = row['state']['tables']['options']
            for k in (2, 3):
                option = deepcopy(options[1])
                option[1][0] = f'{split}-only-{k}'
                options.append(option)
        rows.append(row)
        start = digest([match, tick, 'fixture'])
        choices = games._alternatives(row, 3, job['seed'])
        arm = {k: row[k] for k in ('tick', 'seat', 'family', 'seed', 'split', 'x', 'state', 'mask',
                                   'expert', 'suggested')}
        group = []
        for action in choices:
            target = 'win' if action == 1 else 'loss'
            if kind == 'equal':
                target = 'draw'
            if kind == 'unresolved' and action == 1:
                target = 'unresolved'
            child = digest([match, tick, [(seat, action)]])
            branch = dict(arm, action=action, parent=match, start=start, match=child, continuation=match,
                          source='sim-branch', decision=digest([child, seat, tick, i]), stop=tick+30,
                          order_digest=digest(['orders', action]), final=digest([child, 'end']),
                          target=target, score=rewards.terminal(target))
            branch['execution'] = executed(branch, paid='same' if kind == 'same-payment' else None)
            group.append(branch)
        groups.append(group)
        probes.append(dict(requested=t, status='branched', choices=choices, start=start, trigger='clock',
                           tick=tick, tape_frames=i+1, execution=branches.execution_group(group, tick),
                           attempts=digest([branches.attempt_record(r) for r in group]),
                           comparison=comparison.compare(group)))
    if not rows:
        return summary, ev, stored
    stop = rows[-1]['tick']+6
    ticks = [0, *(r['tick'] for r in rows), stop]
    tape = [dict(ticks=b-a, frame=digest([job, a]), forced={},
                 decisions=digest([r for r in rows if r['tick'] == a])) for a, b in zip(ticks, ticks[1:])]
    ev.update(snapshot=sealed(dict(ev['snapshot']['body'], tape=tape)), decisions=rows,
              probes=probes, branches=groups)
    for task in ('value', 'clone'):
        batch, audit = stored[task][0]
        audit.update(stop=stop, receipt=ev['snapshot']['sha256'], count=len(rows))
        batch[:] = [dict({k: row[k] for k in data.BASE}, target='unresolved', id=row['id']) for row in rows]
        if task == 'clone':
            for r in batch:
                r.update(teacher=audit['teacher'], expert=1)
    stored['q'] = groups
    summary.update(seconds=stop/2, probes=probes, recording=digest(stored), evidence=digest(ev))
    return summary, ev, stored


def invoke(*args, stdin=None):
    with io.TextIOWrapper(io.BytesIO()) as out, redirect_stdout(out), redirect_stderr(io.StringIO()) as err, \
            patch('sys.stdin', io.StringIO(json.dumps(stdin))):
        code = cli.main(list(args))
        blob = out.buffer.getvalue()
        if blob:
            return code, unseal(json.loads(blob))
        return code, json.loads(err.getvalue())


class Archives(toy.ToyArchives):
    # Reuse the registered toy control files, adding our own Q games below.
    families = 0
    splits = ('train', 'dev')

    def setUp(self):
        super().setUp()
        self.dest = self.root/'scores'
        self.dest.mkdir()

    def populate(self, split, count, *, first=0, proof=None, cases=pattern, alter=None):
        p = Prefix(self.new, snapshot.ROLES[split], count)
        for pos, job in enumerate(p.jobs[first:], first):
            row, ev, stored = game(p.frozen, job, pos, cases)
            if alter:
                alter(row, ev, stored, pos)
                row.update(recording=digest(stored), evidence=digest(ev))
            folder = self.new/p.root/'games'/row['artifact']
            for name, obj in [('summary', row), ('evidence', ev), ('recording', stored)]:
                archive.write(folder/(name+'.json.gz'), obj)
            role = proofs.FORKS if proof is None or proof(pos) else proofs.PARENT
            obj = proofs.expected(p.frozen.body, p.order, job, row, role, ev)
            archive.write(self.new/'pilot'/proofs.FOLDERS[role]/(digest(job)+'.json.gz'), obj)

    def freeze(self, train=12, dev=8):
        specs = approved(self.new, train=train, dev=dev)
        with tiny(self.dest).open(source=self.new) as store:
            key = digest(snapshot.create(store, self.new, specs))
        return ['--store', str(self.dest), '--snapshot', key]
