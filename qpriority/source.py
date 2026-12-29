"""Only a separately accepted target prefix can supply starts. No rolling dev reads."""
from __future__ import annotations

from copy import deepcopy

from continuity.source import Prefix, equal
from qprefix import evidence, plan
from training.loop import branches, games, identity, integrity, splits
from training.loop.protocol import digest, fingerprint, require
from training.open_data import sheet

from . import selection


def check_group(point, rows, choices, salt):
    """Bind every native arm, including refused arms, before comparing it."""
    equal([r['action'] for r in rows], choices, 'planned actions')
    for r in rows:
        equal({k: r[k] for k in ('parent', 'start', 'family', 'seed', 'tick', 'seat')},
              {k: point[k] for k in ('parent', 'start', 'family', 'seed', 'tick', 'seat')}, 'start identity')
        require(r['source'] == 'sim-branch' and r['split'] == 'train' and r['continuation'] == point['parent']
                and digest(selection.visible(r)) == point['visible']
                and r['decision'] == digest([r['match'], r['seat'], r['tick'], point['counter']]),
                'other source, split, continuation, observation or decision')
        evidence._execution(r)
        e = r['execution']
        require((e['line_paid'] == e['paid']) == (e['line_paid_digest'] == e['paid_digest']),
                'inconsistent paid production trace')
    _, (report,) = branches.paired_labels(rows)
    audit = branches.intervention_audit(rows, report)
    require(branches.audit_gap(audit, split='train', salt=salt) is None, 'invalid train audit')
    return audit


class Train(Prefix):
    def __init__(self, home, families, accepted):
        require(fingerprint(accepted), 'independent target acceptance required')
        super().__init__(home, 'target', families)
        s = plan.frozen()
        self.sheet_id = digest(s)
        require(any(digest(p) == digest(self.frozen.plan) for _, mode, p in sheet.variants(s)
                    if mode == sheet.FULL) and not self.settings['screen_probe'], 'need v2 full clock probes')
        equal(self.jobs, self.frozen.jobs('train')[:families*plan.PARENTS], 'train schedule')
        self.parents, self.points, self.groups = [], [], {}
        self.salt, self.accepted = self.frozen.salt, accepted
        self.claims, self.endings = [], {}
        self.review(accepted)
        self.consistent([])

    def game(self, job):
        require(job['family'] == games.family(job['seed']) and job['split'] ==
                splits.partition(job['family'], self.salt) == 'train', 'foreign opening')
        record, summary, ev, stored = super().game(job, full=True)
        body = ev['snapshot']['body']
        require(identity.match(identity.header(body)) == record['match'], 'other parent version')
        position = len(self.parents)+1
        self.parents.append(dict(position=position, parent=record['match'], family=job['family'],
                                 probes=[p['status'] for p in ev['probes']]))
        self.claims.extend(integrity.ending_claims([], {record['match']: summary}, 'train', self.salt))
        self.endings[record['hash']] = (stored['value'][0][1]['stop'], summary['ending'])
        mine = {r['tick']: r for r in ev['decisions'] if r['seat'] == job['seat']}
        for probe, rows in zip(integrity.branched(summary), stored['q'], strict=True):
            r = mine[probe['tick']]
            description = selection.describe(r, job['seed'], self.settings['alternatives'])
            point = dict(position=position, parent=record['match'], family=job['family'], seed=job['seed'],
                         start=probe['start'], frames=probe['tape_frames'], counter=r['counter'],
                         tick=r['tick'], seat=r['seat'], **description)
            require(point['start'] not in self.groups and probe['trigger'] == 'clock', 'duplicate or non-clock start')
            check_group(point, rows, point['fixed'], self.salt)
            self.points.append(point)
            self.groups[point['start']] = rows
        return record, summary, ev, stored

    def consistent(self, extra):
        endings = self.endings.copy()
        rows = [r for group in self.groups.values() for r in group] + extra
        branches.consistent(self.claims + rows)
        for r in rows:
            fact = (r['stop'], r['execution']['ending'])
            require(endings.setdefault(r['final'], fact) == fact, 'inconsistent recording stop or cause')

    def proposal(self, limits, *, batch=None):
        allocation = selection.allocate(self.points, limits)
        return deepcopy(dict(schema='ab.qpriority.plan.v2', protocol=selection.protocol(self.sheet_id), batch=batch,
                             accepted=self.accepted, binding=self.binding, budget=limits, parents=self.parents,
                             starts=self.points, allocation=allocation,
                             status='PLAN_ONLY' if allocation['selected'] else 'BLOCKED', **selection.FLAGS))

    def document(self, point):
        record = self.records[point['position']-1]
        require(record['match'] == point['parent'], 'different parent')
        return self.read(self.root/'games'/record['artifact']/'evidence.json.gz', record['evidence'])
