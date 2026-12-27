"""Freeze precisely the files read by continuity, never a moving directory listing or a cache."""
from __future__ import annotations

from copy import copy
import json
from pathlib import Path

from continuity.source import HEADS, Prefix, equal
from tools import loop_support
from training.loop import branches, comparison, pool
from training.loop.protocol import digest, fingerprint, require
from training.open_data import migration, proofs, sheet
from training.open_parallel import safeio

ROLES = dict(train='target', dev='evaluate', calibration='calibrate')
SCHEMA = 'ab.rolling.snapshot.v1'
# Exact pool._tree(rolling/) at #206 (f75790d4) and #208 (ac410927).
PR206_CODE = 'e3964e94ecf93ccbf6719d0f484cad21f818b68eddd145ad261c47233da286c5'
PR208_CODE = '866807466d1629587436d0060876b2275adfe3042760c896ad7f497e0b3c7320'
LEGACY_CODES = (PR206_CODE, PR208_CODE)


def code():
    return pool._tree(Path(__file__).parent)


class Part(Prefix):
    """Read in the registered order. Keep only small support facts alongside the reviewed rows."""
    def __init__(self, store, home, split, count, files):
        self.store, self.files = store, files
        self.summaries, self.samples, self.overrides, self.forks = [], [], [], []
        super().__init__(home, ROLES[split], count)

    def read(self, path, expected=None):
        self.store.poll()
        # A later snapshot can add a second proof to the private mirror. An earlier
        # snapshot must still read exactly the proof set its reviewer accepted.
        rel = (self.home/path).relative_to(self.home.parent).as_posix()
        if self.files is not None and rel not in self.files:
            raise FileNotFoundError(rel)
        return super().read(path, expected)

    def game(self, job):
        row, summary, evidence, stored = super().game(job)
        self.summaries.append(summary)
        self.samples.append(len(stored['value'][0][0]))
        self.overrides.append(sum(r['expert'] != 0 and sum(r['mask']) > 1
                                  for batch, _ in stored.get('clone', []) for r in batch))
        for group in stored.get('q', []):
            _, (report,) = branches.paired_labels(group)
            self.forks.append(branches.intervention_audit(group, report))
        return row, summary, evidence, stored

    def window(self, first, stop):
        """A new training interval, never a second copy of an old trajectory."""
        require(self.split == 'train' and 0 <= first < stop <= len(self.origin['families']), 'bad interval')
        part = copy(self)
        span = slice(4*first, 4*stop)
        for k in ('jobs', 'records', 'summaries', 'samples', 'overrides'):
            setattr(part, k, getattr(self, k)[span])
        part.origin = dict(self.origin, families=self.origin['families'][first:stop])
        part.forks = []  # never train Q here
        return part

    def facts(self):
        return dict(data=dict(families=len(self.origin['families']), episodes=len(self.records),
                              samples=sum(self.samples), sources=['sim'],
                              unresolved=sum(s['subject']['target'] == 'unresolved' for s in self.summaries)),
                    takeover=dict(overrides=sum(self.overrides),
                                  override_families=len({r['family'] for r, n in zip(self.records, self.overrides)
                                                         if n})),
                    outcomes=loop_support._outcomes(self.summaries))


def independent(parts):
    first = parts['train']
    for part in parts.values():
        equal(part.binding, first.binding, 'holdout registration')
        equal(part.jobs, part.frozen.jobs(part.split)[:len(part.records)], 'frozen order')
        require(len(part.jobs) == len(part.records) == 4*len(part.origin['families']), 'incomplete family')
    for field in ('seed', 'family', 'job', 'match', 'hash', 'trajectory', 'recording', 'snapshot'):
        seen = set()
        for part in parts.values():
            values = {r[field] for r in part.records}
            require(seen.isdisjoint(values), 'partition leakage: '+field)
            seen.update(values)


def reasons(head, parts):
    """Report the same forecast holds and continuity minima without importing torch."""
    plan = parts['train'].frozen.plan
    limits = loop_support._limits(plan, head)
    wanted = loop_support.HEADS[head]
    facts = {s: parts[s].facts() for s in wanted if s in parts}
    blocked, against, warnings = loop_support._judge(head, facts, limits, plan['settings'].get('screen_probe'))
    for split in wanted:
        if split not in facts:
            blocked.append('missing/'+split)
        elif facts[split]['data']['families'] < limits['min_families']:
            blocked.append('too-few-openings/'+split)
    return dict(reasons=sorted(set(blocked+against)), warnings=warnings)


def report(parts):
    heads = {h: reasons(h, parts) for h in HEADS}
    for row in heads.values():
        row['ready'] = not row['reasons']
    # Counts are diagnostic only. Neither a seat proof nor an informative
    # intervention can issue a formal Q or referee admission here.
    s = sheet.load(migration.TARGET)
    q, holds = {}, ['formal-q-admission-required']
    limits = loop_support._limits(parts['train'].frozen.plan, 'q')
    for split, n in s['formal']['fork_proof_families'].items():
        part = parts[split]
        support = branches.q_support(dict(split=split, salt=part.frozen.salt, chunks=[dict(audits=part.forks)]))
        proved = sum(proofs.FORKS in r['proofs'] for r in part.records[:4*n])
        q[split] = dict(support, required_proofs=4*n, proved=proved)
        if proved < 4*n:
            holds.append('unproved-forks/'+split)
        holds.extend(h+'/'+split for h in comparison.holds(support, split, **limits))
    heads['q'] = dict(ready=False, reasons=holds, support=q)
    plan = json.loads((Path(__file__).resolve().parents[1]/'training/referee_value/plan-v2.json').read_bytes())
    minimum = {s: plan['min_families'][s] for s in ROLES}
    holds = ['formal-referee-package-required']
    for split, n in minimum.items():
        if split not in parts or parts[split].facts()['outcomes']['resolved_families'] < n:
            holds.append('too-few-natural-openings/'+split)
    heads['referee'] = dict(ready=False, reasons=holds, minimum=minimum)
    return heads


def _inspect(store, home, specs, *, files=None):
    require(set(specs) in ({'train', 'dev'}, set(ROLES)), 'need train and dev, optionally calibration')
    parts, reviews, inputs, members = {}, {}, {}, {}
    for split, (count, accepted) in specs.items():
        require(fingerprint(accepted), 'independent acceptance digest required')
        part = parts[split] = Part(store, home, split, count, files)
        reviews[split] = part.review(accepted)
        inputs.update(part.inputs.stamps)
        members[split] = sorted(p.relative_to(home.parent).as_posix() for p in part.inputs.stamps)
    independent(parts)
    paths = {}
    for path, stamp in inputs.items():
        store.poll()
        rel = path.relative_to(home.parent)
        desc = safeio.describe(path, stamp)
        paths[rel.as_posix()] = desc
        if files is None:
            store.copy(path, stamp, rel, desc)
    body = dict(schema=SCHEMA, formal_admission=False, rule='first-complete-families-per-split',
                code=code(), study=parts['train'].frozen.id,
                selected=specs, reviews=reviews, files=paths, members=members, heads=report(parts),
                coverage={s: p.facts() for s, p in parts.items()})
    for part in parts.values():
        part.inputs.check()
    return body, parts


def create(store, home, specs):
    """The last write publishes one snapshot. Interrupted copies are inert and reusable."""
    body, _ = _inspect(store, Path(home).absolute(), specs)
    key = digest(body)
    path = store.folder('snapshots')/(key+'.json.gz')
    store.save(path, body)
    return body


def verify(store, key):
    require(fingerprint(key), 'snapshot sha256 required')
    body = store.load(store.root/'snapshots'/(key+'.json.gz'), key)
    require(body['schema'] == SCHEMA and fingerprint(body['study']), 'invalid snapshot identity')
    name = sheet.load(migration.TARGET)['formal']['name']+'-'+body['study'][:16]
    fresh, parts = _inspect(store, store.root/'inputs'/name, body['selected'], files=body['files'])
    if body['code'] in LEGACY_CODES:
        # Rebuild every input and admission decision. Retain the original
        # producer in the binding, never publish new epochs under its name.
        fresh['code'] = body['code']
    equal(fresh, body, 'snapshot reconstruction')
    return body, parts


def check_extension(original, current, head):
    """Both manifests have been verified independently. Only append evidence or families."""
    for split in loop_support.HEADS[head]:
        old, new = (doc['reviews'][split] for doc in (original, current))
        n = len(old['families'])
        equal(dict(new, families=new['families'][:n], parents=old['parents']), old, split+' prefix')
        for prior, row in zip(old['parents'], new['parents'][:4*n], strict=True):
            equal(dict(row, proofs=prior['proofs']), prior, split+' parent')
            require(prior['proofs'].items() <= row['proofs'].items(), 'missing or changed '+split+' proof')
        members = set(current['members'][split])
        for name in original['members'][split]:
            require(name in members, 'missing '+split+' input')
            equal(current['files'][name], original['files'][name], split+' input bytes')
