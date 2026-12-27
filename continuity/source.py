"""Read an explicitly selected, whole-family prefix of a registered open reference.

A digest is an integrity check. The authority to use a prefix comes separately
from Dot's retained acceptance digest. There is no discovery of data roots.
"""
from __future__ import annotations

import json
from pathlib import Path

from training import loop
from training.loop import (actions, data, identity, observation, pool, representation,
                           rewards, shards)
from training.loop.protocol import digest, fingerprint, require, unseal
from training.open_data import decision, gate, migration, proofs, sheet
from training.open_parallel import safeio
from training.open_parallel.initialization import Inputs
from training.referee_data import collection, schema, seats, tasks
from tools import loop_open_study as formal, loop_reference_pilot as pilot

ROLES = {'history': ('v2', 'train'), 'target': ('v4', 'train'),
         'evaluate': ('v4', 'dev'), 'calibrate': ('v4', 'calibration')}
HEADS = ('clone', 'value')


def interface():
    return dict(version=identity.VERSION, action_schema=actions.ACTIONS_ID,
                observation=observation.SCHEMA, structured=representation.SCHEMA_ID)


def equal(actual, expected, field):
    require(digest(actual) == digest(expected), f'incompatible {field}')


def check_game(frozen, job, summary, evidence, stored, settings):
    """Reconcile the complete parent, including the inputs we will *not* learn from."""
    for field, expected in dict(job=job, pool=frozen.pool, engine=frozen.engine, source='sim',
                                diagnostics={}, evidence=digest(evidence), recording=digest(stored)).items():
        equal(summary[field], expected, 'summary.'+field)
    body = unseal(evidence['snapshot'])
    for field, value in interface().items():
        equal(body[field], value, 'snapshot.'+field)
    # Independent shadow replays retain the source job (including its salt).
    # The formal reader accepts only the exact jobs of its own checked order.
    wanted = tasks.expected(job, entries=frozen.entries, engine=frozen.engine, salt=job['salt'],
                            rules=frozen.rules, book=frozen.book, stock=frozen.stock, period=settings['period'])
    tasks.check(body, wanted)
    require(body['branch'] == summary['match'] and body['session'] == summary['hash']
            and fingerprint(body['memory']) and body['tape'], 'snapshot.branch/session/memory/tape')
    equal(body['execution'], digest([evidence['execution'], evidence['jobs']]), 'snapshot.execution')
    for r in evidence['decisions']:
        equal(r['id'], digest([summary['match'], r['seat'], r['tick'], r['counter']]), 'decisions.id')
        # Neither registered profile has extra menu actions.
        require(len(r['mask']) == len(actions.ACTIONS), 'decisions.mask width')
        data._features(r)
        data._legal(r, 'action')
    seats.check(stored, evidence, summary, job, settings)
    return body


def _protocol(frozen, version):
    p, body = frozen.plan, frozen.body
    require(frozen.version == version and 'purpose' not in p, 'formal version/purpose required')
    require(frozen.engine == schema.PROFILES[version].build, 'unregistered engine')
    equal(body['sensors'], representation.inventory(), 'sensors')
    equal(body['reward'], rewards.REWARD, 'reward')
    require(body['incumbent'] is None and body['profile']['source'] == 'explicit'
            and digest(body['rules']) == frozen.rules
            and dict(rules=frozen.rules, book=frozen.book) == p['profile'], 'profile.rules/book')
    # Study constructs its public controllers and reference this way. Never
    # instantiate a Pool on a foreign simulator or trust a caller's reference.
    entries = pool.builtin()
    for name in ('base', 'rule'):
        entries[name]['controller'].update({k: p['settings'][k] for k in ('scope', 'tactics', 'reserve', 'siege')})
    equal(frozen.entries, entries, 'entries')
    equal(frozen.pool, digest(dict(entries=entries, engine=frozen.engine, receipts={})), 'pool')
    subject = pool.Pool.policy_id(frozen, p['teach'])
    opponents = [pool.Pool.policy_id(frozen, n) for n in p['known']]
    equal(body['reference'], digest(dict(engine=frozen.engine, cases=p['cases'], authority=p['settings'],
                                         subject=subject, opponents=opponents, seats={}, profile=body['profile'])),
          'reference')


def _selection(s, record):
    step = record['decision']
    require(step['status'] == 'selected' and step['cell'] == record['cell']
            and step['mode'] == record['mode'], 'registration.decision')
    found = {c['name']: None for c in s['matrix']['cells']}
    for name, verdict in step['path']:
        if isinstance(verdict, dict):
            require(set(verdict.values()) <= {decision.PASS, decision.FAIL, decision.OPEN}, 'decision.path')
            found[name] = {k: dict(status=v) for k, v in verdict.items()}
    equal(decision.decide(s, found), step, 'registration.decision.path')


class Prefix:
    """Only the four roles above exist. No filenames are taken from an artifact."""
    def __init__(self, home, role, families):
        require(role in ROLES, 'unknown use of an open partition')
        self.home, self.role = Path(home).absolute(), role
        self.inputs = Inputs(loop)
        version, self.split = ROLES[role]
        old = role == 'history'
        s = sheet.load(sheet.DEFAULT if old else migration.TARGET)
        equal(digest(s), migration.SOURCE_ID if old else migration.TARGET_ID, 'sheet')
        require(type(families) is int and 0 < families <= s['formal']['families'][self.split],
                'whole families outside registered partition')
        raw = self.read('protocol.json.gz')
        require('purpose' not in raw['plan'], 'PILOT/diagnostic cannot enter continuity')
        record = self.read('open/'+gate.REGISTRATION)
        equal(record['schema'], 'ab.loop.open-registration.v1' if old else formal.REGISTRATION,
              'registration.schema')
        equal(record['sheet'], digest(s), 'registration.sheet')
        equal(raw['plan'], sheet.formal(s, record['cell'], record['mode']), 'formal plan')
        _selection(s, record)
        f = self.frozen = collection.Frozen(raw)
        _protocol(f, version)
        require(self.home.name == f.name and record['study'] == f.id, 'registration.study/folder')
        jobs = sheet.jobs(f.plan)
        self.order = self.read('pilot/order.json.gz')
        equal(self.order, dict(pilot._order(raw, jobs), code=schema.PROFILES[version].sources), 'order/code')
        equal(proofs.producer(raw, self.order), migration.LEGACY if old else 'current', 'producer')
        # This is the PUBLIC reservation list, never a sealed game or package.
        path = self.inputs.pin(self.home/'open'/formal.SEALED, single=True)
        schedule = unseal(json.loads(safeio.read(path, self.inputs.stamp(path))), record['sealed'])
        collection.check_sealed_schedule(schedule, f)
        require(len(schedule['seeds']) == s['formal']['sealed_families'], 'referee reservation count')
        groups = migration.allocation(s)
        if not old:
            equal(schedule['seeds'], groups[f.plan['name']]['referee'], 'referee reservations')
            selection = self.read('open/'+gate.SELECTION, record['selection'])
            equal(selection, gate.selection(s, f.id, record['decision'], self.order['code']), 'selection')
            marker = self.read(self.home.parent/migration.MARKER, digest(record['migration']))
            equal(marker['producer']['sources'], migration.producer_sources(), 'migration.producer.sources')
            migration.check_record(marker, f.plan, f.id, f.engine)
            self.previous = marker['previous']['studies']
        groups[f.plan['name']]['referee'] = schedule['seeds']
        self.reserved = migration.seeds(groups)
        self.jobs = [j for j in jobs if j['split'] == self.split]
        self.settings = f.settings(self.split)
        self.root = Path('reference')/self.split
        spec = self.read(self.root/'schedule.json.gz')
        equal(spec, dict(pool=f.pool, entries=f.entries, engine=f.engine,
                         settings=self.settings, jobs=self.jobs), 'schedule')
        selected = f.openings[self.split][:families]
        self.jobs = [j for j in self.jobs if j['seed'] in selected]
        self.binding = dict(version=f.version, study=f.id, code=self.order['code'], order=digest(self.order),
                            registration=digest(record), sealed=record['sealed'])
        self.origin = dict(self.binding, schema='ab.continuity.prefix.v1', role=role, split=self.split,
                           sheet=digest(s), simulator=f.plan['engine'], reference=raw['reference'],
                           producer=migration.LEGACY if old else marker['producer']['revision'],
                           engine=f.engine, salt=f.salt, interface=interface(), profile=f.plan['profile'],
                           learner=f.plan['learner'], schedule=digest(spec), families=selected,
                           allocation=digest(groups), adapter=pool._tree(Path(__file__).parent))
        self.records = []

    def read(self, path, expected=None):
        return self.inputs.archive(self.inputs.pin(self.home/path, single=True), expected)

    def game(self, job, *, full=False):
        f = self.frozen
        key = digest(dict(pool=f.pool, job=job, options=self.settings))
        folder = self.root/'games'/key
        summary = self.read(folder/'summary.json.gz')
        equal(summary['artifact'], key, 'summary.artifact')
        evidence = self.read(folder/'evidence.json.gz', summary['evidence'])
        stored = self.read(folder/'recording.json.gz', summary['recording'])
        body = check_game(f, job, summary, evidence, stored, self.settings)
        verified = {}
        for role, name in proofs.FOLDERS.items():
            try:
                actual = self.read(f'pilot/{name}/{digest(job)}.json.gz')
            except FileNotFoundError:
                continue
            expected = proofs.expected(f.body, self.order, job, summary, role, evidence)
            equal(actual, expected, 'replay.'+role)
            verified[role] = digest(actual)
        require(verified, f'missing replay proof for {digest(job)}')
        if full and evidence['branches']:
            require(proofs.FORKS in verified, 'missing replay.forks')
        row = dict(job=digest(job), split=job['split'], family=job['family'], seed=job['seed'], artifact=key,
                   summary=digest(summary), snapshot=evidence['snapshot']['sha256'],
                   trajectory=tasks.trajectory(body), proofs=verified,
                   **{k: summary[k] for k in ('match', 'hash', 'recording', 'evidence')})
        return row, summary, evidence, stored

    def review(self, accepted=None):
        self.records = []
        rows = [self.game(j)[0] for j in self.jobs]
        for field in ('job', 'match', 'hash', 'trajectory', 'recording'):
            require(len(set(r[field] for r in rows)) == len(rows), 'duplicate '+field)
        self.inputs.check()
        manifest = dict(self.origin, parents=rows)
        if accepted is not None:
            equal(digest(manifest), accepted, self.role+' acceptance digest')
            self.records = rows
        return manifest

    def dataset(self, head):
        require(self.records and head in HEADS and (self.split != 'calibration' or head == 'value'),
                'unapproved prefix or unsupported head/split')
        return Stream(self, head)


class Stream(shards.DiskData):
    """Reassemble one checked game at a time. No dataset writes inside either study."""
    def __init__(self, prefix, head):
        self.prefix = prefix
        self.fields = dict(task=head, reference=prefix.origin['reference'], engine=prefix.frozen.engine,
                           salt=prefix.frozen.salt, split=prefix.split, behavior=None)
        chunks = []
        for row in prefix.records:
            ds = self._load(row)
            stats = data.validate(ds, for_fit=prefix.split == 'train')
            chunks.append(dict(row, key=digest(ds), source='sim', stats=stats, groups=1, audits=ds['audits']))
        index = dict(self.fields, schema=shards.SCHEMA, chunks=chunks, untriggered=[],
                     origin=prefix.origin, results=digest(prefix.records))
        super().__init__(prefix.home, index)

    def _load(self, row):
        stored = self.prefix.read(self.prefix.root/'games'/row['artifact']/'recording.json.gz', row['recording'])
        return data.dataset(episodes=stored[self.fields['task']], **self.fields)

    def shard(self, desc):
        ds = self._load(desc)
        equal(digest(ds), desc['key'], 'shard')
        return ds
