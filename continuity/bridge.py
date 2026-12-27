"""Paired, diagnostic-only replay and optional per-family historical recertification.

Only run_arm and recheck need a simulator. They write no files, start no
Experiment and cannot add jobs, reservations or proofs to either study.
"""
from __future__ import annotations

from copy import copy
from itertools import zip_longest
from pathlib import Path

from training.loop import engines, games, identity, memory, pool, proof, study
from training.loop.protocol import NATURAL, digest, fingerprint, require
from training.open_data import migration, sheet
from training.referee_data import collection, schema, tasks
from tools import loop_reference

from .source import check_game, equal, interface

ARMS = {'old': (schema.PIN_V2, schema.V3), 'new': (schema.PIN_V4, schema.V4)}
CHANNELS = ('specification', 'frames', 'observations', 'menus', 'decisions', 'execution',
            'production', 'probes', 'forks', 'outcome', 'labels', 'recovery')
LIVE = ('charges', 'legal_orders', 'probe_memory')
INDEXED = ('frames', 'decisions', 'execution', 'production', 'probes', 'forks')
# This pair has known behavioral changes, even with the same explicit book.
CHANGE = 'behavior'


def _plans():
    s = sheet.load(migration.TARGET)
    for i, c in enumerate(s['matrix']['cells']):
        p = sheet.cell(s, c['name'])
        p.update(name=f'continuity-201-{i}', first_seed=2481000+i*5000, salt=f'continuity-201-{i}')
        yield p


def plan():
    migration.preflight()
    used = set()
    for s in (sheet.load(), sheet.load(migration.TARGET)):
        used.update(migration.seeds(migration.allocation(s)))
    pairs = []
    for i, p in enumerate(_plans()):
        require(p['purpose'] == study.PILOT and sheet.claim(p) is None, 'bridge must be independent')
        groups = study.assignments(p)
        reserved = migration.seeds({p['name']: groups})
        require(used.isdisjoint(reserved), 'bridge opening leakage')
        used.update(reserved)
        for j in sheet.jobs(p):
            if j['split'] == 'train' and j['seed'] == groups['train'][0]:
                pairs.append(dict(cell=i, probes=p['settings']['probes'], job=j))
    return dict(schema='ab.continuity.bridge.v1', change=CHANGE, training_eligible=False,
                indexed=list(INDEXED), historical_engine=schema.V2.sources,
                adapter=pool._tree(Path(__file__).parent), interface=interface(),
                arms={a: dict(simulator=pin, code=v.sources) for a, (pin, v) in ARMS.items()},
                profile=p['profile'], pairs=pairs, channels=[*CHANNELS, *LIVE],
                scope='observed-pairs-only', require_per_pair=['paid', 'natural', 'forks'])


def _without(mapping, *keys):
    return {k: v for k, v in mapping.items() if k not in keys}


def _ids(rows):
    return {r['id']: [r['seat'], r['tick'], r['counter']] for r in rows}


def _memory(run, match):
    # The lease ID embeds the engine-dependent match. Compare the entire
    # controller memory with just that pointer expressed in common coordinates.
    other = copy(run)
    ids = _ids(run.decisions)
    other.leases = {seat: (digest([match, *ids[key]]), action, rally)
                    for seat, (key, action, rally) in run.leases.items()}
    return memory.fingerprint(other)


def trace(summary, evidence, stored, recovery):
    """Called after seats.check and native replay checks. Normalize pointers only."""
    body = evidence['snapshot']['body']
    rows = evidence['decisions']
    ids = _ids(rows)

    def ref(key):
        return None if key is None else ids[key]

    execution = [dict(r, decision=ref(r['decision']),
                      replaced=[dict(item, by=ref(item['by'])) for item in r['replaced']])
                 for r in evidence['execution']]
    production = [dict(r, decision=ref(r['decision'])) for r in evidence['jobs']]
    forks = [[_without(r, 'match', 'parent', 'continuation', 'decision', 'start') for r in g]
             for g in evidence['branches']]
    # seats.check has reconstructed every label, action, feature, receipt and
    # audit from the parent and checked the fork IDs and attempts independently.
    labels = {head: [[[_without(r, 'match', 'id') for r in batch],
                      _without(audit, 'match', 'continuation', 'receipt')] for batch, audit in batches]
              for head, batches in stored.items() if head != 'q'}
    channels = dict(
        specification=_without(identity.header(body), 'engine'),
        frames=[_without(r, 'decisions') for r in body['tape']],
        observations=[[r[k] for k in ('tick', 'seat', 'x', 'state')] for r in rows],
        menus=[[r[k] for k in ('tick', 'seat', 'mask', 'blocked', 'action')] for r in rows],
        decisions=[_without(r, 'id', 'match') for r in rows], execution=execution,
        production=production, probes=[_without(r, 'start', 'attempts') for r in evidence['probes']],
        forks=forks, outcome=_without(summary, 'engine', 'pool', 'match', 'artifact', 'evidence',
                                      'recording', 'probes'), labels=labels,
        recovery=dict(memory=recovery, session=body['session']))
    # An accepted order alone has no evidentiary value as a payment.
    paid = sum(r['paid'] is not None and r['accepted'] and any(r['cost']) for r in production)
    unknown = any(r['accepted'] and r['paid'] is None for r in production)
    for group in forks:
        for r in group:
            e = r['execution']
            unknown |= not e['complete'] or any('unpriced-order' in turn[3] for turn in e['turns'])
    # Index only the channels that can be matched one row at a time. The
    # index is also the hash input so it cannot disagree with the total.
    index = {k: [digest(r) for r in channels[k]] for k in INDEXED}
    return dict(channels={k: digest(v) for k, v in (channels | index).items()}, index=index,
                coverage=dict(paid=paid, natural=summary['ending'] in NATURAL,
                              forks=sum(map(len, forks)), unknown=unknown))


def _restore(actors, job, options, summary, evidence, stored, common_match):
    """Repeat the entire parent and every sibling. Check native identities before projection."""
    snapshot = evidence['snapshot']
    run, _ = proof.reopen(actors, job, options, snapshot, summary['match'])
    probes = [p for p in evidence['probes'] if p['status'] == 'branched']
    waiting = {p['tape_frames']: (p, g) for p, g in zip(probes, evidence['branches'], strict=True)}
    legal, starts = [], []
    require(len(waiting) == len(probes), 'duplicate restoration point')
    for i, frame in enumerate(snapshot['body']['tape']):
        if i in waiting:
            probe, group = waiting.pop(i)
            proof._fork(run, job['seat'], probe, group)
            starts.append([i, run.session.checksum, _memory(run, common_match)])
        for seat in run.session.active:
            if run.session.tick >= run.next_tick[seat]:
                legal.append(digest(run.preview(seat)))
        run.step(ticks=frame['ticks'])
        equal(run.tape[-1], frame, f'replay.frame[{i}]')
    require(not waiting and run.session.done, 'incomplete restoration')
    equal(run.snapshot(), snapshot, 'replay.snapshot')
    equal(run.decisions, evidence['decisions'], 'replay.decisions')
    for side, seat in [('subject', job['seat']), ('opponent', job['against'])]:
        equal(games._outcomes(run, seat), summary[side], 'replay.'+side)
    equal(proof._inputs(run, job['seat'], options, evidence['branches']), stored, 'replay.recording')
    turn = run.session.turn
    equal([turn.status, list(turn.winners), run.ending, run.session.time],
          [summary[k] for k in ('status', 'winners', 'ending', 'seconds')], 'replay.outcome')
    return run, dict(legal_orders=digest(legal), charges=digest(run.ledger.charges),
                     probe_memory=digest(starts))


def _measure(actors, frozen, job, options, *, original=None):
    """A fresh diagnostic replay in memory, never a new formal parent."""
    played = games.play(actors, job, **options)
    stored, evidence = played['inputs'], played['evidence']
    summary = dict(played['summary'], recording=digest(stored))
    body = check_game(frozen, job, summary, evidence, stored, options)
    common_match = original or digest(job)
    run, live = _restore(actors, job, options, summary, evidence, stored, common_match)
    result = trace(summary, evidence, stored, _memory(run, common_match))
    result['channels'].update(live)
    result['coverage']['unknown'] |= any(c['status'] == 'unknown' for costs in run.ledger.charges for c in costs)
    return dict(result, job=digest(job), match=summary['match'], engine=frozen.engine,
                snapshot=evidence['snapshot']['sha256'], memory=body['memory'], summary=digest(summary),
                evidence=summary['evidence'], recording=summary['recording'])


def _build(arm, cell, engine, profile):
    pin, producer = ARMS[arm]
    engines.checkout(engine, pin)
    loop_reference.use_engine(engine)
    p = dict(list(_plans())[cell], engine=pin)
    study_run = loop_reference.build(p, profile)
    equal(pool.build_id(), producer.sources, 'bridge producer')
    return study_run


def run_arm(arm, position, engine, profile, expected):
    registration = plan()
    equal(digest(registration), expected, 'preregistration')
    require(1 <= position <= len(registration['pairs']), 'unregistered position')
    item = registration['pairs'][position-1]
    case = _build(arm, item['cell'], engine, profile)
    f = collection.Frozen(case.frozen)
    require(item['job'] in f.jobs('train'), 'unregistered diagnostic job')
    options = dict(f.settings('train'), rules=case.rules, book=case.book)
    result = _measure(case.pool(), f, item['job'], options)
    return dict(schema='ab.continuity.arm.v1', plan=expected, arm=arm, position=position,
                training_eligible=False, result=result)


def differences(a, b, names):
    return [k for k in names if a['channels'][k] != b['channels'][k]]


def first_difference(a, b):
    return {k: next(i for i, (x, y) in enumerate(zip_longest(a['index'][k], b['index'][k])) if x != y)
            for k in INDEXED if a['index'][k] != b['index'][k]}


def collection_policy(change, status):
    """A diagnostic can veto a prospective pool. It cannot authorize one."""
    if change == 'performance-only' and status == 'SAMPLE_MATCH':
        return 'review-independent-continuation'
    return 'separate-domains'


def gaps(result, required):
    seen = result['coverage']
    require(all(type(seen[k]) is int and seen[k] >= 0 for k in ('paid', 'forks'))
            and all(type(seen[k]) is bool for k in ('unknown', 'natural')), 'invalid coverage')
    missing = [k for k in required if not seen[k]]
    return missing+(['unknown-payment'] if seen['unknown'] else [])


def compare(old, new, expected):
    registration = plan()
    equal(digest(registration), expected, 'preregistration')
    pairs = []
    for i, (item, a, b) in enumerate(zip(registration['pairs'], old, new, strict=True), 1):
        missing = {}
        for name, record in (('old', a), ('new', b)):
            equal(_without(record, 'result'), dict(schema='ab.continuity.arm.v1', plan=expected, arm=name,
                                                    position=i, training_eligible=False), 'arm/order')
            r = record['result']
            equal(r['job'], digest(item['job']), 'bridge job')
            equal(r['engine'], ARMS[name][1].build, 'arm.engine')
            for k in INDEXED:
                values = r['index'][k]
                require(isinstance(values, list) and all(map(fingerprint, values)), 'invalid index.'+k)
                equal(digest(values), r['channels'][k], 'index.'+k)
            require(set(r['channels']) == set(registration['channels'])
                    and all(fingerprint(v) for v in r['channels'].values())
                    and all(fingerprint(r[k]) for k in ('match', 'snapshot', 'memory', 'summary',
                                                        'evidence', 'recording')), 'incomplete arm evidence')
            missing[name] = gaps(r, registration['require_per_pair'])
        left, right = a['result'], b['result']
        require(left['match'] != right['match'] and left['snapshot'] != right['snapshot'], 'copied arm')
        diff = differences(left, right, registration['channels'])
        if not any(missing.values()) and digest(left['coverage']) != digest(right['coverage']):
            diff.append('coverage')
        pairs.append(dict(position=i, job=left['job'], old=digest(a), new=digest(b), differences=diff,
                          first_difference=first_difference(left, right), gaps=missing))
    status = ('DIFFERENT' if any(p['differences'] for p in pairs) else
              'BLOCKED' if any(any(p['gaps'].values()) for p in pairs) else 'SAMPLE_MATCH')
    return dict(schema='ab.continuity.comparison.v1', plan=expected, status=status, pairs=pairs,
                change=CHANGE, collection=collection_policy(CHANGE, status),
                training_eligible=False, scope='observed-pairs-only')


def recheck(prefix, family, engine, profile, expected):
    """One accepted history family vs a new, unregistered shadow of its exact job.

    A shadow is never stored under a target reference. The old snapshot was
    already proved by its own producer. It has no all-order charge table or
    preview list. Certify only the channels actually recorded by both.
    """
    equal(digest(plan()), expected, 'preregistration')
    require(prefix.role == 'history' and prefix.records and family in prefix.origin['families'],
            'need an accepted historical train family')
    case = _build('new', 0, engine, profile)
    equal(case.entries, prefix.frozen.entries, 'shadow controllers')
    f = collection.Frozen(case.frozen)
    options = dict(prefix.settings, rules=case.rules, book=case.book)
    rows = []
    for j, accepted in zip(prefix.jobs, prefix.records, strict=True):
        if j['seed'] != family:
            continue
        row, summary, evidence, stored = prefix.game(j, full=True)
        equal(row, accepted, 'approved family evidence')
        old = trace(summary, evidence, stored, evidence['snapshot']['body']['memory'])
        new = _measure(case.pool(), f, j, options, original=summary['match'])
        diff = differences(old, new, CHANNELS)
        missing = sorted(set(gaps(old, ('paid',)) + gaps(new, ('paid',))))
        rows.append(dict(source=row, replay=new, original=old, differences=diff,
                         first_difference=first_difference(old, new), gaps=missing))
    prefix.inputs.check()
    ok = bool(rows) and all(not r['differences'] and not r['gaps'] for r in rows)
    return dict(schema='ab.continuity.family.v1', status='MATCHED_RECORDS' if ok else 'BLOCKED',
                scope='recorded-parent-channels-only', plan=expected, history=prefix.origin, family=family,
                training_eligible=False, records=rows, equivalent_sources=[r['source'] for r in rows] if ok else [])
