"""Coordinate only the missing parents of three separately accepted G prefixes.

The read-only default never opens an engine. Only --benchmark / --fill may dispatch native
export. No caller-supplied recording, family, position, outcome, fixture, or test request.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import time
import zlib

from training.loop.protocol import digest, fingerprint, require, unseal
from training.referee_data import batches, package, replay, schema

from . import FAMILIES, ROLES, measured, trial

SCHEMA = 'aoe2.referee.open-measure.v1'
ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError, EOFError, zlib.error, RuntimeError, OverflowError)


@dataclass(frozen=True)
class Parent:
    split: str
    position: int
    part: object
    record: dict
    game: object
    identity: dict

    @property
    def key(self):
        return digest(self.identity)

    def item(self, name=None):
        r = self.record
        path = Path('reference')/self.split/'games'/r['artifact']/'evidence.json.gz'
        return dict(family=r['family'], sha256=r['snapshot'], recording=name or path.as_posix())

    def describe(self):
        return dict(split=self.split, position=self.position, key=self.key, snapshot=self.record['snapshot'],
                    tape_steps=len(self.game.starts), end_tick=self.game.end, game_seconds=self.game.end/self.game.hz)

    def snapshot(self):
        """Read exactly one already-pinned archive. Give the exporter only its original snapshot."""
        path = self.part.home/self.item()['recording']
        doc = self.part.inputs.archive(path, self.record['evidence'])
        body = unseal(doc['snapshot'], self.record['snapshot'])
        require(body['session'] == self.record['hash'] and body['branch'] == self.record['match']
                and len(body['tape']) == len(self.game.starts) and not any(t['forced'] for t in body['tape']),
                'changed or intervened snapshot')
        return body

    def validate(self, body):
        require(set(body) == {'identity', 'result'} and body['identity'] == self.identity, 'wrong cache identity')
        result = body['result']
        require(set(result) == {'match', 'labels', 'frames', 'events'}, 'wrong measurement members')
        checked = measured.Coverage()
        checked.add(self.game, self.record, result, self.part.frozen)
        require(all(not window['anchor_not_saved'] for window in checked.windows.values()),
                'scheduled history lacks a global anchor')
        require(all(checked.grids[name] == 2*checked.fixed for name in schema.GRID_CHANNELS),
                'incomplete scheduled grid')
        return result['match']


def request(salt, items):
    raw = dict(schema=replay.REQUEST, version='v4', salt=salt, fixture=False, items=items)
    # Reuse the exporter's partition and duplicate-recording checks before any individual dispatch.
    replay.request(raw, Path.cwd())
    return raw


class Review:
    """One audit result plus descriptor-pinned inputs. Recreated, never deserialized, on resume."""
    def __init__(self, cache, accepted, report, parts, tickets):
        self.report, self.parts, self.tickets = report, parts, tickets
        self.cache = batches.Cache(cache, 'v4')
        self.salt = parts['train'].frozen.salt
        require(set(parts) == set(report['splits']) == set(accepted) == set(ROLES)
                and len(set(accepted.values())) == 3 and all(map(fingerprint, accepted.values()))
                and report['prefixes'] == accepted and report['engine'] == schema.PIN_V4['revision']
                and report['feature_schema'] == schema.FEATURE_SCHEMA and report['build'] == schema.V4.build
                and report['version'] == schema.V4.package and report['evidence_checked']
                and report['reservation_checked'], 'three independently reviewed V4 prefixes required')
        self.all, self.missing, self.hits, self.matches = {}, {}, {}, []
        self.positions = {}
        validated = {r.path: r for r in tickets}
        for split in ROLES:
            part, facts = parts[split], report['splits'][split]
            require(part.split == split and part.frozen.salt == self.salt and part.frozen.id == report['study']
                    and part.frozen.version == 'v4' and len(part.records) == facts['parents'] == trial.COUNT
                    and facts['families'] == FAMILIES, 'not a complete registered prefix: '+split)
            positions = self.positions[split] = facts['global_measurements']['missing_positions']
            require(all(type(i) is int and 1 <= i <= trial.COUNT for i in positions)
                    and sorted(set(positions)) == positions
                    and facts['global_measurements']['measured_parents'] + len(positions) == trial.COUNT,
                    'inconsistent missing positions: '+split)
            for i, (record, game) in enumerate(zip(part.records, part.parents, strict=True), 1):
                require(record['split'] == split and fingerprint(record['artifact'])
                        and fingerprint(record['snapshot']) and record['family'] == game.job['family']
                        and replay.partition(record['family'], self.salt) == split, 'wrong parent partition')
                identity = self.cache.identity(dict(family=record['family'], sha256=record['snapshot']),
                                               salt=self.salt, fixture=False)
                entry = Parent(split, i, part, record, game, identity)
                require(entry.key not in self.all, 'duplicate parent')
                self.all[entry.key] = entry
                if i in positions:
                    self.missing[entry.key] = entry
                else:
                    ticket = validated.pop(self.cache.path(identity))
                    require(ticket.match['recording'] == record['snapshot'], 'cache ticket mismatch')
                    self.hits[entry.key] = ticket.content
                    self.matches.append(ticket.match)
        require(not validated and len(self.hits) == len(tickets), 'unmatched cache evidence')
        whole = request(self.salt, [p.item() for p in self.all.values()])
        self.binding = digest(dict(schema=SCHEMA, study=report['study'], accepted=accepted, scope=whole,
                                   producer=self.cache.sources))
        self.pending = (digest(request(self.salt, [p.item() for p in self.missing.values()]))
                        if self.missing else None)
        self.ready = trial.prepare(report, tickets)

    def check(self):
        for part in self.parts.values():
            part.inputs.check()

    def summary(self):
        keys = ('source', 'global_frames', 'decision_ticks', 'paired_decisions', 'single_seat_decisions',
                'rows_by_seat', 'single_by_seat', 'seat_rows', 'asymmetric_parents')
        coverage = {s: {k: part['paired'][k] for k in keys} for s, part in self.report['splits'].items()}
        return dict(scope=self.binding, request_sha256=self.pending, parents=len(self.all),
                    observation_coverage=coverage,
                    validated=len(self.hits), missing=len(self.missing), missing_positions=self.positions,
                    remaining_steps=sum(len(p.game.starts) for p in self.missing.values()),
                    remaining_game_seconds=sum(p.game.end/p.game.hz for p in self.missing.values()),
                    first_missing=next((v.describe() for v in self.missing.values()), None),
                    holds=self.ready['holds'], status=self.ready['status'], evidence=self.ready['evidence'])

    def eligible(self):
        # A partition without natural support cannot become usable by replaying the same parents.
        for hold in self.ready['holds']:
            if hold.startswith(('unsaved-global-anchor/', 'incomplete-global-grid/')):
                raise ValueError(hold)
            if hold.startswith('missing-global-rates/') and not self.positions[hold.split('/')[1]]:
                raise ValueError(hold)
        for split, facts in self.report['splits'].items():
            require(facts['natural_families'] == FAMILIES and facts['outcomes']['decided']
                    and not facts['outcomes']['invalid']
                    and facts['unresolved_share'] <= self.report['gaps']['limits']['max_unresolved'],
                    'ineligible open outcomes: '+split)

    def accept(self, parent, body):
        match = parent.validate(body)
        package.check_matches([*self.matches, match], self.salt)
        self.matches.append(match)


def review(args, accepted):
    from . import audit
    parts, tickets = {}, []
    report = audit.review(args.study, accepted, cache=args.cache, retained=tickets, checked_parts=parts)
    return Review(args.cache, accepted, report, parts, tickets)


def capacity(requested, cpu, available, free, inodes):
    """Use existing Linux affinity/cgroup readings. Reserve one CPU where possible, 1 GiB RAM and 5 GiB disk."""
    gib = 1 << 30
    caps = dict(cpu=max(0, cpu-1) if cpu > 1 else cpu, memory=(available-gib)//(2*gib),
                disk=(free-5*gib)//(gib//2), inodes=requested if inodes is None else (inodes-1024)//32)
    for name, slots in caps.items():
        require(slots > 0, 'low-'+name)
    return min(requested, *caps.values())


def drain(queue, host, report):
    """Bounded scheduling. Stop adding work on first failure. Always reap launched children."""
    waiting, active = list(queue), []
    try:
        while waiting or active:
            for task in list(active):
                if task.finished():
                    active.remove(task)
                    row = task.finish()
                    report['attempts'].append(row)
                    if row['status'] != 'VERIFIED':
                        waiting.clear()
            if waiting or active:
                limit = host.slots(active)
                if waiting and len(active) < limit:
                    parent = waiting.pop(0)
                    try:
                        active.append(host.start(parent))
                    except ERRORS as exc:
                        raise ValueError(f'{parent.split}/{parent.position}: {exc}') from exc
                    report['peak_workers'] = max(report['peak_workers'], len(active))
                elif active:
                    time.sleep(.2)
    finally:
        def abort(task):
            report['attempts'].append(task.stop())
        with ExitStack() as cleanup:
            for task in active:
                cleanup.callback(abort, task)


def coordinate(args, accepted):
    """Never infer approval to start from a plan, a partial result or a benchmark."""
    require(set(accepted) == set(ROLES) and 1 <= args.workers <= 4 and args.timeout > 0,
            'three accepted prefixes and a positive timeout required')
    writing = args.benchmark or args.fill
    require(writing == bool(args.engine), 'provide --engine only with --benchmark or --fill')
    require(args.fill or args.workers == 1, 'use --workers only with --fill')
    from .dispatch import Host
    now = time.monotonic()
    action = 'benchmark' if args.benchmark else 'fill' if args.fill else 'plan'
    report = dict(coordinator=SCHEMA, action=action, status='BLOCKED', attempts=[], peak_workers=0,
                  requested_workers=args.workers, parents_replayed=0, training_eligible=False,
                  formal_admission=False, production=False, real_fit=False)
    try:
        with Host(args, writing) as host:
            report['minimum_resources'] = host.minimum
            current = review(args, accepted)
            report.update(current.summary())
            if writing:
                current.eligible()
                queue = host.bind(current)
                report.update(requested_missing=len(current.missing), request_before=current.pending,
                              reused_before=len(current.hits), benchmark_key=host.benchmark)
                if queue:
                    current.check()
                    drain(queue, host, report)
                    current.check()
                    # Publication is never sufficient. Reread the real files through the same preparation path.
                    final = review(args, accepted)
                    require(final.binding == current.binding, 'study changed while measuring')
                    host.confirm(final)
                    report.update(final.summary())
                    require(set(current.missing)-set(final.missing) ==
                            {r['key'] for r in report['attempts'] if r['status'] == 'VERIFIED'},
                            'cache changed outside the verified work list')
                require(all(r['status'] == 'VERIFIED' for r in report['attempts']), 'parent export failed')
    except KeyboardInterrupt:
        report.update(status='BLOCKED', evidence=None, reason='measurement interrupted')
    except ERRORS as exc:
        report.update(status='BLOCKED', evidence=None, reason=str(exc)[:300])
    report['parents_replayed'] = sum(r.get('replayed', 0) for r in report['attempts'])
    report['verified_steps'] = sum(r['tape_steps'] for r in report['attempts'] if r['status'] == 'VERIFIED')
    report['new_replay_steps'] = sum(r['tape_steps'] for r in report['attempts'] if r.get('replayed'))
    report['elapsed_seconds'] = round(time.monotonic()-now, 6)
    return report
