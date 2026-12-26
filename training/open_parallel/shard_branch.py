"""One shard job as independent parent and fork tasks. No process or publication policy here.

The remote runner owns the ready queue and the import coordinator owns its helper queue. Each
queue has just one set of slots. Both use the local collector's checkpoints and replay contracts.
"""
from __future__ import annotations

from collections import Counter, deque
from copy import copy
import os
from pathlib import Path
import time

from . import branching as br, cache, guard, ledger, source
from .source import require


class RemotePart(source.Part):
    """Only the schedule, producer and an isolated attempt. No authority root or registration."""
    def __init__(self, producer, study, frozen, order, stage):
        self.source, self.frozen, self.order = producer, frozen, order
        self.home, self.watch, self.session, self._pool = Path(stage), None, None, None
        self.run = producer.tool.Experiment(study, self.home.parent/'unused-base')
        self._read_cache = cache.ReadCache()
        self._index_jobs()


def piece_name(piece):
    if 'choice_idx' in piece:
        return f'{piece["kind"]}-p{piece["probe_idx"]:03d}-c{piece["choice_idx"]:03d}'
    return piece['kind']


def choices(probe, kind):
    for i, action in enumerate(probe['choices']):
        yield dict(kind=kind, probe_idx=probe['probe_idx'], choice_idx=i, action=action,
                   start_sha256=probe['start_sha256'], tick=probe['tick'], tape_frames=probe['tape_frames'])


def replay_pieces(plan):
    fixed = dict(source_files=plan['source_files'], schedule_desc=plan['schedule_desc'])
    yield dict(fixed, kind=br.FORKS_PARENT, probe_count=len(plan['probes']))
    for probe in plan['probes']:
        for piece in choices(probe, br.FORKS_BRANCH):
            yield dict(fixed, **piece)


class RemoteGame:
    """One parent streams ready probes, then optionally replays the assembled archive.

    A piece is reusable only after the runner reaped a clean exit and checked it. Its task,
    result and referenced artifacts must pass again. Partial writes never make an attempt whole.
    """
    def __init__(self, part, folder, task):
        self.part, self.folder, self.task = part, folder, task
        self.pos, self.begun = task['position'], time.monotonic()
        self.ready, self.inflight = deque(), set()
        self.probes, self.branches = {}, {}
        self.parent, self.plan = None, None
        self.reused = 0
        self.enqueue(dict(kind=br.GAME_PARENT))

    def enqueue(self, piece):
        name = piece_name(piece)
        run = self.folder/name
        claim = Path(self.task['claim']).with_name(f'{name}-{self.task["job"]}.lock')
        payload = dict(self.task, **piece, shard_stage=str(self.part.home), claim=str(claim))
        require(not run.is_symlink(), 'symlinked shard run')
        if (run/'checked.json').is_file():
            stamp = ledger.load(br.ordinary_file(run, run/'checked.json'))
            old = ledger.load(br.ordinary_file(run, run/'task.json'))
            require(self.part.source.digest(dict(old, parent=payload['parent'])) == self.part.source.digest(payload)
                    and stamp == self.stamp(run), f'changed shard checkpoint: {name}')
            self.verify(run, old)
            self.reused += 1
            return
        if run.exists():
            held = guard.lock(claim)
            require(held is not None, f'earlier shard worker still running: {name}')
            held.close()
            run.rename(self.folder/f'{name}.lost-{time.monotonic_ns()}')
        self.ready.append((run, payload))

    @staticmethod
    def stamp(run):
        return {n: ledger.describe(br.ordinary_file(run, run/n)) for n in ('task.json', 'result.json')}

    def take(self):
        run, payload = self.ready.popleft()
        require(run not in self.inflight, 'duplicate shard task')
        self.inflight.add(run)
        (run/'tmp').mkdir(parents=True)
        ledger.dump(run/'task.json', payload)
        return ledger.Attempt(run)

    def accept(self, attempt):
        run = attempt.folder
        self.inflight.remove(run)
        self.verify(run, attempt.task)
        ledger.dump(run/'checked.json', self.stamp(run))

    def verify(self, run, payload):
        part, pos, kind = self.part, self.pos, payload['kind']
        result = ledger.load(br.ordinary_file(run, run/'result.json'))
        require(result.get('job') == self.task['job'] and result.get('kind') == kind
                and part.source.digest(ledger.load(run/'task.json')) == part.source.digest(payload),
                'shard worker returned for another task')
        if kind in (br.GAME_PARENT, br.FORKS_PARENT):
            if kind == br.GAME_PARENT:
                done, _ = br.verify_collect_parent(part, pos, run)
            else:
                done, _ = br.verify_replay_parent(part, pos, run, self.plan['source_files'],
                                                  self.plan['schedule_desc'], len(self.probes))
            require(part.source.digest(result.get('parent')) == part.source.digest(done),
                    'shard parent report differs from checkpoint')
            self.parent = done
        else:
            key = payload['probe_idx'], payload['choice_idx']
            if kind == br.GAME_BRANCH:
                meta, _ = br.verify_collect_branch(part, pos, self.probes[key[0]], run)
            else:
                meta, _ = br.verify_replay_branch(part, pos, self.probes[key[0]], run,
                                                  self.plan['source_files'], self.plan['schedule_desc'])
            require(meta['choice_idx'] == key[1] and key not in self.branches,
                    'duplicate or misplaced shard branch')
            self.branches[key] = meta

    def discover(self):
        parent = self.folder/br.GAME_PARENT
        while True:
            idx = len(self.probes)
            ready = parent/'probes'/f'probe-{idx:03d}.ready.json'
            if not ready.is_file():
                return
            probe = br.verify_probe_ready(self.part, self.pos, ready, parent)
            require(probe['probe_idx'] == idx, 'out of order shard probe')
            self.probes[idx] = probe
            for piece in choices(probe, br.GAME_BRANCH):
                self.enqueue(dict(piece, probe_root=probe['probe_root'], probe_file=probe['path'],
                                  probe_desc=probe['desc'], preview_digest=probe['preview_digest']))

    def advance(self):
        """Discover legal choices even while the parent runs. Return True only for a whole result."""
        part, pos, folder = self.part, self.pos, self.folder
        if self.plan is None:
            if self.parent and self.parent['status'] == 'failed':
                self.ready.clear()
            else:
                self.discover()
        if not self.parent or self.inflight or self.ready:
            return False
        if self.plan is None:
            files = br.assemble_collect_attempt(part, pos, folder, folder/br.GAME_PARENT,
                                                self.probes, self.branches, write_result=False)
            row = part.check_game(pos, part.home, files)
            if row['state'] == 'played' and self.task['require_fork_replay']:
                self.plan = br.plan_replay_branches(part, pos, include_empty=True)
                self.parent, self.branches = None, {}
                self.probes = {p['probe_idx']: p for p in self.plan['probes']}
                for piece in replay_pieces(self.plan):
                    self.enqueue(piece)
                return self.advance()
        else:
            files = br.assemble_replay_attempt(part, pos, folder, folder/br.FORKS_PARENT, self.plan['probes'],
                                               self.branches, self.plan['source_files'], self.plan['schedule_desc'],
                                               write_result=False)
        ledger.dump(folder/'result.json', dict(job=self.task['job'], kind=self.task['kind'], files=files,
                                               seconds=round(time.monotonic()-self.begun, 3)))
        return True


def staged(part, home):
    """Resolve reads against the verified item, leaving the authority's publication paths untouched."""
    view = copy(part)
    view.home, view.session = Path(home), None
    return view


class SplitReplay:
    """Join compact receipts from independent authority processes, only in this import call."""
    def __init__(self, part, pos, plan):
        self.part, self.pos, self.plan = part, pos, plan
        self.pieces = {piece_name(p): p for p in replay_pieces(plan)}
        self.rows, self.received = {}, {}
        self.parent = None

    def tasks(self, task, desk):
        job = self.part.keys[self.pos-1]
        for name, piece in self.pieces.items():
            yield dict(task, piece=piece, job=job, claim=str(desk.claim(task['kind'], job, suffix=name)))

    def accept(self, payload, item, row):
        digest = self.part.source.digest
        name = piece_name(payload['piece'])
        require(name in self.pieces and name not in self.received, 'unexpected or repeated replay task')
        piece = self.pieces[name]
        field = 'found' if piece['kind'] == br.FORKS_PARENT else 'row_digest'
        require(set(item) == {'position', 'ok', 'job', 'piece', field}
                and type(item['position']) is int and item['position'] == self.pos and item['ok'] is True
                and item['job'] == self.part.keys[self.pos-1]
                and digest(item['piece']) == digest(piece) == digest(payload['piece']),
                'misplaced authoritative replay receipt')
        if field == 'found':
            self.parent = item[field]
        else:
            self.rows[piece['probe_idx'], piece['choice_idx']] = item[field]
        self.received[name] = row
        if self.received.keys() != self.pieces.keys():
            return None

        def read_row(probe, choice, receipt, expected):
            require(receipt == digest(expected), 'a replayed fork ended differently')
            return expected

        proof = br.combine_replay(self.part, self.pos, self.parent, self.plan['probes'], self.rows,
                                  self.plan['source_files'], self.plan['schedule_desc'], read_row)
        return proof


class Activity:
    """Per-call measurements, outside all frozen files. Intersect work intervals after loading the producer."""
    def __init__(self):
        self.intervals = []
        self.keys = set()
        self.cpu = Counter()
        self.previous = {}
        self.cpu_peak, self.cpu_mixed, self.cpu_forks = [], [], []

    def sample(self, workers):
        """Keep witnesses of positive user+system tick deltas in the same polling interval."""
        current, busy = {}, []
        for worker in workers:
            pid = worker.process.pid
            folder = worker.folder if hasattr(worker, 'payload') else worker.attempt.folder
            try:
                if 'end_ns' in ledger.load(folder/'activity.json'):
                    continue
                fields = Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
                if fields[0] in ('Z', 'X'):
                    continue
                ticks = int(fields[11])+int(fields[12])
            except (OSError, IndexError, ValueError):
                continue
            now = time.monotonic_ns()
            current[pid] = now, ticks
            before, old = self.previous.get(pid, (now, ticks))
            if ticks > old:
                task = worker.payload if hasattr(worker, 'payload') else worker.attempt.task
                unit = piece_name(task.get('piece', task))
                busy.append(dict(pid=pid, position=worker.position, unit=unit, ticks=ticks-old,
                                 begin_ns=before, end_ns=now))
        self.previous = current
        forks = [r for r in busy if r['unit'].startswith((br.GAME_BRANCH, br.FORKS_BRANCH))]
        if len(busy) > len(self.cpu_peak):
            self.cpu_peak = busy
        if len(forks) > len(self.cpu_forks):
            self.cpu_forks = forks
        if 0 < len(forks) < len(busy) and len(busy) > len(self.cpu_mixed):
            self.cpu_mixed = busy

    def record(self, folder, task, pid, processor):
        piece = task.get('piece', task)
        kind = piece['kind']
        pos = task['positions'][0] if 'positions' in task else task['position']
        key = pos, piece_name(piece)
        require(key not in self.keys, 'repeated shard worker')
        self.keys.add(key)
        self.cpu[kind] += processor
        facts = dict(unit=key[1], worker_kind=kind)
        if 'choice_idx' in piece:
            facts.update({k: piece[k] for k in ('probe_idx', 'choice_idx', 'action', 'start_sha256')})
        path = folder/'activity.json'
        if path.is_file():
            span = ledger.load(path)
            if 'end_ns' not in span:  # killed while working
                return facts
            require(set(span) == {'pid', 'begin_ns', 'end_ns', 'cpu_ns'}
                    and all(type(v) is int and v >= 0 for v in span.values())
                    and span['pid'] == pid and span['end_ns'] >= span['begin_ns'], 'wrong shard process report')
            span.pop('pid')
            facts.update(span)
            if span['cpu_ns'] > 0:
                self.intervals.append((span['begin_ns'], span['end_ns'], kind))
        return facts

    def report(self):
        points = []
        for start, end, kind in self.intervals:
            branch = int(kind in (br.GAME_BRANCH, br.FORKS_BRANCH))
            points.extend(((start, 1, branch), (end, -1, -branch)))
        active = branches = peak = peak_branches = mixed = overlap = last = 0
        for now, change, forks in sorted(points):
            if active > branches > 0:
                mixed += now-last
            if branches >= 2:
                overlap += now-last
            active += change
            branches += forks
            peak, peak_branches = max(peak, active), max(peak_branches, branches)
            last = now
        return dict(tasks=len(self.keys), measured=len(self.intervals), peak=peak, peak_branches=peak_branches,
                    parent_branch_seconds=mixed/1e9, branch_overlap_seconds=overlap/1e9,
                    processor_seconds={k: round(v, 6) for k, v in self.cpu.items()},
                    ticks_per_second=os.sysconf('SC_CLK_TCK'), cpu_peak=self.cpu_peak,
                    cpu_mixed=self.cpu_mixed, cpu_forks=self.cpu_forks)
