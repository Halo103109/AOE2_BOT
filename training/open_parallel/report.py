"""Read-only views: every attempt with its state, and the byte comparison of two studies."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import evidence, guard, ledger, shard, source


def _any_sub_claim_held(attempt):
    if guard.held(attempt.task['claim']):
        return True
    if not attempt.task.get('branch_parallel'):
        return False
    for pattern in ('parent/run-*/task.json', 'branches/*/run-*/task.json'):
        for tp in attempt.folder.glob(pattern):
            try:
                sub = ledger.load(tp)
            except (OSError, ValueError):
                continue
            if isinstance(sub, dict) and 'claim' in sub and guard.held(sub['claim']):
                return True
    return False


def status(part):
    """What became of every start. States come from files and locks, the events only explain them."""
    desk = ledger.Desk(part.base, part.home)
    rows, torn = ledger.events(desk.folder)
    last = {r['attempt']: r for r in rows if r['event'] in ('lost', 'refused', 'superseded', 'outside', 'parent_lost')}
    known, attempts = evidence.Evidence(part), []
    broken, unverified = known.gaps(part)
    judged = not broken and not unverified              # by its summaries alone a game counts for nothing
    verdict = part.verdict() if judged else None
    decided = (verdict is not None and part.source.decision.finished(verdict)) if judged else None
    all_attempts = desk.attempts()
    # Batch-hash any staged/installed files not already hashed by gaps().
    extra_paths = [part.home/rel for a in all_attempts if a.result is not None
                   for rel in a.files if (part.home/rel).is_file()]
    if extra_paths:
        known.prefetch(extra_paths)
    for a in all_attempts:
        note = last.get(a.folder.name, {})
        if a.result is None:
            if note.get('event') in ('refused', 'superseded'):
                state = note['event']
            else:
                state = 'running' if _any_sub_claim_held(a) else 'lost'
        elif (a.installed(part.home, describe=known.describe_path)
              and not (a.task['kind'] == source.GAME and a.task['position'] in broken)):
            state = 'published'
        elif not a.whole():
            state, note = 'refused', dict(dict(reason='the result does not name the files of its job'), **note)
        elif note.get('event') in ('refused', 'superseded'):
            state = note['event']
        else:
            state = 'outside' if decided and a.task['kind'] == source.GAME else 'waiting'
        extra = {}
        if a.task.get('branch_parallel'):
            extra['branch_parallel'] = True
            if a.result is not None and isinstance(a.result.get('branches'), int):
                extra['branches'] = a.result['branches']
        attempts.append(dict(attempt=a.folder.name, kind=a.task['kind'], position=a.task['position'], job=a.task['job'],
                             state=state, **{k: note[k] for k in ('why', 'reason', 'exit', 'ending') if k in note},
                             **({'files': a.files} if state in ('outside', 'waiting') else {}), **extra))
    out = dict(status='read-only', home=str(part.home), staging=str(desk.folder), **part.binding(),
               coordinator_running=guard.held(desk.folder/'coordinator.lock'), decided=decided,
               verdict=verdict, incomplete=broken, unverified=unverified,
               route=known.route(),
               counts=dict(Counter(a['state'] for a in attempts)), attempts=attempts, torn_events=torn,
               calls=[{k: v for k, v in r.items() if k != 'event'} for r in rows if r['event'] == 'end'])
    if (desk.folder/shard.SHARDS_DIR).is_dir():
        out['shards'] = shard.summary(part)
    return out


def compare(archive, first, second):
    """Every file of two folders of one study, byte by byte. Names, order, labels, forks and proofs are in them."""
    homes = [Path(p).resolve() for p in (first, second)]
    files = [{p.relative_to(h).as_posix(): p for p in h.rglob('*') if p.is_file()} for h in homes]
    source.require(homes[0] != homes[1] and all('protocol.json.gz' in f for f in files), 'need two study folders')
    other = sorted(k for k in files[0].keys() & files[1].keys()
                   if ledger.describe(files[0][k]) != ledger.describe(files[1][k]))
    games = [archive.read(p) for k, p in sorted(files[0].items()) if k.endswith('/summary.json.gz')]
    return dict(identical=not other and files[0].keys() == files[1].keys(), files=len(files[0]), different=other,
                only_first=sorted(files[0].keys()-files[1].keys()), only_second=sorted(files[1].keys()-files[0].keys()),
                games=len(games), endings=dict(Counter(f'{g["status"]}/{g["ending"]}' for g in games)),
                forks=sum(len(p['choices']) for g in games for p in g['probes'] if p['status'] == 'branched'),
                proofs=sum(k.startswith('pilot/replayed') for k in files[0]))
