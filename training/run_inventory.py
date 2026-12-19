"""Read a Colab job inventory without opening a browser, launching a run or loading any weights."""
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import BadZipFile

from training.studies import snapshot, studies

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT/'experiments/colab-runs.json'
DEFAULT = ROOT/'build/colab'
LIVE = {'running', 'starting', 'initializing'}


def recorded(job, record):
    """A missing local archive can still have a historical record. Validate its job identity."""
    if not record:
        return None
    seeds = record['progress']
    digest = record['archive_sha256']
    if (record['revision'] != job['revision'] or record['phase'] != 'completed'
            or [s['seed'] for s in seeds] != job['seeds']
            or any(not (s['step'] == s['target'] == job['target']) for s in seeds)
            or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('inconsistent run index')
    return dict(verified=len(seeds), completed_utc=max(x['utc'] for x in seeds), sha256=digest)


def inspect(job, directory, record, now):
    key = job['id']
    row = dict(job=key, seeds=len(job['seeds']), target=job['target'], active=[])
    history = recorded(job, record)
    row['historical'] = history
    archive = directory/(key+'.zip')
    folder = directory/key
    if archive.is_file():
        evidence = snapshot(job, archive, now)
        match = bool(history and history['sha256'] == evidence['archive_sha256'])
        row['bundle'] = dict(phase=evidence['phase'], matches_index=match,
                             verified=evidence['verified'], sha256=evidence['archive_sha256'])
    if folder.is_dir():
        info = snapshot(job, folder, now)
        row['observed'] = {k: info[k] for k in ('phase', 'verified', 'step', 'target', 'percent')}
        for seat in info['seeds']:
            if seat['phase'] in LIVE:
                row['active'].append({k: seat[k] for k in ('seed', 'phase', 'step', 'eta_s', 'updated')
                                      if k in seat})
        if info['phase'] in LIVE:
            row['next'] = 'monitor'
        elif info['phase'] == 'completed':
            row['next'] = 'verify_export'
        elif info['phase'] in ('partial', 'pilot_complete'):
            row['next'] = 'inspect_resume'
        else:
            row['next'] = 'inspect_runtime'
    elif 'bundle' in row and (not row['bundle']['matches_index'] or row['bundle']['phase'] != 'completed'):
        row['next'] = 'review_archive'
    else:
        row['next'] = 'retain' if history else 'review_need'
    return row


def inventory(directory=DEFAULT, index=INDEX, now=None, jobs=None):
    """Summarize only accessible sources. A downloaded file is never treated as a running kernel."""
    manifest = studies() if jobs is None else list(jobs)
    records = json.loads(index.read_text(encoding='utf8')) if index.is_file() else {}
    when = now if now is not None else datetime.now(timezone.utc).timestamp()
    rows = []
    for job in manifest:
        try:
            row = inspect(job, directory, records.get(job['id']), when)
        except (OSError, BadZipFile, ValueError, KeyError, TypeError, OverflowError) as exc:
            row = dict(job=job['id'], next='inspect_error', error=type(exc).__name__, active=[])
        rows.append(row)
    observed = [(r['job'], s['seed']) for r in rows for s in r['active']]
    todo = [dict(job=r['job'], next=r['next']) for r in rows if r['next'] != 'retain']
    if len(observed) > 1:
        action = 'inspect_overlap'
    elif observed:
        action = 'monitor'
    elif todo:
        action = 'review'
    else:
        action = 'evaluate_before_retraining'
    return dict(jobs=len(rows), historical_verified=sum(
        (r.get('historical') or {}).get('verified', 0) for r in rows),
        expected_seeds=sum(len(j['seeds']) for j in manifest),
        matching_archives=sum(r.get('bundle', {}).get('matches_index', False) for r in rows),
        observed_running=observed, next=action, outstanding=todo, details=rows)
