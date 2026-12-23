"""Read-only report of screen contact and real payments in reference games.

    python -m tools.loop_contact_report STUDY --split train

STUDY holds protocol.json.gz. A finished split is read from results.json.gz. While
sampling runs, only games that already published summary.json.gz are read and the
report is marked interim. Nothing is played, written or repaired.

Out of scope: outcomes, branches, value and Q support. This only says whether the
demonstrations met screens, could switch, and what was paid afterwards. Records are
bound to one study by its frozen protocol, schedule and artifact keys.

Run from the project root without AOE2_sim on PYTHONPATH. That checkout has its
own package named tools, which would hide this one.

Exit status: 0 valid, 1 some games rejected and left out, 2 no trustworthy report.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
import sys
import zlib

from training.loop import archive, games
from training.loop.protocol import digest, fingerprint, require

SCHEMA = 'ab.loop.contact-report.v1'
SPLITS = ('train', 'dev')
LINES = ('bows', 'screens', 'scouts')
WINDOWS = ('60', '120')
STAGES = (('visible', 'visible'), ('intent', 'intent'), ('immediate', 'switchable'))
DAMAGE = (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, EOFError, zlib.error)


def _count(value):
    require(type(value) is int and value >= 0, 'invalid count')
    return value


def _reason(exc):
    """Never print a path. The archive may live in a private directory."""
    if isinstance(exc, OSError):
        return type(exc).__name__+': unreadable or damaged file'
    return f'{type(exc).__name__}: {str(exc)[:200]}'


def _load(path, name):
    try:
        return archive.read(path)
    except DAMAGE as exc:
        raise ValueError(f'{name}: {_reason(exc)}') from None


def plan(study, split):
    """Rebuild the frozen jobs of one split without the simulator."""
    require(split in SPLITS, 'only train or dev may be reported')
    frozen = _load(study/'protocol.json.gz', 'protocol')
    try:
        p = frozen['plan']
        opts = p['settings']
        jobs = list(games.schedule(p['cases'], frozen['openings'][split], [p['teach']], p['known'],
                                   salt=p['salt'], split=split, stage='reference'))
        settings = dict(book=frozen['book'], rules=frozen['rules'], economy_s=opts['economy_s'],
                        period=opts['period'], tasks=['value', 'clone', 'q'], probes=opts['probes'],
                        alternatives=opts['alternatives'], screen_probe=opts.get('screen_probe', False))
        require(all(fingerprint(frozen[k]) for k in ('pool', 'engine')), 'unversioned pool or engine')
    except DAMAGE as exc:
        raise ValueError(f'protocol: {_reason(exc)}') from None
    return frozen, jobs, settings


def keyed(root, frozen, jobs, settings):
    """Artifact key to job, from the schedule that sampling itself published."""
    stored = _load(root/'schedule.json.gz', 'schedule')
    require(isinstance(stored, dict) and set(stored) == {'jobs', 'pool', 'entries', 'engine', 'settings'},
            'schedule: unknown layout')
    for name, expected in (('jobs', jobs), ('pool', frozen['pool']), ('entries', frozen['entries']),
                           ('engine', frozen['engine']), ('settings', settings)):
        require(digest(stored[name]) == digest(expected), f'schedule: {name} from another study')
    # Exactly the key used by archive._execute.
    keys = {digest(dict(pool=stored['pool'], job=job, options=stored['settings'])): job
            for job in stored['jobs']}
    require(len(keys) == len(jobs), 'schedule: duplicate games')
    return keys


def _response(summary, job):
    """Validate the contact record against the clock of its own game."""
    subject = summary['subject']
    r = subject['screen_response']
    require(set(r) == {'visible', 'switchable', 'intent', 'paid', 'first_tick', 'windows'}
            and set(r['windows']) == set(WINDOWS), 'unknown contact record')
    visible, intent, immediate = (_count(r[k]) for k in ('visible', 'intent', 'switchable'))
    require(immediate <= intent <= visible <= _count(subject['decisions']), 'inconsistent contact counts')
    first, hz = r['first_tick'], job['case']['game'].get('hz', 2)
    if first is None:
        require(not visible and all(w is None for w in r['windows'].values()), 'window without contact')
        return r
    stop = summary['seconds']*hz
    require(visible and _count(first) <= stop, 'contact outside the game')
    before = dict.fromkeys(LINES, 0)
    for name in WINDOWS:
        w = r['windows'][name]
        end = first+int(name)*hz
        require(set(w) == {'start', 'end', 'complete', 'observed_s', 'paid'} and set(w['paid']) == set(LINES)
                and (w['start'], w['end']) == (first, end) and w['complete'] is (stop >= end)
                and isclose(w['observed_s'], (min(stop, end)-first)/hz, abs_tol=1e-6), 'wrong payment window')
        require(all(before[k] <= _count(w['paid'][k]) for k in LINES), 'payments shrink with time')
        before = w['paid']
    return r


def check(summary, key, job, frozen):
    require(isinstance(summary, dict) and summary['artifact'] == key and digest(summary['job']) == digest(job)
            and summary['pool'] == frozen['pool'] and summary['engine'] == frozen['engine'],
            'record from another job or study')
    require(summary['source'] == 'sim' and fingerprint(summary['match'])
            and fingerprint(summary['evidence']) and fingerprint(summary['recording']),
            'not a complete simulator record')
    _response(summary, job)
    return summary


def collect(root, frozen, keys):
    """Every readable game of this split, plus the reason for each one left out."""
    folder = root/'games'
    present = {p.name: p for p in folder.iterdir() if p.is_dir()} if folder.is_dir() else {}
    require(set(present) <= set(keys), 'games: folder from another schedule')
    final = (root/'results.json.gz').exists()
    found, rejected, failed, absent = {}, {}, set(), 0
    listed = {}
    if final:
        rows = _load(root/'results.json.gz', 'results')
        require(isinstance(rows, list) and len(rows) == len(keys), 'results: incomplete split')
        listed = dict(zip(keys, rows, strict=True))
    matches = {}
    for key, job in keys.items():
        receipt = folder/key/'summary.json.gz'
        exists = key in present and receipt.is_file()
        if not exists:
            absent += final
            if not final:
                if key in present and any(present[key].glob('failed-*.json.gz')):
                    failed.add(key)
                continue
        try:
            summary = listed.get(key)
            if exists:
                stored = _load(receipt, 'summary')
                require(not final or digest(stored) == digest(summary), 'summary differs from the results')
                summary = stored
            check(summary, key, job, frozen)
            require(matches.setdefault(summary['match'], key) == key, 'repeated match')
            found[key] = summary
        except DAMAGE as exc:
            rejected[key] = _reason(exc)
    return final, found, rejected, failed, absent


def _window(records, name):
    seen = [r['windows'][name] for r in records if r['first_tick'] is not None]
    full = [w['paid'] for w in seen if w['complete']]
    total = {k: sum(p[k] for p in full) for k in LINES}
    return dict(complete=len(full), truncated=len(seen)-len(full), no_contact=len(records)-len(seen),
                complete_without_payment=sum(not any(p.values()) for p in full), paid_total=total,
                paid_per_game={k: round(v/len(full), 6) if full else None for k, v in total.items()})


def summarize(keys, found, rejected, failed):
    """One population of planned games. Truncated windows never enter a payment mean."""
    openings, touched = defaultdict(set), set()
    for key, job in keys.items():
        openings[job['family']].add(key)
        if key in found:
            touched.add(job['family'])
    done = [found[k] for k in keys if k in found]
    records = [s['subject']['screen_response'] for s in done]
    return dict(
        games=dict(planned=len(keys), completed=len(done), rejected=len(rejected.keys() & keys),
                   failed=len(failed & keys.keys()),
                   not_finished=len(keys)-len(done)-len(rejected.keys() & keys)-len(failed & keys.keys())),
        openings=dict(planned=len(openings), with_games=len(touched),
                      both_directions=sum(group <= found.keys() for group in openings.values())),
        contact=dict(no_contact_games=sum(r['first_tick'] is None for r in records),
                     games={name: sum(r[k] > 0 for r in records) for name, k in STAGES},
                     decisions=dict(all=sum(s['subject']['decisions'] for s in done),
                                    **{name: sum(r[k] for r in records) for name, k in STAGES})),
        windows={name: _window(records, name) for name in WINDOWS})


def report(study, split):
    study = Path(study)
    frozen, jobs, settings = plan(study, split)
    root = study/'reference'/split
    keys = keyed(root, frozen, jobs, settings)
    final, found, rejected, failed, absent = collect(root, frozen, keys)
    groups = {name: {k: j for k, j in keys.items() if j['opponent'] == name} for name in frozen['plan']['known']}
    return dict(
        schema=SCHEMA, study=digest(frozen), name=frozen['plan']['name'], split=split,
        teacher=frozen['plan']['teach'], engine=frozen['engine'], pool=frozen['pool'],
        status='final' if final else 'interim', valid=not rejected,
        basis='results.json.gz' if final else 'published summary.json.gz files only',
        summaries_absent=absent if final else None,
        overall=summarize(keys, found, rejected, failed),
        opponents={name: summarize(group, found, rejected, failed) for name, group in groups.items()},
        rejected=[dict(artifact=k, opponent=keys[k]['opponent'], family=keys[k]['family'],
                       reverse=keys[k]['reverse'], reason=v) for k, v in rejected.items()])


def main(argv=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('study', type=Path, metavar='STUDY', help='folder containing protocol.json.gz')
    parser.add_argument('--split', choices=SPLITS, default='train')
    args = parser.parse_args(argv)
    try:
        out = report(args.study, args.split)
        status = 0 if out['valid'] else 1
    except DAMAGE as exc:
        out, status = dict(schema=SCHEMA, split=args.split, valid=False, error=_reason(exc)), 2
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))
    return status


if __name__ == '__main__':
    sys.exit(main())
