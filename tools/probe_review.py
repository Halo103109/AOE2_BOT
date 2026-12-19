"""Review one ABP6/ABP7 log. Never infer completion, export chat, or write a file by default."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from tools.read_probe import LINE, packets

NAMES = ('wait', 'knight', 'pikeman', 'crossbowman', 'elite_skirmisher', 'spearman', 'archer', 'skirmisher')
CHOICE = {i: label for i, label in enumerate(NAMES)}
CHOICE.update({11: 'research_pikeman', 12: 'research_crossbow', 13: 'research_elite_skirmisher'})
MISSION = ('none', 'raid', 'relief', 'attack_group')
SPEC = ('run', 'index', 'slot', 'issued_s', 'kind', 'order', 'recipient')
NOTES = ('accepted_s', 'finished_s', 'outcome')
HEADER = (*SPEC, *NOTES)
MARKER = re.compile(r'\bABP[0-9]+\s+\w+=')


def extract(source):
    """Use only validated fields for the fingerprint. One log may contain unrelated game text."""
    tags = set()
    def sanitized():
        for i, line in enumerate(source, 1):
            if MARKER.search(line):
                match = LINE.search(line)
                if (not match or match[1] not in ('ABP6', 'ABP7') or len(MARKER.findall(line)) != 1):
                    raise ValueError(f'unknown or malformed marker at line {i}')
                tags.add(match[1])
            yield line

    entries = list(packets(sanitized()))
    if len(tags) != 1 or not entries or not any('start' in row for row in entries):
        raise ValueError('expected one complete ABP6 or ABP7 decision stream')
    players = {r.get('start', r.get('urgent')) for r in entries}
    if len(players) != 1:
        raise ValueError('use one logging commander at a time')
    last, previous = -1, None
    intervals, calls, events, snapshots = [], [], [], []
    raw = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode('ascii')
    stamp = sha256(raw).hexdigest()

    def add(second, kind, order, to=0):
        values = (stamp, len(events)+1, next(iter(players)), second, kind, order, to)
        events.append(dict(zip(SPEC, map(str, values), strict=True)))

    for r in entries:
        moment = r.get('time', r.get('utime'))
        if moment < last:
            raise ValueError('game time reversed, split restarts and loaded saves')
        last = moment
        if 'urgent' in r:
            calls.append(r)
            add(moment, 'urgent', 'relief', r['uto'])
            continue
        if previous is not None:
            if moment-previous < 15:
                raise ValueError('duplicate or premature ordinary decision')
            intervals.append(moment-previous)
        previous = moment
        snapshots.append(r)
        if r['sent']:
            add(moment, 'production', CHOICE[r['sent']])
        if r['mission']:
            add(moment, 'mission', MISSION[r['mission']], r['to'])
    active = [p for p in snapshots if p['others'] == p['mutual'] == 2]
    modes = Counter(CHOICE[p['sent']] for p in snapshots)
    tasks = Counter(MISSION[p['mission']] for p in snapshots)
    eligible = dict(pulses=len(active), current=sum(r['alarm'] for r in active),
                    recalled=sum(r['recalled'] for r in active) if 'ABP7' in tags else None,
                    routed=sum(r['mode'] == 2 for r in active))
    summary = dict(probe=next(iter(tags)), run=stamp, slot=next(iter(players)), decisions=len(snapshots),
                   first_s=snapshots[0]['time'], last_s=last, intervals_above_15=sum(t > 15 for t in intervals),
                   median_interval_s=median(intervals) if intervals else None, longest_s=max(intervals, default=None),
                   two_opponents=eligible, production=dict(modes), missions=dict(tasks), urgent=len(calls),
                   issued=len(events))
    return summary, events


def write_sheet(path, events):
    """Create a blank observation sheet once. An operator's existing notes are never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, HEADER)
        writer.writeheader()
        writer.writerows(events)


def observed_second(text, start):
    if not text:
        return None
    if not text.isascii() or not text.isdecimal() or int(text) < start:
        raise ValueError('observation must be a game second at or after issue')
    return int(text)


def review(path, events):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if tuple(reader.fieldnames or ()) != HEADER or len(rows) != len(events):
            raise ValueError('incomplete or altered observation sheet')
    results = {}
    for row, reference in zip(rows, events, strict=True):
        if None in row or any(v is None for v in row.values()) or any(row[k] != reference[k] for k in SPEC):
            raise ValueError('wrong run, event, or ordering')
        issued = int(reference['issued_s'])
        accepted = observed_second(row['accepted_s'], issued)
        finished = observed_second(row['finished_s'], accepted if accepted is not None else issued)
        outcome = row['outcome'] or 'unknown'
        if outcome not in ('unknown', 'rejected', 'interrupted', 'finished'):
            raise ValueError('unknown outcome')
        if (outcome == 'rejected' and accepted is not None or outcome == 'interrupted' and accepted is None
                or (outcome == 'finished') != (finished is not None)):
            raise ValueError('contradictory observations')
        # Arrival can be observed without observing the queue. Keep acceptance time unknown in that case.
        key = reference['kind']
        part = results.setdefault(key, dict(issued=0, accepted_seen=0, rejected=0, interrupted=0,
                                            finished=0, unknown=0, delays=[]))
        part['issued'] += 1
        part['accepted_seen'] += int(accepted is not None)
        part[outcome] += 1
        if finished is not None:
            part['delays'].append(finished-issued)
    for group in results.values():
        delays = group.pop('delays')
        group['median_issue_to_finish_s'] = median(delays) if delays else None
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--sheet', type=Path, help='create an empty observation ledger without overwriting')
    group.add_argument('--observed', type=Path, help='validate a previously filled ledger')
    args = cli.parse_args()
    try:
        with args.source.open(encoding='utf-8-sig', errors='replace') as source:
            summary, events = extract(source)
        if args.sheet:
            write_sheet(args.sheet, events)
        if args.observed:
            summary['observations'] = review(args.observed, events)
    except (OSError, ValueError, csv.Error) as exc:
        cli.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
