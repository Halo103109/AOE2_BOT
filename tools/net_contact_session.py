"""Read local K0/K1 notices and commands without treating them as completed actions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

from tools import (net_contact_link as link, net_contact_per as per, net_contact_wire as wire,
                   net_fork_session as prior, net_session, project_data)

TAGS = (link.CONTROL[0], link.NAME)
CAMP = {947: 'wood', 1002: 'gold', 1005: 'stone'}
SITE = {**CAMP, 8720: 'production counters', 8753: 'XS ready', 9004: 'visible enemies',
        9058: 'production preference', 9069: 'training order', 9237: 'housing deferred'}
# #8753 writes its notice after the four probes and before the primary record.
READY_AT = sum(prior.net_fork_wire.LENGTH[tag] for tag in prior._START[:-1])


def _boundary(events, cursor, end, seat, last, following):
    """A contact needs a completed startup. Only notices can precede the next one."""
    _, next_seat, ready = struct.unpack_from('<3i', following)
    stop = cursor
    while stop < len(events) and events[stop]['offset'] == end:
        stop += 1
    # The longest suffix that could precede the next startup, and the longest
    # prefix that could still belong to this one, must meet at a unique cut.
    first = stop
    while first > cursor:
        row = events[first-1]
        if row['kind'] != 'notice' or row['seat'] != next_seat or row['seconds'] >= ready:
            break
        if first < stop and row['seconds'] > events[first]['seconds']:
            break
        first -= 1
    while cursor < stop and events[cursor]['seat'] == seat and events[cursor]['seconds'] >= last:
        last = events[cursor]['seconds']
        cursor += 1
    if cursor != first:
        raise ValueError('ambiguous or inconsistent events between K starts')
    return first


def segments(raw, tag):
    """Restore every original K frame. Require K0/K1's own startup marker per segment."""
    if tag not in TAGS:
        raise ValueError('unknown contact variant')
    legacy, events = wire.split(raw)
    parts = prior.split_starts(legacy)
    start = cursor = 0
    sessions = []
    for i, part in enumerate(parts):
        _, seat, seconds = struct.unpack_from('<3i', part)
        end = start+len(part)
        rows = []
        stop = len(events)
        while cursor < stop:
            row = events[cursor]
            # Early messages can precede the first probe of a later start.
            if row['offset'] > end:
                break
            if row['offset'] == end and i+1 < len(parts) and stop == len(events):
                stop = _boundary(events, cursor, end, seat, rows[-1]['seconds'] if rows else seconds,
                                 parts[i+1])
                if cursor == stop:
                    break
            if row['seat'] != seat or rows and row['seconds'] < rows[-1]['seconds']:
                raise ValueError('mismatched event seat or chronology')
            row['offset'] -= start
            if row['kind'] == 'notice':
                if row['code'] not in link.NOTICE_CODES:
                    raise ValueError('unknown notice code')
                row['label'] = SITE.get(row['code'], f"PER #{row['code']}")
            else:
                if tag != link.NAME or row['offset'] <= READY_AT:
                    raise ValueError('contact before startup or in the quiet control')
                if row['reason'] != 8 and (row['serial'] <= 0 or not 1 <= row['group'] <= 6):
                    raise ValueError('missing group scan identity')
                row['label'] = per.REASONS[row['reason']]
            rows.append(row)
            cursor += 1
        ready = [(e['offset'], e['value'], e['seconds']) for e in rows if e.get('code') == 8753]
        if ready != [(READY_AT, seat, seconds)]:
            raise ValueError('missing, duplicate or displaced K0/K1 ready notice')
        sessions.append((part, rows))
        start = end
    if cursor != len(events):
        raise ValueError('unassigned records')
    return sessions


def run(path, tag, directory=None, *, details=False):
    root = project_data.data_root(directory)
    source = net_session.read(path, tag)
    groups = segments(source, tag)
    data = (root/'training/ab-net-075-v1/model.json').read_bytes()
    if sha256(data).hexdigest() != json.loads(link.LOCK.read_bytes())['package']['model_sha256']:
        raise ValueError('wrong reference model')
    model = json.loads(data)
    older = net_session.models(root, net_session.ARC)
    result = []
    for part, entries in groups:
        k = prior.summarize(part, model, older)
        battle = [e for e in entries if e['kind'] == 'contact']
        messages = [e for e in entries if e['kind'] == 'notice']
        camps = [e for e in messages if e['code'] in CAMP]
        result.append(dict(seat=k['seat'], seconds=k['base']['seconds'],
                           camp_reports=[(e['seconds'], e['label'], e['value']) for e in camps],
                           notices=dict(Counter(e['label'] for e in messages)),
                           commands=dict(Counter(e['label'] for e in battle)),
                           legacy_sha256=k['sha256'], observer_samples=k['observed'],
                           entries=entries if details else []))
    return dict(tag=tag, sha256=sha256(source).hexdigest(), sessions=result,
                scope='commands issued and diagnostic messages, not hits, deaths or completed movement')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace', type=Path)
    ap.add_argument('--tag', choices=TAGS, default=link.NAME)
    ap.add_argument('--data-dir', type=Path)
    ap.add_argument('--details', action='store_true')
    args = ap.parse_args()
    print(json.dumps(run(args.trace, args.tag, args.data_dir, details=args.details), indent=2))
