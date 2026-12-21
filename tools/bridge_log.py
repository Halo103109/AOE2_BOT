"""Parse AB-Core 0.6.3 compact diagnostics: one `AB63 <int>` event per log line.

The static PER emits `(up-log-data 0 "AB63 %d" g: N)` with
N = seq*100000 + owner*1000 + topic*100 + (action+1)*10 + status.
Anything before `AB63` is an optional game log prefix: it is neither parsed nor output.
"""
import argparse
from collections.abc import Iterable
import json
import re

TAG = 'AB63'
SEQS = range(1, 21001)
OWNERS = range(1, 100)  # encoding capacity; the real player count is read in game
TOPICS = ('E03', 'E04', 'cavalry', 'siege', 'naval')
ACTIONS = (3, 3, 8, 9, 8)  # valid outputs per topic; -1 means no result
STATUSES = ('self_check_pass', 'self_check_fail', 'no_subject', 'bad_observation', 'no_legal_output',
            'handed_back', 'shadow_advice', 'sent_unconfirmed', 'hard_blocked')
# Strict: a non-word prefix boundary, one space, ASCII digits without a leading zero, then end of line.
LINE = re.compile(r'(?:^|[^0-9A-Za-z_])AB63 ([1-9][0-9]{0,9})[ \t]*\Z', re.ASCII)


def _check(seq, owner, topic, action, status):
    for name, value in (('seq', seq), ('owner', owner), ('topic', topic), ('action', action), ('status', status)):
        if type(value) is not int:
            raise ValueError(f'{name} must be int')
    if seq not in SEQS or owner not in OWNERS or not 1 <= topic <= len(TOPICS):
        raise ValueError('seq, owner or topic out of range')
    if not -1 <= action < ACTIONS[topic-1] or not 1 <= status <= len(STATUSES):
        raise ValueError('action or status out of range')


def pack(seq, owner, topic, action, status):
    _check(seq, owner, topic, action, status)
    return seq*100000 + owner*1000 + topic*100 + (action+1)*10 + status


def unpack(value):
    if type(value) is not int or value <= 0:
        raise ValueError('value must be a positive int')
    rest = value % 100000
    data = {'seq': value // 100000, 'owner': rest // 1000, 'topic': rest // 100 % 10,
            'action': rest // 10 % 10 - 1, 'status': rest % 10}
    _check(**data)
    return data


def parse_line(line):
    """Return the decoded record, None for a line without AB63, or raise ValueError if forged/malformed."""
    line = line.rstrip('\r\n')
    if TAG not in line:
        return None
    match = LINE.search(line)
    if line.count(TAG) != 1 or not match:
        raise ValueError('malformed AB63 line')
    return unpack(int(match.group(1)))


def _owner():
    return {'records': 0, 'max_seq': 0, 'seen': set(), 'duplicates': 0, 'out_of_order': 0,
            'topics': {name: {'actions': {}, 'statuses': {}} for name in TOPICS}}


def summarize(lines: Iterable[str]) -> dict:
    owners, malformed = {}, []
    for number, line in enumerate(lines, 1):
        try:
            record = parse_line(line)
        except ValueError:
            malformed.append(number)
            continue
        if record is None:
            continue
        seq, owner = record['seq'], owners.setdefault(record['owner'], _owner())
        if seq in owner['seen']:
            owner['duplicates'] += 1  # repeated sequence numbers are never counted twice
            continue
        if seq < owner['max_seq']:
            owner['out_of_order'] += 1
        owner['seen'].add(seq)
        owner['max_seq'] = max(owner['max_seq'], seq)
        owner['records'] += 1
        topic = owner['topics'][TOPICS[record['topic']-1]]
        for key, value in (('actions', record['action']), ('statuses', STATUSES[record['status']-1])):
            topic[key][value] = topic[key].get(value, 0) + 1
    report = {'format': TAG, 'records': 0, 'malformed': len(malformed), 'malformed_lines': malformed,
              'duplicates': 0, 'out_of_order': 0, 'gaps': 0, 'owners': {}}
    passed = bool(owners) and not malformed
    for key in sorted(owners):
        owner = owners[key]
        gaps = owner['max_seq'] - len(owner['seen'])  # missing numbers in 1..max_seq
        for topic in owner['topics'].values():
            states = topic['statuses']
            # Absent self-check is not a pass.
            topic['self_check'] = ('fail' if states.get('self_check_fail') else
                                   'pass' if states.get('self_check_pass') else 'missing')
            topic['actions'] = dict(sorted(topic['actions'].items()))
            passed &= topic['self_check'] == 'pass'
        for name, value in (('records', owner['records']), ('duplicates', owner['duplicates']),
                            ('out_of_order', owner['out_of_order']), ('gaps', gaps)):
            report[name] += value
        passed &= not (owner['duplicates'] or owner['out_of_order'] or gaps)
        report['owners'][key] = {'records': owner['records'], 'last_seq': owner['max_seq'], 'gaps': gaps,
                                 'duplicates': owner['duplicates'], 'out_of_order': owner['out_of_order'],
                                 'topics': owner['topics']}
    report['passed'] = passed
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Summarize AB63 diagnostics from one game log (read only).')
    parser.add_argument('fname')
    args = parser.parse_args(argv)
    with open(args.fname, encoding='utf-8', errors='replace') as handle:
        print(json.dumps(summarize(handle), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
