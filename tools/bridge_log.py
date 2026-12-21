"""Parse AB-Core 0.6.3 compact diagnostics: one `AB63 <int>` event per log line.

The static PER emits `(up-log-data 0 "AB63 %d" g: N)` with
N = seq*100000 + owner*1000 + topic*100 + (action+1)*10 + status.
Anything before `AB63` is an optional game log prefix: it is neither parsed nor output.

Each seat's stream is checked against tools/bridge_src/pulse.xs: seq 1..31 are the
interface self-checks in tools.bridge_probe._ordered order (index 0, 1, ... and topics
1..5 within an index, skipping a topic once index reaches its output count), each
exactly (topic, action=index, status 1). From seq 32 on, topic (seq-32)%5+1 carries one
formal observation. Self-check success says nothing about whether real situations
appeared; `covered` lists topics with a real model output. No strength or outcome is inferred.
"""
import argparse
from collections.abc import Iterable
import json
import re

from tools import bridge_actions

TAG = 'AB63'
SEQS = range(1, 21001)
OWNERS = range(1, 100)  # encoding capacity; the real player count is read in game
TOPICS = ('E03', 'E04', 'cavalry', 'siege', 'naval')
if TOPICS != tuple(bridge_actions.ACTIONS):
    raise ImportError('AB63 topics differ from tools.bridge_actions')
ACTIONS = tuple(len(bridge_actions.ACTIONS[t]) for t in TOPICS)  # valid outputs; -1 means no result
# Self-check plan: seq k (1-based) expects SELF_CHECKS[k-1] == (topic, action).
SELF_CHECKS = tuple((topic, index) for index in range(max(ACTIONS))
                    for topic in range(1, len(TOPICS)+1) if index < ACTIONS[topic-1])
if len(SELF_CHECKS) != 31:
    raise ImportError('AB63 expects 31 self-checks')
NO_RESULT, DECIDED = (3, 4, 5), (6, 7, 9)  # formal observation statuses; 1, 2 and 8 are not allowed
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
            'fault_seq': 0, 'self_checks': 0, 'observations': 0, 'errors': {},
            'topics': {name: {'self_check': {'ok': 0, 'bad': 0}, 'actions': {}, 'statuses': {}}
                       for name in TOPICS}}


def _problem(record):
    """Return (expected topic, error name or None) for one record, judged only by its seq."""
    seq, topic, action, status = record['seq'], record['topic'], record['action'], record['status']
    if seq <= len(SELF_CHECKS):
        expected = SELF_CHECKS[seq-1]
        if status == 2:
            return expected[0], 'self_check_fail'
        return expected[0], None if (topic, action, status) == (*expected, 1) else 'self_check_mismatch'
    expected = (seq-32) % len(TOPICS) + 1
    if status == 2:
        return expected, 'fault'
    if topic != expected:
        return expected, 'bad_topic'
    if status not in NO_RESULT + DECIDED:
        return expected, 'bad_status'
    if (action == -1) != (status in NO_RESULT):
        return expected, 'bad_action'
    return expected, None


def _add(counts, key):
    counts[key] = counts.get(key, 0) + 1


def _record(owner, record):
    seq = record['seq']
    if seq in owner['seen']:
        owner['duplicates'] += 1  # repeated sequence numbers are never counted twice
        return
    if seq < owner['max_seq']:
        owner['out_of_order'] += 1
    owner['seen'].add(seq)
    owner['max_seq'] = max(owner['max_seq'], seq)
    owner['records'] += 1
    topic, error = _problem(record)
    if error is None and owner['fault_seq']:
        error = 'after_fault'  # the XS side stops after a fault, so later words are foreign
    if error in ('self_check_fail', 'fault'):
        owner['fault_seq'] = owner['fault_seq'] or seq
    stats = owner['topics'][TOPICS[topic-1]]
    if seq <= len(SELF_CHECKS):
        stats['self_check']['bad' if error else 'ok'] += 1
        owner['self_checks'] += error is None
    elif error is None:
        owner['observations'] += 1
        _add(stats['actions'], record['action'])
        _add(stats['statuses'], STATUSES[record['status']-1])
    if error:
        _add(owner['errors'], error)


def _verdict(ok, bad, total):
    return 'fail' if bad else 'pass' if ok == total else 'missing' if not ok else 'incomplete'


def summarize(lines: Iterable[str]) -> dict:
    owners, malformed = {}, []
    for number, line in enumerate(lines, 1):
        try:
            record = parse_line(line)
        except ValueError:
            malformed.append(number)
            continue
        if record is not None:
            _record(owners.setdefault(record['owner'], _owner()), record)
    report = {'format': TAG, 'records': 0, 'malformed': len(malformed), 'malformed_lines': malformed,
              'duplicates': 0, 'out_of_order': 0, 'gaps': 0, 'errors': 0, 'self_checks': 0,
              'observations': 0, 'owners': {}}
    for key in sorted(owners):
        owner = owners[key]
        gaps = owner['max_seq'] - len(owner['seen'])  # missing numbers in 1..max_seq
        bad = sum(t['self_check']['bad'] for t in owner['topics'].values())
        self_check = _verdict(owner['self_checks'], bad, len(SELF_CHECKS))
        for index, topic in enumerate(owner['topics'].values()):
            topic['self_check'] = _verdict(topic['self_check']['ok'], topic['self_check']['bad'], ACTIONS[index])
            topic['actions'] = dict(sorted(topic['actions'].items()))
            topic['covered'] = any(topic['statuses'].get(STATUSES[s-1]) for s in DECIDED)
        errors = sum(owner['errors'].values())
        for name, value in (('records', owner['records']), ('duplicates', owner['duplicates']),
                            ('out_of_order', owner['out_of_order']), ('gaps', gaps), ('errors', errors),
                            ('self_checks', owner['self_checks']), ('observations', owner['observations'])):
            report[name] += value
        report['owners'][key] = {
            'records': owner['records'], 'last_seq': owner['max_seq'], 'gaps': gaps,
            'duplicates': owner['duplicates'], 'out_of_order': owner['out_of_order'],
            'errors': dict(sorted(owner['errors'].items())), 'self_check': self_check,
            'self_checks': owner['self_checks'], 'observations': owner['observations'],
            'covered': [name for name, t in owner['topics'].items() if t['covered']],
            'passed': self_check == 'pass' and not (errors or gaps or owner['duplicates']
                                                    or owner['out_of_order']),
            'topics': owner['topics']}
    seats = report['owners'].values()
    # Interface self-check and real-situation coverage are reported apart; neither implies the other.
    report['self_check_passed'] = bool(owners) and all(o['self_check'] == 'pass' for o in seats)
    report['observed'] = report['observations'] > 0
    report['passed'] = bool(owners) and not malformed and all(o['passed'] for o in seats)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Summarize AB63 diagnostics from one game log (read only).')
    parser.add_argument('fname')
    args = parser.parse_args(argv)
    with open(args.fname, encoding='utf-8', errors='replace') as handle:
        print(json.dumps(summarize(handle), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
