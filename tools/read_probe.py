"""Extract AB-Probe decision requests from a local AoE II log. No private game data is exported."""
import argparse
import csv
from pathlib import Path
import re
import sys

FIELDS = ('start', 'time', 'target', 'others', 'enemies', 'mode', 's0', 's1', 's2', 's3', 's4',
          'choice', 'sent', 'end')
FIELD4 = ('start', 'time', 'target', 'others', 'enemies', 'allies', 'mode', 'best', 'choice', 'sent', 'end')
FIELD5 = FIELD4[:-1]+('ally', 'vow', 'trust', 'covered', 'raid', 'aid', 'prefer', 'mission', 'to',
                      'unit', 'size', 'x', 'y', 'declined', 'expired', 'switch', 'end')
FIELD6 = (*FIELD5[:-1], 'alarm', 'mutual', 'end')
FIELD7 = (*FIELD6[:-1], 'recalled', 'end')
FORMATS = {'ABP3': FIELDS, 'ABP4': FIELD4, 'ABP5': FIELD5, 'ABP6': FIELD6, 'ABP7': FIELD7}
URGENT = ('urgent', 'utime', 'uto', 'uunit', 'usize', 'ux', 'uy', 'udone')
LINE = re.compile(r'\b(ABP[34567]) ([a-z0-9_]+)=(-?\d+)\b')
CODES = {0: 4, 1: 0, 2: 1, 3: 2, 4: 3, 11: 1, 12: 2, 13: 3}


def valid_mission(data):
    if any(data[k] not in (0, 1) for k in ('vow', 'covered', 'switch')):
        return False
    for key in ('ally', 'to', 'declined', 'expired'):
        if not 0 <= data[key] <= 8 or data[key] == data['start']:
            return False
    friend = data['ally']
    if friend:
        if friend == data['target'] or data['allies'] < 1 or data['aid'] <= 0:
            return False
    elif data['vow'] or data['trust'] or data['aid']:
        return False
    kind, unit = data['mission'], data['unit']
    if (data['trust'] not in range(3) or data['prefer'] not in range(3) or data['raid'] < 0
            or kind not in range(4) or data['declined'] != (friend if kind == 1 else 0)):
        return False
    if data['prefer'] == 1 and data['raid'] <= data['aid']:
        return False
    if data['prefer'] == 2 and (not friend or data['aid'] < data['raid']):
        return False
    if kind in (1, 2):
        wanted = data['target'] if kind == 1 else friend
        return (wanted > 0 and data['to'] == wanted and data['prefer'] == kind
                and unit in (38, 24, 358, 93, 4, 6, 7) and 3 <= data['size'] <= 6
                and min(data['x'], data['y']) >= 0)
    return (not unit and not data['size'] and data['x'] == data['y'] == -1
            and ((kind == 0 and not data['to']) or
                 (kind == 3 and not data['prefer'] and data['to'] == data['target'] > 0)))


def valid_roster(data):
    others, enemies, allies = (data[k] for k in ('others', 'enemies', 'allies'))
    alarm, mutual = data['alarm'], data['mutual']
    if alarm not in (0, 1) or not 0 <= mutual <= enemies or (alarm and data['mission']):
        return False
    if bool(enemies) != bool(data['target']):
        return False
    recalled = data.get('recalled', 0)
    if recalled not in (0, 1) or (recalled and (alarm or (others, mutual, allies) != (2, 2, 0))):
        return False
    seven = (others, mutual, allies) in ((1, 1, 0), (3, 2, 1)) or ((alarm or recalled) and others == mutual == 2)
    return data['mode'] == (2 if seven else 1 if mutual == others >= 4 else 0)


def packets(lines):
    """Fail closed on truncated or interleaved packets rather than guessing a sender."""
    values, fields, version = [], (), None
    for i, line in enumerate(lines, 1):
        m = LINE.search(line)
        if m is None:
            continue
        tag, label, value = m.groups()
        if version is None:
            version = tag
        if not values:
            fields = FORMATS[tag]
            if tag in ('ABP6', 'ABP7') and label == 'urgent':
                fields = URGENT
        if tag != version or label != fields[len(values)]:
            raise ValueError(f'log line {i}: mixed, missing or out-of-order probe field')
        values.append(int(value))
        if len(values) == len(fields):
            record = dict(zip(fields, values))
            if fields == URGENT:
                if not (1 <= record['urgent'] <= 8 and record['urgent'] == record['udone']
                        and 1 <= record['uto'] <= 8 and record['uto'] != record['urgent']
                        and 3 <= record['usize'] <= 6 and record['uunit'] in (38, 24, 358, 93, 4, 6, 7)
                        and min(record['utime'], record['ux'], record['uy']) >= 0):
                    raise ValueError(f'log line {i}: inconsistent relief packet')
                yield record
                values = []
                continue
            codes = CODES
            valid_mode = record['mode'] == 0 or (record['mode'] == 1 and
                                                  record['enemies'] == record['others'] >= 4)
            if version != 'ABP3' and record['mode'] == 2:
                codes = {**CODES, 0: 7, 5: 4, 6: 5, 7: 6}
                valid_mode = (version in ('ABP6', 'ABP7') or
                              (record['others'], record['enemies'], record['allies']) in ((1, 1, 0), (3, 2, 1)))
            if not (1 <= record['start'] <= 8 and record['start'] == record['end']
                    and 0 <= record['target'] <= 8 and record['start'] != record['target']
                    and 0 <= record['enemies'] <= record['others'] <= 7
                    and 0 <= record.get('allies', 0) <= record['others']-record['enemies']
                    and ('mission' not in record or valid_mission(record))
                    and ('alarm' not in record or valid_roster(record))
                    and valid_mode and record['time'] >= 0 and record['sent'] in codes
                    and codes[record['sent']] == record['choice']):
                raise ValueError(f'log line {i}: inconsistent {version} packet')
            yield record
            values = []
    if values:
        raise ValueError('log ended mid-packet')


def read_records(lines, urgent=False):
    for record in packets(lines):
        if ('urgent' in record) == urgent:
            yield record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--urgent', action='store_true', help='show only off-cycle pledged relief orders')
    args = parser.parse_args()
    with args.source.open(encoding='utf8', errors='replace') as stream:
        rows = list(read_records(stream, urgent=args.urgent))
    if not rows:
        raise SystemExit('no probe records found')
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
