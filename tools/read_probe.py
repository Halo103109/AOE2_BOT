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
LINE = re.compile(r'\b(ABP[345]) ([a-z0-9_]+)=(-?\d+)\b')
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


def read_records(lines):
    """Fail closed on truncated or interleaved packets rather than guessing a sender."""
    values, fields, version = [], (), None
    for i, line in enumerate(lines, 1):
        m = LINE.search(line)
        if m is None:
            continue
        tag, label, value = m.groups()
        if version is None:
            version = tag
            fields = {'ABP3': FIELDS, 'ABP4': FIELD4, 'ABP5': FIELD5}[tag]
        if tag != version or label != fields[len(values)]:
            raise ValueError(f'log line {i}: mixed, missing or out-of-order probe field')
        values.append(int(value))
        if len(values) == len(fields):
            record = dict(zip(fields, values))
            codes = CODES
            valid_mode = record['mode'] == 0 or (record['mode'] == 1 and
                                                  record['enemies'] == record['others'] >= 4)
            if version in ('ABP4', 'ABP5') and record['mode'] == 2:
                codes = {**CODES, 0: 7, 5: 4, 6: 5, 7: 6}
                valid_mode = (record['others'], record['enemies'], record['allies']) in ((1, 1, 0), (3, 2, 1))
            if not (1 <= record['start'] <= 8 and record['start'] == record['end']
                    and 0 <= record['target'] <= 8 and record['start'] != record['target']
                    and 0 <= record['enemies'] <= record['others'] <= 7
                    and 0 <= record.get('allies', 0) <= record['others']-record['enemies']
                    and (version != 'ABP5' or valid_mission(record))
                    and valid_mode and record['time'] >= 0 and record['sent'] in codes
                    and codes[record['sent']] == record['choice']):
                raise ValueError(f'log line {i}: inconsistent {version} packet')
            yield record
            values = []
    if values:
        raise ValueError('log ended mid-packet')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    with args.source.open(encoding='utf8', errors='replace') as stream:
        rows = list(read_records(stream))
    if not rows:
        raise SystemExit('no probe records found')
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
