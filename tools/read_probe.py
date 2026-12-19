"""Extract AB-Probe decision requests from a local AoE II log. No private game data is exported."""
import argparse
import csv
from pathlib import Path
import re
import sys

FIELDS = ('start', 'time', 'target', 'others', 'enemies', 'mode', 's0', 's1', 's2', 's3', 's4',
          'choice', 'sent', 'end')
FIELD4 = ('start', 'time', 'target', 'others', 'enemies', 'allies', 'mode', 'best', 'choice', 'sent', 'end')
LINE = re.compile(r'\b(ABP[34]) ([a-z0-9_]+)=(-?\d+)\b')
CODES = {0: 4, 1: 0, 2: 1, 3: 2, 4: 3, 11: 1, 12: 2, 13: 3}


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
            fields = FIELDS if tag == 'ABP3' else FIELD4
        if tag != version or label != fields[len(values)]:
            raise ValueError(f'log line {i}: mixed, missing or out-of-order probe field')
        values.append(int(value))
        if len(values) == len(fields):
            record = dict(zip(fields, values))
            codes = CODES
            valid_mode = record['mode'] == 0 or (record['mode'] == 1 and
                                                  record['enemies'] == record['others'] >= 4)
            if version == 'ABP4' and record['mode'] == 2:
                codes = {**CODES, 0: 7, 5: 4, 6: 5, 7: 6}
                valid_mode = (record['others'], record['enemies'], record['allies']) in ((1, 1, 0), (3, 2, 1))
            if not (1 <= record['start'] <= 8 and record['start'] == record['end']
                    and 0 <= record['target'] <= 8 and record['start'] != record['target']
                    and 0 <= record['enemies'] <= record['others'] <= 7
                    and 0 <= record.get('allies', 0) <= record['others']-record['enemies']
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
