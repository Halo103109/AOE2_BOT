"""Extract AB-Probe decision requests from a local AoE II log. No private game data is exported."""
import argparse
import csv
from pathlib import Path
import re
import sys

FIELDS = ('start', 'time', 'target', 'others', 'enemies', 'mode', 's0', 's1', 's2', 's3', 's4',
          'choice', 'sent', 'end')
LINE = re.compile(r'\bABP3 ([a-z0-9_]+)=(-?\d+)\b')
CODES = {0: 4, 1: 0, 2: 1, 3: 2, 4: 3, 11: 1, 12: 2, 13: 3}


def read_records(lines):
    """Fail closed on truncated or interleaved packets rather than guessing a sender."""
    values = []
    for i, line in enumerate(lines, 1):
        m = LINE.search(line)
        if m is None:
            continue
        label, value = m.groups()
        if label != FIELDS[len(values)]:
            raise ValueError(f'log line {i}: missing or out-of-order ABP3 field')
        values.append(int(value))
        if len(values) == len(FIELDS):
            record = dict(zip(FIELDS, values))
            if not (1 <= record['start'] <= 8 and record['start'] == record['end']
                    and 0 <= record['target'] <= 8 and record['start'] != record['target']
                    and 0 <= record['enemies'] <= record['others'] <= 7
                    and record['mode'] in (0, 1)
                    and (not record['mode'] or record['enemies'] == record['others'] >= 4)
                    and record['time'] >= 0 and record['sent'] in CODES
                    and CODES[record['sent']] == record['choice']):
                raise ValueError(f'log line {i}: inconsistent ABP3 packet')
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
        raise SystemExit('no ABP3 records found')
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
