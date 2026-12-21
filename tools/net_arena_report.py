"""Reduce six sealed, matched AoE2_sim runs. Never pool time horizons."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from tools import net_arena as panel, project_data
from training.net_field_panel import TACTICS, cases

ENGINE = 'eeb684a7a3c7be5d7b9498f06872a566036da0f7'
PROTOCOL = 'ac5e7e10bb0f42c05e542714c44fdaab66ad23a6'
SYSTEMS = '217dc466486361b1127d09d6a5ceba499e8cffaebda9847a763158fa5df06412'
VALUES = {
    'archer': dict(cost=[0, 25, 45, 0], seconds=35),
    'skirmisher': dict(cost=[19, 26, 0, 0], seconds=26),
    'villager': dict(cost=[50, 0, 0, 0], seconds=25),
}


def summarize(rows):
    margins = [panel.paired(q) for q in rows]

    def average(key, unit):
        return mean(mean(match[key] for match in q[unit]) for q in rows)

    return dict(n=len(rows), net=round(mean(margins), 5),
                favours_skirm=sum(g > 0 for g in margins),
                favours_archer=sum(g < 0 for g in margins), ties=margins.count(0),
                kills=round(average('kills', '7') - average('kills', '4'), 5),
                time_4=round(average('seconds', '4'), 4),
                time_7=round(average('seconds', '7'), 4))


def compact(enemy, rows):
    by_case = defaultdict(list)
    for row in rows:
        by_case[row['case']['id']].append(row)
    return dict(enemy=list(enemy), all=summarize(rows),
                per_tactic={k: summarize([q for q in rows if q['case']['tactic'] == k])
                            for k in TACTICS},
                per_case=[{'case': v[0]['case'], **summarize(v)}
                          for _, v in sorted(by_case.items())])


def reduce_records(blobs, seconds):
    if seconds not in (12, 40):
        raise ValueError('unregistered horizon')
    rows, audit = defaultdict(list), []
    for seed, raw in zip(panel.SEEDS, blobs, strict=True):
        r = json.loads(raw)
        if (r['schema'] != 'ab.net.arena.v1' or r['seed'] != seed
                or r.get('limit_s', 40) != seconds or r['fingerprint'] != panel.PROFILE
                or r['systems_sha256'] != SYSTEMS or r['values'] != VALUES
                or [row['case'] for row in r['rows']] != cases()):
            raise ValueError(f'mismatched protocol or incomplete seed {seed}')
        audit.append(dict(seed=seed, sha256=sha256(raw).hexdigest()))
        for row in r['rows']:
            for unit in ('4', '7'):
                for arm in row[unit]:
                    if not (0 <= arm['seconds'] <= seconds
                            and arm['margin'] == round(arm['dealt'] - arm['received'], 4)):
                        raise ValueError('invalid duration or exchange')
            rows[tuple(row['case']['enemy'])].append(row)
    return dict(schema='ab.net.range.panel.v1', engine=ENGINE, spec=PROTOCOL,
                limit_s=seconds, primary=seconds == 40, fingerprint=panel.PROFILE,
                systems_sha256=SYSTEMS, seeds=audit, values=VALUES,
                groups=[compact(k, v) for k, v in rows.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', choices=(12, 40), type=int, required=True)
    parser.add_argument('results', type=Path, nargs=len(panel.SEEDS))
    args = parser.parse_args()
    for path in args.results:
        project_data.verify(path.parent)
    report = reduce_records([p.read_bytes() for p in args.results], args.seconds)
    print(json.dumps(report, allow_nan=False, separators=(',', ':'), sort_keys=True))


if __name__ == '__main__':
    main()
