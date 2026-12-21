"""Replay five frozen decision tables through generated rules, without the game."""
import argparse
import json
from pathlib import Path

from tools import learned_controls, learned_projection as projection, learned_table_audit
from training.apprentice import batch_data, compact

CHECKS = projection.RECEIPT.with_name('ab-tables-061.json')


def reproduce(controls, camp, battle):
    models = learned_controls.load_controls(controls)
    cfg = json.loads((projection.RUNS / 'apprentice-economy-v1.json').read_bytes())['camp']
    sources = projection.sources()
    result = dict(schema='ab.tables.v1', controls=sources['controls'], panels={}, tables={})
    for kind, source, splits in (('camp', camp, cfg['splits']), ('battle', battle, sources['splits'])):
        result['panels'][kind] = splits
        for split in projection.PANELS:
            rows = projection.read_panel(source, splits, split)
            if {row['topic'] for row in rows} != set(batch_data.KINDS[kind]):
                raise ValueError('incomplete source')
            for topic in batch_data.KINDS[kind]:
                spec = models[topic]
                table = spec['tree']
                if table != compact.compile_tree(spec['full_tree']):
                    raise ValueError('different compact source')
                samples = ((r['x'], r['legal']) for r in rows if r['topic'] == topic)
                run = learned_table_audit.audit(table, samples)
                item = result['tables'].setdefault(topic, dict(source=batch_data.digest(table),
                                                              rules=run['rules'], sha256=run['sha256']))
                if item['sha256'] != run['sha256'] or run['rows'] != run['matched'] + run['fallback']:
                    raise ValueError('generated rules or sample accounting changed')
                item[split] = {k: run[k] for k in ('rows', 'matched', 'fallback')}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('controls', 'battle', 'camp'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args(argv)
    result = reproduce(**vars(args))
    if result != json.loads(CHECKS.read_bytes()):
        parser.error('table audit differs from reviewed result')
    print(json.dumps(result['tables'], sort_keys=True))


if __name__ == '__main__':
    main()
