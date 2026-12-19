"""Check all three-arm blocks and evaluate the predeclared alarm handling rule."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from tools.package_roster import OUT
from training.receipt import PROTOCOL, VERSIONS, WORK, checked, identity, plans, read_block
from training.receipt_check import REPORT as VERIFICATION
from training.sentry import DEFENSE, FREE
from training.sentry_eval import table
from training.series_check import save
from training.waves import WAVES
from training.waves_eval import THREATS
from training.zip_review import ENDPOINTS, consistent

REPORT = VERIFICATION.with_name('receipt.json')
PAIRS = VERIFICATION.with_name('receipt-pairs.npz')
BASES = VERSIONS[:2]
FFA = tuple('short_'+t for t in THREATS)+('sustained_strongest',)


def gates(data):
    field = data['defense']['overall']['delta']['once']
    limit = data['vs_previous']['delta']['once']['gap']['ci95'][0]
    gains = {k: data['defense']['modes'][k]['delta']['once']['gap']['delta'] for k in WAVES}
    def floor(column):
        return min(data['ffa'][k][column]['delta']['once']['points_pp']['ci95_pp'][0] for k in FFA[:3])

    conditions = dict(defense=field['gap']['delta'] >= 10 and field['gap']['ci95'][0] > 0,
                      schedules=min(gains.values()) >= 0, exposed=field['exposed']['delta'] <= .01,
                      short_ffa=floor('vs_instant') >= -2, retain_defense=limit >= -5,
                      retain_ffa=floor('vs_latch') >= -1.5,
                      exact_recovery=data['sustained_order_differences'] == 0
                      and data['sustained_result_differences'] == 0
                      and data['sustained_orders'] == 3*4096*24,
                      verified=data['checks_passed'])
    return dict(gates=conditions, passed=all(conditions.values()))


def collect(specs, directory, key):
    totals = {k: Counter() for k in VERSIONS}
    results = []
    differences = outcomes = orders = 0
    raw = []
    rows = []
    for i, record in enumerate(specs):
        data, counts = read_block(directory/f'{i:02d}.npz', record, key)
        spec = record['spec']
        for k in VERSIONS:
            totals[k].update(counts[k])
            col = DEFENSE if 'mode' in spec else FREE
            signals = data[k][:, col.index('extra')].sum()
            np.testing.assert_equal(counts[k]['recalled'], signals)
            expected = (data[k+'_orders'] != 7).sum(axis=1)
            np.testing.assert_equal(data[k][:, col.index('orders')], expected)
            if (counts[k]['train']+counts[k]['research'] != expected.sum()
                    or counts[k]['wait'] != counts[k]['decisions']-expected.sum()):
                raise ValueError('mismatched action ledger')
        different = {name: int((data['once_orders'] != data[name+'_orders']).sum()) for name in BASES}
        if spec['scenario'] == 'sustained':
            differences += different['instant']
            outcomes += int((data['instant'] != data['once']).any(axis=1).sum())
            orders += data['once_orders'].size
        rows.append(dict(**record, changed=different, archive=sha256((directory/f'{i:02d}.npz').read_bytes()).hexdigest()))
        raw.append(data)
        if len(raw) == 3:
            if record['cell'] != len(results):
                raise ValueError('wrong cell number')
            results.append({k: np.mean([x[k] for x in raw], axis=0) for k in VERSIONS})
            raw.clear()
    if raw or len(results) != 24:
        raise ValueError('missing paired condition')
    return results, dict(totals=totals, sustained_order_differences=differences,
                         sustained_result_differences=outcomes, sustained_orders=orders, blocks=rows)


def contrasts(cells, reference):
    return [dict(instant=row[reference], once=row['once']) for row in cells]


def summarize(cells):
    defend = cells[:20]
    modes = {k: table(defend[i::len(WAVES)], DEFENSE) for i, k in enumerate(WAVES)}
    free = {}
    for name, data in zip(FFA, cells[20:], strict=True):
        free[name] = {'vs_'+base: table(contrasts([data], base), FREE) for base in BASES}
    return dict(defense=dict(overall=table(defend, DEFENSE), modes=modes),
                vs_previous=table(contrasts(defend, 'latch'), DEFENSE), ffa=free)


def paired(cells):
    result = {}
    use = [DEFENSE.index(k) for k in ENDPOINTS]
    for name in BASES:
        result['defense_'+name] = np.stack([(v['once']-v[name])[:, use] for v in cells[:20]])
        result['ffa_'+name] = np.stack([(v['once']-v[name])[:, FREE.index('points')] for v in cells[20:]])
    return result


def verify_pairs(data, paired_file=PAIRS):
    if sha256(paired_file.read_bytes()).hexdigest() != data['delta_sha256']:
        raise ValueError('unexpected endpoint file')
    result = {}
    with np.load(paired_file, allow_pickle=False) as z:
        for j, name in enumerate(BASES):
            ref = data['defense']['overall'] if name == 'instant' else data['vs_previous']
            row = ref['delta']['once']
            d = z['defense_'+name]
            f = z['ffa_'+name]
            if d.shape != (20, 512, len(ENDPOINTS)) or f.shape != (4, 4096):
                raise ValueError('missing pairs')
            seed = 1950000+20*j
            result['defense_'+name] = {k: consistent(d[:, :, i], row[k], seed+i)
                                       for i, k in enumerate(ENDPOINTS)}
            result['ffa_'+name] = {k: consistent(f[i:i+1], data['ffa'][k]['vs_'+name]['delta']['once']['points_pp'],
                                                  seed+10+i, pp=True)
                                   for i, k in enumerate(FFA)}
    return result


def run(dest=OUT):
    _, hashes = checked(dest)
    key = identity(hashes)
    status = json.loads((WORK/'formal.json').read_text())
    checks = json.loads(VERIFICATION.read_text())
    if (status['phase'] != 'completed' or status['completed'] != 72 or status['protocol'] != PROTOCOL
            or status['identity'] != key or status['archives'] != hashes or checks['archives'][0] != hashes[2]):
        raise ValueError('wrong study or unfinished run')
    batches, audit = collect(list(plans()), WORK/key/'formal', key)
    np.savez_compressed(PAIRS, **paired(batches))
    data = dict(protocol=PROTOCOL, identity=key, archives=hashes, checks_passed=checks['passed'],
                delta_sha256=sha256(PAIRS.read_bytes()).hexdigest(), **audit, **summarize(batches))
    data['decision'] = gates(data)
    data['review'] = verify_pairs(data)
    save(REPORT, data)
    return data


if __name__ == '__main__':
    evaluation = run()
    print(evaluation['decision'])
    print('gap', evaluation['defense']['overall']['delta']['once']['gap'])
    print('vs latch', evaluation['vs_previous']['delta']['once']['gap'])
