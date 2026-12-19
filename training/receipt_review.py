"""Rebuild paired contrasts and test sensitivity to excluding any one class of starts."""
import json

import numpy as np

from training.lines import GROUPS
from training.receipt import PROTOCOL, plans
from training.receipt_eval import FFA, PAIRS, REPORT, VERIFICATION, gates, verify_pairs
from training.series_check import save
from training.waves import WAVES
from training.waves_eval import difference
from training.zip_review import ENDPOINTS

REVIEW = REPORT.with_name('receipt-sensitivity.json')


def sensitivity(d):
    """One cell = one economy and arrival pattern. Retain every opponent within the pair."""
    if d.shape != (len(GROUPS)*len(WAVES), 512) or not np.isfinite(d).all():
        raise ValueError('incomplete defense strata')
    panels = {}
    for dim, keys in enumerate((GROUPS, WAVES)):
        column = np.indices((len(GROUPS), len(WAVES)))[dim].ravel()
        for i, label in enumerate(keys):
            panels[label] = dict(only=difference(list(d[column == i])),
                                 without=difference(list(d[column != i])))
    return panels


def review(data, path=PAIRS):
    if data['protocol'] != PROTOCOL or gates(data) != data['decision']:
        raise ValueError('wrong decision or plan')
    for expected, block in zip(plans(), data['blocks'], strict=True):
        if any(block[k] != v for k, v in expected.items()):
            raise ValueError('changed comparison')
    test = json.loads(VERIFICATION.read_text())
    if not test['passed'] or data['archives'][-1] != test['archives'][0]:
        raise ValueError('unverified candidate')
    if verify_pairs(data, path) != data['review']:
        raise ValueError('paired review changed')
    with np.load(path, allow_pickle=False) as z:
        once = z['defense_instant']
        added = z['defense_latch']
        # Same starting positions and opponents. Subtract within each pair, before computing intervals.
        latch = once-added
        modes = data['defense']['modes']
        overall = data['defense']['overall']
        for key, values in [('latch', latch), ('once', once)]:
            for j, metric in enumerate(ENDPOINTS):
                for rows, field in [(values, overall)]+[
                        (values[i::len(WAVES)], modes[mode]) for i, mode in enumerate(WAVES)]:
                    check = difference(list(rows[:, :, j]))
                    wanted = field['delta'][key][metric]
                    np.testing.assert_allclose([check['delta'], *check['ci95']],
                                               [wanted['delta'], *wanted['ci95']], atol=1.01e-5, rtol=0)
                    mean = field['means'][key][metric]-field['means']['instant'][metric]
                    if abs(mean-check['delta']) > 6.1e-6:
                        raise ValueError('inconsistent group means')
        free = z['ffa_instant']-z['ffa_latch']
        direct = {k: difference([free[i]*100]) for i, k in enumerate(FFA)}
        for k in FFA:
            table = data['ffa'][k]
            means = [table['vs_'+m]['means'] for m in ('instant', 'latch')]
            if means[0]['once'] != means[1]['once']:
                raise ValueError('different third arm')
            change = means[1]['instant']['points']-means[0]['instant']['points']
            if abs(change*100-direct[k]['delta']) > .000106:
                raise ValueError('inconsistent three-player result')
        return dict(pairs=data['delta_sha256'], exploratory=True,
                    gap={k: sensitivity(v[:, :, 0]) for k, v in
                         [('056_vs_055', latch), ('057_vs_055', once), ('057_vs_056', added)]},
                    ffa_056_vs_055_pp=direct)


if __name__ == '__main__':
    output = review(json.loads(REPORT.read_text()))
    save(REVIEW, output)
    for key, panel in output['gap'].items():
        estimates = [p['without']['delta'] for p in panel.values()]
        print(key, min(estimates), max(estimates))
