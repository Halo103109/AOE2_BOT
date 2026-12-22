"""Recreate 0.7.5 training-set diagnostics and the frozen validation decision."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from tools import net_fork_alias, net_fork_report as audit, net_fork_trade


def directions(plan):
    rows, source = audit.source.read(plan, splits=('train',))
    report = dict(schema='ab.fork.training-signs.v1', source=source,
                  grouping='distinct opening ids, within mode', coverage={}, directions={})
    for mode in audit.source.MODES:
        group = [r for r in rows if r['mode'] == mode]
        report['coverage'][mode] = net_fork_alias.summarize(group)
        report['directions'][mode] = net_fork_trade.summarize(group)
    return report


def validation(rows, model, threshold):
    if not rows or any(r['split'] != 'valid' for r in rows):
        raise ValueError('expected the held-back validation panel only')
    group = audit.comparison(rows, model, threshold)
    decisions = [audit._choose(model, r['x']) for r in rows]
    added = sum(d and not r['rule'] for d, r in zip(decisions, rows))
    vetoed = sum(not d and r['rule'] for d, r in zip(decisions, rows))
    return dict(groups=group['groups'], orders=len(rows), changes=group['changes'],
                added=added, vetoed=vetoed,
                deltas={k: dict(base_changes=v['changes'], mean=v['mean'])
                        for k, v in group['contrasts'].items()})


def selection(plan):
    folder = plan.parent.parent/'training'/audit.job.STUDY
    if not (folder/'frozen.json').is_file():
        raise ValueError('freeze the choice and build its observer first')
    frozen, dev, model = audit.freeze(plan)
    valid = [r for r in dev if r['split'] == 'valid']
    checks = {mode: validation([r for r in valid if r['mode'] == mode], model, frozen['threshold'])
              for mode in audit.source.MODES}
    checks['pooled'] = validation(valid, model, frozen['threshold'])
    if not math.isclose(checks['pooled']['deltas']['rule']['mean'],
                        frozen['selected']['gain_vs_rule'], abs_tol=1.e-9):
        raise ValueError('frozen selection and paired exchange disagree')
    package = json.loads((folder/'package.json').read_bytes())
    if (package['job'] != frozen['job'] or package['model_sha256'] != frozen['files']['model.json']
            or package['scorer_sha256'] != frozen['xs_sha256'] or package['new_order_authority'] is not False):
        raise ValueError('observer does not match the frozen candidate')

    def digest(name):
        return sha256((folder/name).read_bytes()).hexdigest()

    return dict(schema='ab.fork.frozen-summary.v1', job=frozen['job'], selection=frozen,
                training=json.loads((folder/'summary.json').read_bytes()), package=package,
                train_valid_digest=audit.job.checksum(audit.job.panels(folder)),
                freeze_sha256=digest('frozen.json'), notebook_sha256=digest('net_075.ipynb'),
                log_sha256=digest('log.txt'), validation=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('report', choices=('directions', 'selection'))
    args = parser.parse_args()
    run = directions if args.report == 'directions' else selection
    print(json.dumps(run(args.plan), sort_keys=True, indent=2, allow_nan=False))
