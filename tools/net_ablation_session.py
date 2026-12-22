"""Read a single static 0.7.4 arm's own diagnostics and check decision authority."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import (net_ablation as packages, net_ablation_per as a, net_arc_wire,
                   net_dual_wire, net_early_wire, net_fire_wire, net_house_wire,
                   net_housing_audit, net_raid_wire, net_session, project_data)


def guard(rows, arm):
    """Check observed outputs separately from DUC calls and finished production."""
    number = a.number(arm)
    options = changed = issued = sorted_rows = 0
    for row in rows:
        frame, code = row['frame'], row['raw'][13]
        if frame['kind'] == 1:
            continue
        if not number and any(frame[k] for k in ('changed','changes','issued')):
            raise ValueError('disabled arm changed a decision')
        if number != 3 and frame['win'] != frame['first']:
            raise ValueError('unauthorized row movement')
        if frame['kind'] == 3:
            issued += frame['changed'] * frame['count']
            continue
        if code not in (0, 1, 2):
            raise ValueError('unknown option')
        if not code:
            if number != 3 and frame['changed']:
                raise ValueError('unauthorized change outside an option')
            sorted_rows += frame['changed']
            continue
        s = frame['scores']
        x = frame['x']
        allow = (number == 3 and s[3] > s[2] or
                 not x[-1] and (number == 1 or number == 2 and s[3] > s[2]))
        if (frame['old'] != 4 or frame['first'] != 15 or frame['win'] != 15
                or x[2] < 4 or x[2] <= 2*x[3] or x[7] < 2
                or allow != (code == 2) or frame['changed'] != int(allow)
                or frame['want'] != (7 if allow else 4)):
            raise ValueError('observed arm disagrees with option')
        options += 1
        changed += allow
    return dict(eligible=options, option_changes=changed, sorted_rows=sorted_rows,
                changed_duc_receipts=issued, units_completed=None)


def summarize(raw, arm, models):
    previous, houses = net_house_wire.split(raw)
    result = net_session.summarize(previous, **models)
    if not houses or any(r['arm'] != a.number(arm) or r['seat'] != result['seat'] for r in houses):
        raise ValueError('missing or mismatched housing and arm trace')
    prev, _ = net_arc_wire.split(previous)
    prev, _ = net_early_wire.split(prev)
    prev, _, _ = net_raid_wire.split(prev)
    dual, _ = net_fire_wire.split(prev)
    decisions = guard(net_dual_wire.audit(dual, models['aux']), arm)
    audit, = net_housing_audit.summarize(houses)
    name, _ = packages.identity(arm)
    result.update(schema='ab.net.diagnostics.v2', tag=name, arm=arm,
                  sha256=sha256(raw).hexdigest(), bytes=len(raw), decisions=decisions,
                  housing=audit, short_retries=houses[-1]['retries']-houses[0]['retries'],
                  seconds=max(result['seconds'], houses[-1]['seconds']))
    return result


def run(path, arm, directory=None):
    label, _ = packages.identity(arm)
    return summarize(net_session.read(path, label), arm,
                     net_session.models(project_data.data_root(directory), net_session.ARC))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--arm', choices=a.ARMS, required=True)
    parser.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.trace, args.arm, args.data_dir), indent=2, allow_nan=False))
