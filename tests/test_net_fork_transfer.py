"""Replay the frozen raw observations through the generated bridge without launching DE."""
from collections import Counter
import json
from pathlib import Path
import unittest

from tests.test_net_fork_per import network, run, ROUNDING
from tools import net_decode, net_fork, net_fork_per as per, net_fork_shadow as host
from tools import net_fork_xs as xs


def compare(model, rows):
    totals = Counter()
    for r in rows:
        x = r['x']
        if net_fork.encode(r['raw']) != x:
            raise ValueError('stale bins')
        y = net_decode.score(model, x)
        for fn in ROUNDING.values():
            goals, calls = run(r['raw'], model, nearest=fn)
            if (calls != [(x,1)] or [goals[g] for g in xs.SCORES] != y
                    or goals[xs.ACK] != 2 or goals[per.VALID] != 1
                    or goals[per.ADVICE] != int(y[3] > y[2])):
                raise ValueError('bridge response differs from frozen scorer')
        totals.update(observations=1, emulated_calls=len(ROUNDING), ties=int(y[3]==y[2]),
                      recommends_switch=int(y[3]>y[2]))
    if not totals:
        raise ValueError('expected observed orders')
    return totals


def verify(plan, release):
    from tools import net_fork_report as audit
    folder = plan.parent.parent/'training'/audit.job.STUDY
    if not (folder/'frozen.json').is_file():
        raise ValueError('first freeze development selection')
    selected, dev, model = audit.freeze(plan)
    receipt = json.loads((folder/'package.json').read_bytes())
    archive = (release/(host.MOD+'.zip')).read_bytes()
    parts = host.xs_archive.read_zip(archive, host.NAME)
    ai, script = parts[host.NAME+'.per'], parts[host.NAME+'.xs']
    code = host.parent.lines(xs.render(model))
    if (host.parent.sha(archive) != receipt['zip_sha256'] or receipt['job'] != selected['job']
            or receipt['new_order_authority'] is not False or not script.startswith(code)
            or ai.count(host.layout()[1]) != 1 or host.parent.sha(ai) != receipt['per_sha256']
            or host.parent.sha(script) != receipt['xs_sha256']
            or receipt['model_sha256'] != selected['files']['model.json']
            or receipt['scorer_sha256'] != selected['xs_sha256']):
        raise ValueError('archive or receipt changed')
    decoded = xs.decode(script[:len(code)].decode('ascii').replace('\r\n','\n'))
    if model != decoded:
        raise ValueError('packaged weights differ from frozen candidate')
    test, metadata = audit.source.read(plan, splits=('test',))
    counts = {s: compare(decoded, [r for r in dev+test if r['split'] == s])
              for s in ('train','valid','test')}
    return dict(schema='ab.fork.transfer.v1', job=selected['job'], test=metadata['index'],
                zip_sha256=receipt['zip_sha256'], scorer_sha256=selected['xs_sha256'],
                model_sha256=receipt['model_sha256'], prior_rules=receipt['prior_rules'],
                rules=receipt['inventory']['rules'], direct_orders=receipt['direct_orders'],
                counts=counts, rounding=list(ROUNDING), decision_differences=0,
                authority=receipt['authority'], tested_in_game=False,
                scope='offline bridge emulation and decoded integer comparison, no engine execution')


class Transfer(unittest.TestCase):
    def test_ties_keep_and_saturated_feature(self):
        rows = []
        for n in (0, 2, 15, 110):
            raw = [n,0,0,3,0,1,111,26,70,-3,0,1103]
            rows.append(dict(raw=raw,x=net_fork.encode(raw)))
        score = compare(network(weights=[(3,0,1)]), rows)
        self.assertEqual(score, dict(observations=4, emulated_calls=12, ties=1, recommends_switch=3))
        rows[0]['x'][0] = 5
        with self.assertRaises(ValueError):
            compare(network(), rows)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('release', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.plan, args.release), indent=2))
