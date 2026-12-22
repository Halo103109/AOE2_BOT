"""After selection only, test advice sensitivity on seven legacy H/I opportunities."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from tools import net_fork, net_fork_batch, net_fork_job, net_fork_envelope, net_fork_overlap
from tools import net_session as session
from training.net_fork_panel import checksum

OPTIONS = Path(__file__).resolve().parents[1]/'experiments/teachers/ab-net-071-options.json'


def _require(test, why):
    if not test:
        raise ValueError(why)


def join(match, observations, orders):
    """Use seat, action and serial. Multiple orders can share a second and call."""
    actual = [r for r in orders if r['active'] == 1 and r['original'] == 4 and r['unit'] == 7]
    _require(len(actual) == match['option_redirect'] == len(match['records']), 'changed actions')
    result = []
    for ref, order in zip(match['records'], actual, strict=True):
        rows = [r for r in observations if r['serial'] == order['order_serial'] and
                r['seat'] == order['seat'] == match['seat']]
        _require(len(rows) == 1, 'missing or ambiguous legacy order')
        r = rows[0]
        values = r['raw'][:9]
        bins = net_fork.encode(values+[0, 0, r['seconds']])
        _require(ref['advice'] == 'redirect' and ref['outcome'] == 'receipt' and
                 (r['kind'], r['hostile'], r['civ']) == (1, 1, 7)
                 and ref['calls'] == order['calls'] and r['seconds'] == order['seconds'] == ref['seconds']
                 and values[6:] == [order[k] for k in ('food','wood','gold')]
                 and bins[:5] == [ref['x'][j] for j in (2,3,6,7,5)], 'order fields disagree')
        # The selected building queue is not the total across all producers.
        bins[9:11] = [None, None]
        result.append(dict(version=match['ver'], seat=r['seat'], serial=r['serial'],
                           seconds=r['seconds'], observed=values, partial=bins))
    return result


def history(root):
    prior = json.loads(OPTIONS.read_bytes())
    out = []
    for meta, tag in zip(prior['matches'], (session.EARLY, session.ARC), strict=True):
        kind, _ = session.FORMATS[tag]
        data = []
        for folder in (root/'matches').glob('*-'+kind+'-*'):
            blob = session.read(folder/'result.json', tag)
            if sha256(blob).hexdigest() == meta['sha256']:
                data.append(blob)
        _require(len(data) == 1, 'expected one matching local telemetry archive')
        raw = data[0]
        if tag == session.ARC:
            raw, _ = session.net_arc_wire.split(raw)
        base, obs = session.net_early_wire.split(raw)
        _, _, orders = session.net_raid_wire.split(base)
        out.extend(join(meta, obs, orders))
    _require(len(out) == 7, 'unexpected historical cohort size')
    return out


def compare(model, train_x, known):
    features = net_fork_batch.FIELDS
    matches = net_fork_overlap.summarize(train_x, [x['partial'] for x in known])
    rows = []
    for sample, support in zip(known, matches, strict=True):
        result = net_fork_envelope.summarize(model, sample['observed'], sample['seconds'])
        row = {k: sample[k] for k in ('version','seat','serial','seconds')}
        rows.append(dict(row, envelope=result, support=support))
    return dict(rows=rows, features=features, unknown=features[9:11],
                decisions=dict(Counter(r['envelope']['decision'] for r in rows)),
                prior_skirm=sum(r['observed'][1] > 0 for r in known),
                clipped_bow=sum(r['observed'][0] > 15 for r in known),
                outside=sum(bool(r['support']['outside']) for r in rows),
                exact=sum(r['support']['matches'] > 0 for r in rows))


def evaluate(root):
    folder = root/'training'/net_fork_job.STUDY
    frozen = json.loads((folder/'frozen.json').read_bytes())
    raw = (folder/'model.json').read_bytes()
    sources = json.loads((folder/'sources.json').read_bytes())
    dev = net_fork_job.panels(folder)
    _require(frozen['schema'] == 'ab.fork.selection.v1' and
             frozen['files']['model.json'] == sha256(raw).hexdigest()
             and sources['job'] == frozen['job'] and sources['digest'] == checksum(dev)
             and sources['sources'] == frozen['input'], 'unmatched model or panels')
    result = compare(json.loads(raw), dev['train']['x'].tolist(), history(root))
    return dict(result, schema='ab.fork.history.v1', job=frozen['job'],
                model_sha256=sha256(raw).hexdigest(), options_sha256=sha256(OPTIONS.read_bytes()).hexdigest(),
                scope='Sensitivity only. No action by this model, no training or payoff from DE.')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    print(json.dumps(evaluate(p.parse_args().root), sort_keys=True, indent=2))
