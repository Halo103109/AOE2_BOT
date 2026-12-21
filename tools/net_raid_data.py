"""Validate scene observations twice and keep all final tests out of Colab."""
from hashlib import sha256
import json
import math

from tools import net_raid as raid, net_raid_job, project_data
from tools.net_retreat_data import snapshot
from training import net_raid as train, net_raid_vector


def observed(case):
    dx, dy = case['offset']
    d = case['d']
    return net_raid_vector.encode(unit=raid.UNIT[case['unit']], fort=raid.FORT[case['fort']],
                                  n=case['n'], crew=int(case['occupied']),
                                  reach=100*raid.prev.REACH[case['fort']], distance=d,
                                  worker_distance=round(math.hypot(dx, dy)),
                                  worker_to_fort=round(math.hypot(d-dx, dy)),
                                  army=case['army'], workers=case['workers'])


def load(paths, split, *, arc=False):
    if arc:
        from tools import net_arc as generator
        from tools.net_arc_data import observer
        from training.net_arc import arc_decode as decode
    else:
        generator, observer, decode = raid, observed, train.raid_decode
    if len(paths) != generator.SPLITS[split]:
        raise ValueError('incomplete raid panel')
    sources, rows = [], []
    for i, path in enumerate(paths):
        project_data.verify(path.parent)
        b = path.read_bytes()
        record = json.loads(b)
        generator.verify(record, split, i)
        if any(observer(row['case']) != row['x'] for row in record['rows']):
            raise ValueError('observed inputs differ from scene design')
        sources.append(dict(split=split, part=i, sha256=sha256(b).hexdigest()))
        rows.extend(record['rows'])
    raw = train.raid_serialize(rows)
    return rows, raw, decode(raw, split), sources


def prepare(paths, dest, *, arc=False):
    if set(paths) != {'train', 'valid'}:
        raise ValueError('train and validation only')
    dest.mkdir(parents=True, exist_ok=True)
    panels, sources = {}, []
    for k in ('train', 'valid'):
        _, raw, panels[k], pins = load(paths[k], k, arc=arc)
        sources.extend(pins)
        snapshot(dest / (k + '.bin'), raw)
    if set(map(tuple, panels['train']['x'])) & set(map(tuple, panels['valid']['x'])):
        raise ValueError('input overlap')
    job = net_raid_job.save(dest, arc=arc)
    meta = dict(schema='ab.arc.inputs.v1' if arc else 'ab.raid.inputs.v1',
                job=job, sources=sources, digest=train.digest(panels))
    snapshot(dest / 'sources.json', (json.dumps(meta, indent=2) + '\n').encode())
    return meta
