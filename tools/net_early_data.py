"""Check full mirrored production panels. Only train and validation can reach Colab."""
from hashlib import sha256
import json

from tools import net_early as early, net_early_job, project_data
from tools.net_retreat_data import snapshot
from training import net_early as train


def load(paths, split):
    if len(paths) != early.SPLITS[split]:
        raise ValueError('incomplete early panel')
    sources, rows = [], []
    for i, path in enumerate(paths):
        project_data.verify(path.parent)
        b = path.read_bytes()
        record = json.loads(b)
        early.verify(record, split, i)
        sources.append(dict(split=split, part=i, sha256=sha256(b).hexdigest()))
        rows.extend(record['rows'])
    raw = train.early_serialize(rows)
    return rows, raw, train.early_decode(raw, split), sources


def prepare(paths, dest):
    if set(paths) != {'train', 'valid'}:
        raise ValueError('train and validation only')
    dest.mkdir(parents=True, exist_ok=True)
    panels, sources = {}, []
    for k in ('train', 'valid'):
        _, raw, panels[k], pins = load(paths[k], k)
        sources.extend(pins)
        snapshot(dest / (k + '.bin'), raw)
    if set(map(tuple, panels['train']['x'][::32, :6])) & set(map(tuple, panels['valid']['x'][::32, :6])):
        raise ValueError('input overlap')
    job = net_early_job.save(dest)
    meta = dict(schema='ab.early.inputs.v1', job=job, sources=sources, digest=train.digest(panels))
    snapshot(dest / 'sources.json', (json.dumps(meta, indent=2) + '\n').encode())
    return meta
