"""Seal the local paired simulations and produce no hidden-roster input columns."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools import net_capture, net_decode, net_drill as d
from training import net_choice as study


def make_part(index, home, name, model):
    rows, sources = [], []
    for part in range(d.SPLITS[name]):
        item = json.loads((index / f'{name}-{part}.json').read_bytes())
        path = Path(item['path']).resolve(strict=True)
        if not path.is_relative_to((home / 'data/simulations').resolve()) or path.name != 'result.json':
            raise ValueError('outside simulation store')
        d.project_data.verify(path.parent)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('wrong source hash')
        record = json.loads(raw)
        d.verify(record, name, part)
        rows.extend(record['rows'])
        sources.append(item['sha256'])
    blob = study.compact(rows, lambda x: net_decode.score(model, x))
    data = study.expand(blob, name)
    if (len(data['x']) != study.NAMES[name] * study.SAMPLES
            or not np.array_equal(data['targets'][::study.SAMPLES, 0],
                                  [r['paired'] for r in rows])):
        raise ValueError('lossy sample packing')
    return blob, data, sources


def prepare(home, folder, index):
    model = net_capture.read_wide(home / 'data/training/ab-net-066-v1/model.json')
    folder.mkdir(exist_ok=True, parents=True)
    summary = {}
    for name in study.NAMES:
        blob, data, sources = make_part(index, home, name, model)
        path, array = folder / f'{name}.bin', folder / f'{name}.npz'
        if not path.exists():
            path.write_bytes(blob)
        if path.read_bytes() != blob:
            raise ValueError('previous study changed')
        if not array.exists():
            np.savez_compressed(array, **data)
        with np.load(array, allow_pickle=False) as items:
            if (set(data) != set(items)
                    or any(not np.array_equal(items[k], data[k]) for k in data)):
                raise ValueError('array mismatch')
        summary[name] = dict(rows=len(data['x']), rosters=len(blob) // study.ROW.size,
                             input_sha256=sha256(blob).hexdigest(), samples=study.digest({name: data}),
                             simulations=sources)
    path = folder / 'sources.json'
    if not path.exists():
        path.write_text(json.dumps(summary, sort_keys=True, indent=2) + '\n', encoding='utf8')
    if json.loads(path.read_bytes()) != summary:
        raise ValueError('source identity changed')
    return summary
