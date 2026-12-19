"""Exploratory fixed points with a full bank, no army and restricted production."""
import itertools
import json

import numpy as np

from training.campaign import EXP
from training.production import ACTIONS, from_file, pick, quantize

OUT = EXP/'per-v3/availability.json'


def cases():
    ready = np.array(list(itertools.product([0, 1], repeat=3)))
    allowed = np.array(list(itertools.product([0, 1], repeat=4)))[1:]
    mask = np.repeat(np.column_stack((allowed, np.ones(15))), 8, axis=0).astype(bool)
    raw = np.column_stack((np.full((120, 3), 999), np.zeros((120, 8)), np.tile(ready, (15, 1))))
    return raw, mask, allowed


def audit():
    raw, mask, allowed = cases()
    result = dict(n=len(raw), stock=999, per_subset=8, options=[
        [k for k, v in zip(ACTIONS, bits) if v] for bits in allowed])
    for name in ('campaign-v3', 'crowd-v1'):
        w = from_file(EXP/name/'policy.json')
        chosen = pick(raw, mask, quantize(w)).reshape(-1, 8)
        wait = (chosen == ACTIONS.index('wait')).sum(axis=1)
        result[name] = dict(waits=int(wait.sum()), waits_by_subset=wait.tolist())
    return result


if __name__ == '__main__':
    data = audit()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(data, indent=2)+'\n')
    print(data['campaign-v3'], data['crowd-v1'])
