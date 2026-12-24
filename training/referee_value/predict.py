"""Read-only offline inference from calibrated artifacts of one variant."""
from __future__ import annotations

from math import log

import numpy as np

from training.loop.protocol import digest, require

from .contract import NATURAL, phase
from .evaluate import probabilities
from .inputs import encode, novelty
from .model import logits, restore


class Predictor:
    """One artifact per initial seed. Their spread is reported, not hidden in the mean."""
    def __init__(self, artifacts):
        require(artifacts, 'no referee model')
        self.nets = [restore(a) for a in artifacts]
        shared = [digest({k: a[k] for k in ('architecture', 'view', 'width', 'spec', 'binding')}) for a in artifacts]
        require(len(set(shared)) == 1 and len({a['seed'] for a in artifacts}) == len(artifacts),
                'models are not seeds of one variant')
        self.artifacts = artifacts

    def compatible(self, manifest):
        want, have = self.artifacts[0]['binding']['identity'], manifest.identity()
        differing = sorted(k for k in want if want[k] != have.get(k))
        require(not differing, 'package differs from the training data: '+', '.join(differing))

    def probs(self, examples):
        first = self.artifacts[0]
        x = encode(first['spec'], examples, first['view'])
        return np.stack([probabilities(logits(n, x), a['temperature']) for n, a in zip(self.nets, self.artifacts)])

    def __call__(self, examples):
        self.compatible(examples.manifest)
        first = self.artifacts[0]
        coverage = first['binding']['coverage']
        require(tuple(first['binding']['fields']['shared']) == examples.fields.shared
                and tuple(first['binding']['fields']['own']) == examples.fields.own, 'different context fields')
        every, rows = self.probs(examples), []
        for i, (meta, new) in enumerate(zip(examples.meta, novelty(first['spec'], examples, first['view']))):
            p = every[:, i].mean(0)
            row = dict(match_id=meta['match'], tick=meta['tick'], hz=meta['hz'], perspective=meta['sides'][0],
                       status='unsupported' if new['unsupported'] else 'out-of-range' if new['unusual'] else 'ok',
                       reasons=new['unsupported'] or new['unusual'], probabilities=None, uncertainty=None,
                       calibrated=all(a['calibration'] is not None for a in self.artifacts),
                       draw_supported=coverage['draw_families'] > 0,
                       # How often training matches seen in this phase never reached a natural end.
                       unresolved=coverage['phases'][phase(meta)]['unresolved'],
                       synthetic=first['binding']['synthetic'])
            if not new['unsupported']:
                row.update(probabilities=dict(zip(NATURAL, map(float, p))), uncertainty=dict(
                    entropy=float(-(p*np.log(np.maximum(p, 1.e-12))).sum()/log(len(NATURAL))),
                    seed_spread=float(np.ptp(every[:, i, 0])) if len(every) > 1 else None))
            rows.append(row)
        return rows
