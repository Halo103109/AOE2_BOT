"""Read-only offline inference from calibrated artifacts of one variant."""
from __future__ import annotations

from math import log

import numpy as np

from training.loop.protocol import digest, require

from .contract import NATURAL, phase
from .evaluate import draw_support, probabilities
from .inputs import REFUSED, encode, support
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

    def judge(self, examples):
        """(status, reasons, probabilities by seed). A refused frame has NaN instead of numbers.

        Comparison and final evaluation score exactly what this returns.
        """
        self.compatible(examples.manifest)
        first = self.artifacts[0]
        require(tuple(first['binding']['fields']['shared']) == examples.fields.shared
                and tuple(first['binding']['fields']['own']) == examples.fields.own, 'different context fields')
        x = encode(first['spec'], examples, first['view'])
        status, reasons = support(first['spec'], examples, first['view'])
        every = np.stack([probabilities(logits(n, x), a['temperature']) for n, a in zip(self.nets, self.artifacts)])
        every[:, np.array(status) == REFUSED] = np.nan
        return status, reasons, every

    def __call__(self, examples):
        status, reasons, every = self.judge(examples)
        first = self.artifacts[0]
        coverage, rows = first['binding']['coverage'], []
        for i, meta in enumerate(examples.meta):
            row = dict(match_id=meta['match'], tick=meta['tick'], hz=meta['hz'], perspective=meta['sides'][0],
                       status=status[i], reasons=reasons[i], probabilities=None, uncertainty=None,
                       calibrated=all(a['calibration'] is not None for a in self.artifacts),
                       draw_supported=draw_support(first['binding']),
                       # False without a frozen collection, None for an older model that never recorded one.
                       proof_bound=(first['binding']['proof'] is not None) if 'proof' in first['binding'] else None,
                       # How often training matches seen in this phase never reached a natural end.
                       unresolved=coverage['phases'][phase(meta)]['unresolved'],
                       synthetic=first['binding']['synthetic'])
            if status[i] != REFUSED:
                p = every[:, i].mean(0)
                row.update(probabilities=dict(zip(NATURAL, map(float, p))), uncertainty=dict(
                    entropy=float(-(p*np.log(np.maximum(p, 1.e-12))).sum()/log(len(NATURAL))),
                    seed_spread=float(np.ptp(every[:, i, 0])) if len(every) > 1 else None))
            rows.append(row)
        return rows
