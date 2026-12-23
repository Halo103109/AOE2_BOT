"""PyTorch learner for the masked policy, reference outcome and intervention scores.

The actor's scalar critic is a training baseline. Its weights are never used
as calibrated win probabilities. Updating the actor cannot move the reference
or the action evaluator. PyTorch is optional for simulator workers.
"""
from __future__ import annotations

from threading import RLock

import torch
from torch import nn
from torch.nn import functional as F

from .actions import ACTIONS, ACTIONS_ID
from .observation import FIELDS, HISTORY
from .protocol import OUTCOMES, digest, require

INIT_LOCK = RLock()
STATE = len(FIELDS)*HISTORY
N = len(ACTIONS)
SCHEMA = 'ab.loop.heads.v1'


def _block(width, n):
    return nn.Sequential(nn.Linear(STATE+N, width), nn.Tanh(), nn.Linear(width, n))


class Networks(nn.Module):
    def __init__(self, width=64, *, seed=0):
        super().__init__()
        require(type(width) is int and 2 <= width <= 512, 'invalid hidden width')
        self.width = width
        with INIT_LOCK, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = _block(width, N+1)
            self.reference = _block(width, len(OUTCOMES))
            self.intervention = _block(width, N)

    def forward(self, x, mask):
        require(x.ndim == 2 and x.shape[1] == STATE and mask.dtype == torch.bool
                and mask.shape == (len(x), N) and bool(mask[:, 0].all())
                and bool(torch.isfinite(x).all()), 'invalid observation or mask')
        z = torch.cat((x, mask.to(x.dtype)), dim=1)
        raw = self.actor(z)
        return dict(logits=raw[:, :N].masked_fill(~mask, -torch.inf),
                    critic=raw[:, N], reference=self.reference(z),
                    q=self.intervention(z).sigmoid().masked_fill(~mask, 0.))

    def outputs(self, batch, phase=None):
        device = next(self.parameters()).device
        x = torch.tensor([r['x'] for r in batch], device=device, dtype=torch.float32)
        mask = torch.tensor([r['mask'] for r in batch], device=device, dtype=torch.bool)
        return self(x, mask)

    def objective(self, phase, batch, *, epsilon=.2, entropy=.01, critic=.5):
        """Only one module receives gradients from each task."""
        device = next(self.parameters()).device

        def col(name, dtype=torch.float32):
            return torch.as_tensor([row[name] for row in batch], dtype=dtype, device=device)

        require(len(batch) > 0 and phase in ('clone', 'value', 'q', 'ppo'), 'empty or invalid loss')
        require(0 < epsilon < 1 and min(entropy, critic) >= 0, 'invalid PPO constants')
        width = max(len(row['mask']) for row in batch)
        mask = torch.tensor([list(row['mask'])+[False]*(width-len(row['mask'])) for row in batch],
                            device=device, dtype=torch.bool)
        out = self.outputs(batch, phase)
        w = torch.as_tensor([r.get('weight', 1.) for r in batch], device=device, dtype=torch.float32)
        require(bool(torch.isfinite(w).all() and (w > 0).all()), 'invalid sample weight')
        if phase == 'value':
            y = torch.tensor([OUTCOMES.index(r['target']) for r in batch], device=device)
            terms = F.cross_entropy(out['reference'], y, reduction='none')
        else:
            action = col('expert' if phase == 'clone' else 'action', torch.long)
            require(bool(((action >= 0) & (action < mask.shape[1])).all()) and
                    bool(mask.gather(1, action[:, None]).all()), 'illegal label')
            if phase == 'q':
                y = col('score')
                require(bool(((y >= 0) & (y <= 1)).all()), 'invalid score')
                pred = out['q'].gather(1, action[:, None]).squeeze(1)
                terms = (pred-y).square()
                # The Q loss must distinguish actions at a fixed start. Group
                # members can land in different minibatches. Re-score all
                # sampled siblings on this same state, leaving unsampled
                # actions out of both means. Each term keeps its family weight.
                if any('siblings' in r for r in batch):
                    pick = torch.tensor([[i in r['siblings'] for i in range(width)] for r in batch],
                                        device=device, dtype=torch.bool)
                    require(bool(((pick.sum(1) >= 2) & ~(pick & ~mask).any(1)).all()),
                            'bad sibling selection')
                    center = (out['q']*pick).sum(1)/pick.sum(1)
                    terms = terms + (pred-center-col('relative_score')).square()
                if 'q_logits' in out:
                    labels = torch.tensor([OUTCOMES[:3].index(r['target']) for r in batch], device=device)
                    logits = out['q_logits'][torch.arange(len(batch), device=device), action]
                    terms = terms + F.cross_entropy(logits, labels, reduction='none')
            elif phase == 'clone':
                terms = F.cross_entropy(out['logits'], action, reduction='none')
            else:
                old = col('probability')
                require(bool(((old > 0) & (old <= 1)).all()), 'invalid behavior probability')
                policy = torch.distributions.Categorical(logits=out['logits'])
                ratio = policy.log_prob(action).exp()/old
                advantage = col('advantage')
                gain = torch.minimum(ratio*advantage, ratio.clamp(1-epsilon, 1+epsilon)*advantage)
                terms = -gain-entropy*policy.entropy()+critic*(out['critic']-col('return')).square()
        # Dataset weights average one globally. Do not normalize per
        # minibatch: a one-row batch would erase all family reweighting.
        loss = (terms*w).mean()
        require(bool(torch.isfinite(loss)), 'non-finite objective')
        return loss

    def export(self, reference, *, phases=(), temperature=1.):
        require(isinstance(reference, str) and reference and .05 <= temperature <= 20,
                'need a named reference population and finite temperature')
        return dict(schema=SCHEMA, reference=reference, width=self.width, phases=sorted(set(phases)),
                    actions=ACTIONS_ID, input=digest([FIELDS, HISTORY]), temperature=temperature,
                    tensors={k: t.detach().cpu().tolist() for k, t in self.state_dict().items()})

    @classmethod
    def restore(cls, spec):
        from .predict import validate
        validate(spec)
        net = cls(spec['width'])
        net.load_state_dict({k: torch.tensor(t, dtype=torch.float32) for k, t in spec['tensors'].items()},
                            strict=True)
        return net
