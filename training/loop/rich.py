"""Structured seat encoders and variable-size candidate scoring.

The same observation contract is used by all three modules. Each owns its
parameters and training vocabulary. Changing pi never recalibrates V. A
candidate index addresses an order batch; no index enters a learned feature.
"""
from __future__ import annotations

from copy import deepcopy
from math import isfinite

import torch
from torch import nn

from .networks import INIT_LOCK, Networks
from .protocol import OUTCOMES, digest, require
from .representation import CHANNELS, GRID, SCHEMA_ID, SETS, TABLES, schema, validate as check_seat

SCHEMA = 'ab.loop.structured.v2'
COMPONENTS = ('actor', 'reference', 'intervention')
TAG_SIZE = 8


def vocabulary(rows):
    """Build only from the permitted training split. 0 absent, 1 unknown."""
    return sorted({v for r in rows for table in r['state']['tables'].values()
                   for _, tags in table for v in tags if v})


def _check_words(words):
    require(isinstance(words, list) and len(words) <= 100000 and all(
        type(w) is str and 0 < len(w) <= 256 for w in words) and sorted(set(words)) == words,
        'invalid category vocabulary')


def _batch(rows, device):
    require(rows, 'empty observation list')
    states = [r['state'] for r in rows]
    size = max(len(r['mask']) for r in rows)
    for r in rows:
        require(r['state']['schema'] == SCHEMA_ID
                and r['state']['choices'] == [k for k, ok in enumerate(r['mask']) if ok]
                and r['mask'][0] and len(r['state']['tables']['options']) == sum(r['mask']),
                'bad action descriptor alignment')
    groups = {}
    for key, table in TABLES.items():
        parts = [s['tables'][key] for s in states]
        lengths = [len(p) for p in parts]
        length = max(1, max(lengths))
        padding = [[0.]*len(table.columns), ['']*len(table.tags)]
        flat = [entry for p in parts for entry in p+[padding]*(length-len(p))]
        nums, tags = zip(*flat, strict=True)
        num = torch.tensor(nums, device=device, dtype=torch.float32).view(len(rows), length, -1)
        mask = torch.arange(length, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        groups[key] = num, tags, mask
    grid = torch.tensor([s['map'] for s in states], device=device, dtype=torch.float32)
    return (groups, grid.reshape(len(rows), len(CHANNELS), GRID, GRID),
            torch.tensor([list(r['mask'])+[False]*(size-len(r['mask'])) for r in rows],
                         device=device, dtype=torch.bool))


class Encoder(nn.Module):
    def __init__(self, w, words):
        super().__init__()
        _check_words(words)
        self.index = {word: code for code, word in enumerate(words, 2)}
        self.symbols = nn.Embedding(2+len(words), TAG_SIZE, padding_idx=0)
        self.projections = nn.ModuleDict({key: nn.Sequential(
            nn.Linear(len(t.columns)+TAG_SIZE*len(t.tags), w), nn.SiLU(), nn.Linear(w, w))
            for key, t in TABLES.items()})
        self.temporal = nn.GRU(w, w, batch_first=True)
        self.spatial = nn.Sequential(nn.Conv2d(len(CHANNELS), w//2, 3, padding=1),
                                     nn.SiLU(), nn.Conv2d(w//2, w, 3, stride=2, padding=1),
                                     nn.SiLU(), nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                                     nn.Linear(4*w, w))
        self.attend = nn.ModuleDict({k: nn.Linear(w, 1) for k in (*SETS, 'options')})
        size = (3+2*(len(SETS)+1))*w+len(SETS)+1
        self.fuse = nn.Sequential(nn.Linear(size, w*2), nn.LayerNorm(w*2), nn.SiLU(),
                                  nn.Linear(w*2, w), nn.LayerNorm(w))

    def _project(self, key, records):
        values, tokens, mask = records
        indices = [[self.index.get(word, 1) if word else 0 for word in row] for row in tokens]
        encoded = self.symbols(torch.tensor(indices, dtype=torch.long, device=values.device))
        inputs = torch.cat([values, encoded.reshape(values.size(0), values.size(1), -1)], dim=2)
        return self.projections[key](inputs), mask

    def forward(self, groups, grid):
        context = self._project('context', groups['context'])[0].squeeze(1)
        history, valid = self._project('history', groups['history'])
        result, _ = self.temporal(history)
        lengths = valid.sum(1)
        latest = result[torch.arange(len(lengths), device=grid.device), lengths-1]
        vectors = [context, latest, self.spatial(grid)]
        for key in (*SETS, 'options'):
            values, mask = self._project(key, groups[key])
            n = mask.sum(1, keepdim=True)
            logits = self.attend[key](values).squeeze(-1).masked_fill(~mask, -1.e8)
            weights = logits.softmax(1)*mask
            pooled = torch.bmm(weights[:, None, :], values).squeeze(1)
            maximum = values.masked_fill(~mask[:, :, None], -1.e8).amax(1)
            vectors.extend([pooled, torch.where(n > 0, maximum, 0.), torch.log1p(n.float())])
            if key == 'options':
                candidates, legal = values, mask
        return self.fuse(torch.cat(vectors, dim=1)), candidates, legal


class Head(nn.Module):
    def __init__(self, name, w, words):
        super().__init__()
        self.name = name
        self.encode = Encoder(w, words)
        if name == 'reference':
            self.outcomes = nn.Linear(w, len(OUTCOMES))
        else:
            # The candidate-specific interaction matters. An additive scalar
            # depending only on the state cancels in a softmax over actions.
            self.compare = nn.Sequential(nn.Linear(3*w, w), nn.SiLU(),
                                         nn.Linear(w, 1 if name == 'actor' else 3))
            if name == 'actor':
                self.baseline = nn.Linear(w, 1)

    def forward(self, packed):
        groups, grid, mask = packed
        z, options, valid = self.encode(groups, grid)
        if self.name == 'reference':
            return dict(reference=self.outcomes(z))
        context = z[:, None, :].expand_as(options)
        values = self.compare(torch.cat([context, options, context*options], dim=2))
        if self.name == 'actor':
            scores = torch.zeros_like(mask, dtype=values.dtype).masked_scatter(mask, values[valid])
            return dict(logits=scores.masked_fill(~mask, -torch.inf), critic=self.baseline(z).squeeze(-1))
        # Q is conditional on natural resolution. Its W/D/L distribution
        # distinguishes a certain draw from a risky even wager.
        by_outcome = values.new_zeros((*mask.shape, 3))
        by_outcome[mask] = values[valid]
        p = by_outcome.softmax(-1)
        return dict(q=(p[..., 0]+.5*p[..., 1]).masked_fill(~mask, 0.), q_logits=by_outcome)


class Structured(Networks):
    """Independent heads. Task losses and export policy match the small baseline."""
    def __init__(self, width, words, *, seed=0):
        nn.Module.__init__(self)
        require(type(width) is int and 8 <= width <= 256, 'invalid structured width')
        if isinstance(words, list):
            words = {k: words for k in COMPONENTS}
        require(set(words) == set(COMPONENTS), 'wrong vocabularies')
        self.words, self.width = deepcopy(words), width
        with INIT_LOCK, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for name in COMPONENTS:
                setattr(self, name, Head(name, width, words[name]))

    def forward(self, rows, phase=None):
        require(phase in (None, 'value', 'q', 'clone', 'ppo'), 'unknown task')
        packed = _batch(rows, next(self.parameters()).device)
        out = {}
        if phase in (None, 'clone', 'ppo'):
            out.update(self.actor(packed))
        if phase in (None, 'value'):
            out.update(self.reference(packed))
        if phase in (None, 'q'):
            out.update(self.intervention(packed))
        return out

    def outputs(self, batch, phase=None):
        return self(batch, phase)

    def export(self, reference, *, phases=(), temperature=1.):
        require(isinstance(reference, str) and reference and .05 <= temperature <= 20,
                'missing reference or invalid temperature')
        return dict(schema=SCHEMA, features=SCHEMA_ID, layout=schema(), reference=reference, width=self.width,
                    phases=sorted(set(phases)), temperature=temperature, vocab=deepcopy(self.words),
                    tensors={k: t.detach().cpu().tolist() for k, t in self.state_dict().items()})

    @classmethod
    def restore(cls, spec):
        require(spec['schema'] == SCHEMA and spec['features'] == SCHEMA_ID and digest(spec['layout']) == SCHEMA_ID and
                isinstance(spec['reference'], str) and spec['reference']
                and .05 <= spec['temperature'] <= 20 and
                set(spec['phases']) <= {'clone', 'ppo', 'value', 'q'}, 'incompatible structured model')
        net = cls(spec['width'], spec['vocab'])
        params = net.state_dict()
        require(set(spec['tensors']) == set(params), 'wrong tensor names')
        weights = {}
        for name, p in params.items():
            v = torch.tensor(spec['tensors'][name], dtype=torch.float32)
            require(v.shape == p.shape and bool(torch.isfinite(v).all()), 'invalid parameter tensor')
            weights[name] = v
        net.load_state_dict(weights)
        return net


class StructuredScorer:
    """Inference only. CPU by default, batchable for Colab evaluation."""
    def __init__(self, spec, device='cpu'):
        self.net = Structured.restore(spec).to(device).eval().requires_grad_(False)
        self.temperature = spec['temperature']
        self.phases = frozenset(spec['phases'])
        self.sha256 = digest(spec)

    def __deepcopy__(self, memo):
        return self

    @torch.inference_mode()
    def value_logits(self, rows):
        """Use the same reference head and tensor precision as deployment."""
        for r in rows:
            check_seat(r['state'], r['mask'])
        logits = self.net(rows, phase='value')['reference']
        require(bool(torch.isfinite(logits).all()), 'non-finite reference logits')
        return logits

    @staticmethod
    @torch.inference_mode()
    def value_probabilities(logits, temperature):
        return (logits/temperature).softmax(-1).cpu().tolist()

    @torch.inference_mode()
    def many(self, rows):
        for r in rows:
            check_seat(r['state'], r['mask'])
        z = self.net(rows)
        probs = z['logits'].softmax(-1).cpu().tolist()
        value = self.value_probabilities(z['reference'], self.temperature)
        critic = z['critic'].cpu().tolist()
        q = z['q'].cpu().tolist()
        dist = z['q_logits'].softmax(-1).cpu().tolist()
        result = []
        for i, r in enumerate(rows):
            require(all(isfinite(v) for v in [*probs[i], *value[i], critic[i], *q[i]]),
                    'non-finite structured inference')
            n = len(r['mask'])
            action = [v if ok else None for v, ok in zip(q[i][:n], r['mask'], strict=True)]
            q_wdl = [v if ok else None for v, ok in zip(dist[i][:n], r['mask'], strict=True)]
            result.append(dict(pi=probs[i][:n], critic=critic[i], v=value[i], q=action, q_wdl=q_wdl))
        return result

    def infer(self, x, mask, *, state=None):
        require(state is not None, 'structured inference requires a seat observation')
        return self.many([dict(state=state, mask=mask)])[0]
