"""Two seat-symmetric outcome models: a readable linear one and a small shared encoder.

Each scores the ordered pair in both directions. Swapping the players swaps win
and loss and keeps the draw. The grid branch averages the eight reflections and
rotations of the square, so a mirrored map gives the same answer. Absolute
positions among the scalars would break that, so the default plan excludes them.
"""
from __future__ import annotations

from threading import RLock

import torch
from torch import nn

from training.loop.protocol import fingerprint, require

from .inputs import VIEWS, sizes

SCHEMA = 'aoe2.referee.model.v1'
ARCHITECTURES = ('linear', 'shared')
INIT_LOCK = RLock()


class Referee(nn.Module):
    def __init__(self, shape, *, architecture, width, seed=0):
        super().__init__()
        require(architecture in ARCHITECTURES and type(width) is int and 8 <= width <= 256
                and width % 2 == 0, 'invalid architecture or width')
        f, c, s, p = shape
        self.architecture = architecture
        with INIT_LOCK, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if architecture == 'linear':
                self.edge = nn.Linear(f+p, 1, bias=False)
                self.tie = nn.Linear(f+p+s, 1)
                for t in self.parameters():
                    nn.init.zeros_(t)
            else:
                k = width//2
                self.player = nn.Sequential(nn.Linear(2*f+p, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
                self.space = nn.Conv2d(4*c, k, 3, padding=1)
                self.head = nn.Sequential(nn.Linear(3*width+2*k+s, width), nn.Tanh(), nn.Linear(width, 2))

    def _space(self, pair):
        total = 0.
        for turned in (pair, pair.transpose(-1, -2)):
            for flips in ((), (-1,), (-2,), (-1, -2)):
                z = torch.tanh(self.space(turned.flip(flips) if flips else turned))
                total = total + torch.cat((z.mean((-1, -2)), z.amax((-1, -2))), 1)
        return total/8

    def forward(self, x):
        """Logits for win, draw, loss of player 0."""
        if self.architecture == 'linear':
            both = x['mask'][:, 0]*x['mask'][:, 1]
            gap = torch.cat(((x['values'][:, 0]-x['values'][:, 1])*both, x['own'][:, 0]-x['own'][:, 1]), 1)
            win = self.edge(gap).squeeze(1)
            return torch.stack((win, self.tie(torch.cat((gap.abs(), x['shared']), 1)).squeeze(1), -win), 1)
        h = self.player(torch.cat((x['values'], x['mask'], x['own']), 2))
        a, b = torch.cat((h[:, 0], h[:, 1])), torch.cat((h[:, 1], h[:, 0]))
        g = torch.cat((x['grid'], x['grid_mask']), 2)
        g = self._space(torch.cat((g.flatten(1, 2), g.flip(1).flatten(1, 2))))
        out = self.head(torch.cat((a, b, a-b, g, x['shared'].repeat(2, 1)), 1))
        n = len(h)
        return torch.stack((out[:n, 0], out[:n, 1]+out[n:, 1], out[n:, 0]), 1)


def tensors(encoded, device='cpu'):
    return {k: torch.as_tensor(v, device=device) for k, v in encoded.items()}


def export(net, *, view, width, seed, spec, binding, trained):
    return dict(schema=SCHEMA, architecture=net.architecture, view=view, width=width, seed=seed, spec=spec,
                binding=binding, trained=trained, temperature=1., calibration=None,
                tensors={k: t.detach().cpu().tolist() for k, t in net.state_dict().items()})


KEYS = {'schema', 'architecture', 'view', 'width', 'seed', 'spec', 'binding', 'trained', 'temperature',
        'calibration', 'tensors'}


def restore(artifact):
    """Rebuild a network after checking every field. No pickle is involved."""
    require(isinstance(artifact, dict) and set(artifact) == KEYS and artifact['schema'] == SCHEMA
            and artifact['view'] in VIEWS and .05 <= artifact['temperature'] <= 20
            and (artifact['calibration'] is not None or artifact['temperature'] == 1.), 'unknown referee artifact')
    require(all(fingerprint(artifact['binding'].get(k)) for k in ('package', 'data', 'code'))
            and isinstance(artifact['binding'].get('identity'), dict), 'referee artifact lacks its provenance')
    net = Referee(sizes(artifact['spec']), architecture=artifact['architecture'], width=artifact['width'],
                  seed=artifact['seed'])
    state = {k: torch.tensor(t, dtype=torch.float32) for k, t in artifact['tensors'].items()}
    want = net.state_dict()
    require(set(state) == set(want) and all(state[k].shape == want[k].shape for k in want)
            and all(bool(torch.isfinite(t).all()) for t in state.values()), 'damaged referee weights')
    net.load_state_dict(state, strict=True)
    return net.eval()


def logits(net, encoded, *, batch=512, device='cpu'):
    """Read-only evaluation as float64 NumPy."""
    n = len(encoded['values'])
    net = net.to(device)
    with torch.no_grad():
        return torch.cat([net(tensors({k: v[i:i+batch] for k, v in encoded.items()}, device)).double().cpu()
                          for i in range(0, n, batch)]).numpy()
