"""Paired first-step credit. The GPU sees no future observations, metadata or test rows."""
from hashlib import sha256
import json
import zlib
import numpy as np

if __name__ != '__main__' or 'scorer' not in globals():
    from training.net_reward_panel import N_INPUT, WIDTH, BATCH, STEPS, SEEDS, INPUT_SCALE, scorer

CREDIT = ('observed','centered','relative')
LANES = [(m,s) for m in CREDIT for s in SEEDS]
FLOOR = .25*np.tanh(25./300.)


def feedback(data, later):
    """Back up the return of the frozen policy, even if a different action was better."""
    k = 2  # same 108s capital change as the reference study
    prediction = scorer(later, data['next_x'])
    permitted = np.where(data['second_mask'], prediction, -np.inf)
    actions = permitted.argmax(-1)
    boot = data['r0'][:,:,k]+permitted.max(-1)
    gains = data['r1'][:,:,:,k]
    observed = data['r0'][:,:,k]+np.take_along_axis(gains, actions[:,:,None], axis=2)[:,:,0]
    mask = data['first_mask']
    center = (observed*mask).sum(-1)/mask.sum(-1)
    width = (np.where(mask,observed,-np.inf).max(-1)-np.where(mask,observed,np.inf).min(-1))
    centered = np.where(mask, observed-center[:,None], 0.)
    relative = .25*centered / np.maximum(FLOOR,width[:,None])
    return dict(actions=actions, bootstrap=boot, observed=observed, centered=centered, relative=relative)


def pack(data, next_actors, split):
    if split not in ('train','valid') or list(next_actors) != list(SEEDS):
        raise ValueError('wrong credit study partition or actors')
    out = {k:data[k].tolist() for k in ('x','first_mask')}
    if split == 'train':
        if 'validation' in data:
            raise ValueError('unexpected validation field')
        targets = {s:feedback(data,p) for s,p in next_actors.items()}
        out['targets'] = [targets[s][m].tolist() for m,s in LANES]
    else:
        valid = []
        for p in next_actors.values():
            scores = scorer(p, data['next_x'])
            second = np.where(data['second_mask'], scores, -np.inf).argmax(-1)
            valid.append(np.take_along_axis(data['validation'],second[:,:,None],axis=2)[:,:,0].tolist())
        out['validation'] = valid
    return zlib.compress(json.dumps(out,separators=(',',':'),sort_keys=True,allow_nan=False).encode(),9)


def arrays(blob, split):
    if split not in ('train','valid'):
        raise ValueError('not a training input')
    v = json.loads(zlib.decompress(blob))
    n = len(v['x'])
    shapes = {'x':(n,N_INPUT), 'first_mask':(n,12)}
    if split=='train':
        shapes['targets'] = (len(LANES),n,12)
    else:
        shapes['validation'] = (len(SEEDS),n,12)
    if not n or v.keys()!=shapes.keys():
        raise ValueError('field mismatch')
    a = {}
    for key, shape in shapes.items():
        a[key] = np.asarray(v[key])
        if (a[key].shape != shape or not np.isfinite(a[key]).all()
                or a[key].dtype.kind not in ('b' if key=='first_mask' else 'iuf')):
            raise ValueError('invalid '+key)
    if not a['first_mask'].any(-1).all():
        raise ValueError('no legal actions')
    return a


def validate_first(model, valid, seed):
    q = scorer(model, valid['x'])
    chosen = np.where(valid['first_mask'],q,-np.inf).argmax(-1)
    utility = valid['validation'][SEEDS.index(seed),np.arange(len(chosen)),chosen]
    return dict(mean=float(utility.mean()), hired=int(np.sum(chosen//4 == 2)),
                digest=sha256(bytes(chosen.tolist())).hexdigest())
