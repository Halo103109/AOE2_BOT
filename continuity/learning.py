"""Two independent fits connected only by an explicit structured encoder transplant."""
from __future__ import annotations

from copy import deepcopy

from training.loop import data, evaluation, predict, representation, shards
from training.loop.protocol import digest, require

from .source import HEADS, equal

ENCODERS = {'clone': 'actor', 'value': 'reference'}
STRUCTURED = 'ab.loop.structured.v2'


def aligned(history, target, dev, calibration):
    """A second check across salts. A seed or trajectory is one unit even after renaming."""
    require(history.role == 'history' and target.role == 'target' and dev.role == 'evaluate'
            and (calibration is None or calibration.role == 'calibrate'), 'incorrect domain/split roles')
    parts = [history, target, dev]+([calibration] if calibration else [])
    equal(target.previous[history.frozen.plan['name']], history.binding, 'migration.previous')
    require(history.reserved.isdisjoint(target.reserved), 'shared opening including sealed reservations')
    for field in ('reference', 'engine', 'salt', 'study'):
        require(history.origin[field] != target.origin[field], 'domains share '+field)
    for field in ('interface', 'profile'):
        equal(history.origin[field], target.origin[field], field)
    for field in ('architecture', 'width'):
        equal(history.origin['learner'][field], target.origin['learner'][field], field)
    for part in parts[2:]:
        equal(part.binding, target.binding, 'target holdout registration')
    for k in ('seed', 'family', 'match', 'hash', 'trajectory', 'recording'):
        seen = set()
        for part in parts:
            require(part.records, 'missing acceptance')
            values = {r[k] for r in part.records}
            require(seen.isdisjoint(values), 'partition leakage: '+k)
            seen.update(values)


def transplant(source, fresh, head):
    """Copy just the encoder. The target's vocabulary is learned from its own train rows."""
    require(head in HEADS and source['phases'] == [head] and not fresh['phases']
            and source['temperature'] == fresh['temperature'] == 1., 'phases/temperature')
    require(source['reference'] != fresh['reference'], 'expected distinct references')
    for name in ('schema', 'width', 'features', 'layout'):
        equal(source[name], fresh[name], 'model.'+name)
    require(fresh['schema'] == STRUCTURED and fresh['features'] == digest(fresh['layout'])
            == representation.SCHEMA_ID, 'model.schema/features/layout')
    predict.validate(source)
    predict.validate(fresh)
    name = ENCODERS[head]
    prefix = name+'.encode.'
    out = deepcopy(fresh)
    weights = out['tensors']
    symbols = prefix+'symbols.weight'
    require(symbols in weights and set(source['tensors']) == set(weights), 'model.tensors')
    for key in weights:
        if key.startswith(prefix) and key != symbols:
            weights[key] = deepcopy(source['tensors'][key])
    # 0 = padding, 1 = unknown. Never copy by row number across vocabularies.
    old = {token: i for i, token in enumerate(source['vocab'][name], 2)}
    shared = 0
    for i, token in enumerate(fresh['vocab'][name], 2):
        if token in old:
            weights[symbols][i] = deepcopy(source['tensors'][symbols][old[token]])
            shared += 1
    predict.validate(out)
    return out, dict(encoder=prefix, source=digest(source), fresh=digest(fresh), initial=digest(out),
                     shared_tokens=shared, source_vocab=digest(source['vocab'][name]),
                     target_vocab=digest(fresh['vocab'][name]))


def support(part, head):
    require(head in HEADS and part.records, 'unapproved training prefix or unsupported head')
    learn = part.origin['learner']
    n = len(part.origin['families'])
    require(n >= learn['min_families'], f"{part.role}.families={n} < min_families={learn['min_families']}")
    require(learn['architecture'] == 'structured', 'learner.architecture')
    ds = part.dataset(head)
    counts = data.validate(ds, for_fit=part.split == 'train')
    require(counts['families'] == n, 'incomplete family support')
    if head == 'value':
        require(counts['censored'] <= counts['episodes']*learn['max_censored'], part.role+'.max_censored')
    return ds


def settings(part, head, *, device=None):
    from training.loop import learner
    # The prefix, including its registered learner, remains part of the data identity.
    cfg = dict(part.origin['learner'])
    cfg.update(cfg.pop('tasks')[head])
    if device is not None:
        cfg['device'] = device
    return learner.Fit(**cfg)


def _binding(prefix):
    return dict(origin=prefix.origin, acceptance=digest(dict(prefix.origin, parents=prefix.records)))


def _provenance(history, head, cfg):
    return dict(schema='ab.continuity.pretrain.v2', formal_admission=False, history=_binding(history),
                head=head, device=cfg.device)


def _fit(train, cfg, *, initial=None):
    from training.loop import learner
    plan = learner.protocol(train, cfg, initial)
    state = learner.fit(train, cfg, initial=initial)
    equal(state['plan'], plan, 'exported fit protocol')
    return state


def pretrain(history, head, *, device=None):
    require(history.role == 'history', 'history.train only')
    train = support(history, head)
    cfg = settings(history, head, device=device)
    checkpoint = _fit(train, cfg)
    history.inputs.check()
    return dict(_provenance(history, head, cfg), checkpoint=checkpoint)


def _verify(history, head, artifact, train, *, device=None):
    from training.loop import learner
    # Reconstruct from the reviewed source and the caller's selection, never from the checkpoint.
    cfg = settings(history, head, device=device)
    equal({k: v for k, v in artifact.items() if k != 'checkpoint'},
          _provenance(history, head, cfg), 'pretraining provenance')
    state = artifact['checkpoint']
    plan = learner.protocol(train, cfg, None)
    equal(state['plan'], plan, 'pretraining protocol')
    counts = learner.prepare(train, cfg)
    fresh = learner._fresh_start(train, cfg, train['rows'], learner.Structured)
    epoch, _, _ = learner._resume_identity(train, cfg, train['rows'], plan, counts, fresh,
                                           {head}, 1., 0, state)
    require(epoch == cfg.epochs and state['finished'] is True and state['kl_stop'] is False,
            'unfinished pretraining')
    equal(state['model']['vocab'], fresh['vocab'], 'pretraining vocabulary')
    return state['model']


def _score(head, state, dev, calibration, baseline):
    model = state['model']
    if head == 'value':
        model, scale = evaluation.calibrate(model, calibration)
        report = evaluation.value_report(model, dev, baseline)
    else:
        report, scale = evaluation.policy_report(model, dev), None
    return dict(model=model, calibration=scale, evaluation=report, fit=state['plan'],
                checkpoint=digest(state), curve=state['curve'])


def adapt(history, target, dev, calibration, head, artifact, *, device=None):
    require((head == 'value') == (calibration is not None), 'value alone requires target calibration')
    aligned(history, target, dev, calibration)
    train = support(target, head)
    held = support(dev, head)
    scale = support(calibration, head) if calibration else None
    data.compatible(train, held, *([scale] if scale is not None else []))
    old = support(history, head)
    from training.loop import learner
    cfg = settings(target, head, device=device)
    model = _verify(history, head, artifact, old, device=device)
    learner.prepare(train, cfg)
    fresh = learner._fresh_start(train, cfg, train['rows'], learner.Structured)
    initial, transfer = transplant(model, fresh, head)
    # Both arms use target train alone. No optimizer, phase, temperature,
    # vocabulary index, label or reference is continued across domains.
    warm = _fit(train, cfg, initial=initial)
    cold = _fit(train, cfg)
    baseline = evaluation.baselines(train) if scale is not None else None
    parts = [history, target, dev]+([calibration] if calibration else [])
    result = dict(schema='ab.continuity.adapt.v2', formal_admission=False, head=head, device=cfg.device,
                  inputs={p.role: _binding(p) for p in parts}, pretraining=digest(artifact),
                  transfer=transfer, target_train=shards.dataset_id(train),
                  adapted=_score(head, warm, held, scale, baseline),
                  target_only=_score(head, cold, held, scale, baseline))
    for part in parts:
        part.inputs.check()
    return result
