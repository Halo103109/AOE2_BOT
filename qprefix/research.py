"""One frozen cold-start Q fit and a replayable, non-deployable score receipt."""
from __future__ import annotations

from math import isfinite

from training.loop import data
from training.loop.protocol import digest, fingerprint, require

from .plan import DEVICES, RESEARCH
from .scoring import compare, predictions


def _ready(audit):
    require(audit['status'] == 'RESEARCH_READY' and not audit['reasons']
            and audit['formal_admission'] is False and audit['deployment'] is False, 'Q prefix held')


def _protocol(audit, plan):
    # Include the native Fit defaults omitted from the study sheet. Verification
    # must reject changed or extra settings even when Torch is not installed.
    expected = dict(clip=.2, entropy=.01, critic=.5, norm=1., max_kl=.03, **audit['budget']['learner'])
    require(expected['device'] in DEVICES
            and set(plan) == {'schema', 'data', 'phase', 'settings', 'torch', 'initial'}
            and plan['schema'] == 'ab.loop.fit.v2' and isinstance(plan['torch'], str) and plan['torch']
            and plan['phase'] == 'q' and plan['initial'] is None
            and plan['data'] == audit['partitions']['train']['dataset']
            and digest(plan['settings']) == digest(expected), 'fit binding mismatch')


def check_curve(state, steps, epochs):
    require(type(state['epoch']) is int and type(state['updates']) is int
            and 0 < state['epoch'] == len(state['curve']) <= epochs
            and state['updates'] == steps*state['epoch'], 'wrong fit budget')
    for epoch, point in enumerate(state['curve'], 1):
        require(set(point) == {'epoch', 'updates', 'loss', 'grad_norm_max', 'decision_kl'}
                and point['decision_kl'] is None and type(point['epoch']) is int and type(point['updates']) is int
                and point['epoch'] == epoch and point['updates'] == steps*epoch
                and all(type(point[k]) in (int, float) and isfinite(point[k]) and point[k] >= 0
                        for k in ('loss', 'grad_norm_max'))
                and point['grad_norm_max'] > 0, 'invalid Q curve')


def train(store, audit, parts, datasets, *, device='cpu', max_epochs=None, checkpoint=None):
    """No Torch import before both accepted prefixes have cleared their independent holds."""
    _ready(audit)
    require(device in DEVICES and device == audit['budget']['learner']['device'], 'Q audit device mismatch')
    from continuity import learning
    from training.loop import learner
    from . import recovery

    train_ds = datasets['train']
    cfg = learning.settings(parts['train'], 'q', device=device)
    learner.support_q(data.validate(datasets['dev']), 'dev', cfg)
    plan = learner.protocol(train_ds, cfg, None)
    _protocol(audit, plan)
    state, history, before = recovery.run(store, audit, parts, train_ds, cfg, plan,
                                          max_epochs=max_epochs, checkpoint=checkpoint)
    model = state['model']
    require(model['phases'] == ['q'] and model['schema'] == 'ab.loop.structured.v2'
            and model['reference'] == train_ds['reference'] and model['width'] == cfg.width,
            'unexpected fit result')
    receipt = dict(plan=plan, model=digest(model), curve=state['curve'], checkpoints=history,
                   epochs=state['epoch'], updates=state['updates'])
    if not state['finished']:
        return dict(schema='ab.qprefix.progress.v1', status='INCOMPLETE', snapshot=audit['snapshot'],
                    audit=digest(audit), fit=receipt, **_progress(receipt, before), **RESEARCH)
    return result(audit, datasets, receipt, predictions(model, datasets['dev'], device=device), before)


def _progress(receipt, before):
    updates = receipt['updates']
    return dict(epoch=receipt['epochs'], updates=updates, checkpoint=receipt['checkpoints'][-1],
                previous_updates=before, new_updates=updates-before, reused=before == updates,
                resumed=0 < before < updates)


def result(audit, datasets, receipt, scores, before=0):
    """Recheck the announced budget and recompute every dev statistic from legal scores."""
    _ready(audit)
    _protocol(audit, receipt['plan'])
    expected = audit['budget']['learner']
    n, batch = len(datasets['train']['rows']), expected['batch']
    steps = (n+batch-1)//batch
    check_curve(dict(receipt, epoch=receipt['epochs']), steps, expected['epochs'])
    require(receipt['epochs'] == expected['epochs'] and type(before) is int
            and 0 <= before <= receipt['updates'] and before % steps == 0, 'wrong fit budget')
    history = receipt['checkpoints']
    require(set(receipt) == {'plan', 'model', 'curve', 'epochs', 'updates', 'checkpoints'}
            and fingerprint(receipt['model']) and type(history) is list and all(map(fingerprint, history))
            and len(set(history)) == len(history) == receipt['epochs'], 'invalid Q receipt')
    report = compare(datasets['dev'], scores, audit['budget']['bootstrap']['draws'])
    support = audit['partitions']['dev']['support']
    require(report['informative_families'] == support['contrast_families']
            and report['informative_starts'] == support['contrasts']
            and len(scores) == support['comparable'], 'other dev coverage')
    return dict(schema='ab.qprefix.result.v2', status='RESEARCH_ONLY', audit=digest(audit),
                snapshot=audit['snapshot'], budget=audit['budget'], fit=receipt, scores=scores,
                dev=report, **_progress(receipt, before), **RESEARCH)
