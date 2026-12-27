"""Append-only target training intervals and epoch-boundary recovery for one research head."""
from __future__ import annotations

from math import isfinite

from continuity import learning
from continuity.source import HEADS, equal
from training.loop import data, evaluation, shards
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import safeio

from . import snapshot


class _Stop(Exception):
    """Intentional yield immediately after a durable non-final epoch."""


def _validate(train, cfg, initial, state, plan, counts):
    """Native resume checks plus completion, optimizer and vocabulary checks even on a cache hit."""
    from training.loop import learner
    head = train['task']
    equal(state['plan'], plan, 'checkpoint plan')
    equal(state['counts'], counts, 'checkpoint counts')
    start = initial or learner._fresh_start(train, cfg, train['rows'], learner.Structured)
    epoch, updates, curve = learner._resume_identity(train, cfg, train['rows'], plan, counts, start,
                                                     {head}, 1., 0, state)
    require(type(updates) is int and updates > 0 and state['finished'] is (epoch == cfg.epochs)
            and state['kl_stop'] is False, 'invalid completion')
    steps = (len(train['rows'])+cfg.batch-1)//cfg.batch
    for i, row in enumerate(curve, 1):
        require(row['epoch'] == i and row['updates'] == steps*i and row['decision_kl'] is None
                and row['grad_norm_max'] >= 0 and isfinite(row['loss']), 'inconsistent learning curve')
    model = state['model']
    for k in ('schema', 'features', 'layout', 'vocab'):
        equal(model[k], start[k], 'checkpoint '+k)
    if head == 'clone':
        for k, v in start['tensors'].items():
            if k.startswith('actor.baseline.'):
                equal(model['tensors'][k], v, 'clone critic')
    # fit restores these moments itself for an unfinished checkpoint only.
    if state['finished']:
        params = learner._parts(learner.Structured.restore(model), head)
        opt = learner.torch.optim.AdamW(params, lr=cfg.lr, foreach=False)
        learner._restore_optimizer(opt, params, state['optimizer'], updates)


def _receipt(store, path, binding, state):
    """Keep a high-water mark even after the large optimizer file is replaced.

    A crash between the two publishes leaves a complete checkpoint one step
    ahead of the receipts. Reconcile that step only, never roll back.
    """
    epoch = state['epoch']
    files = {n for n in safeio.children(path.parent) if n.startswith('epoch-')}
    latest = f'epoch-{epoch}.json.gz'
    require(files - {latest} == {f'epoch-{i}.json.gz' for i in range(1, epoch)},
            'checkpoint rollback or missing epoch receipt')
    identity = digest(binding)
    for i in range(1, epoch):
        old = store.load(path.parent/f'epoch-{i}.json.gz')
        require(old['epoch'] == i and old['updates'] == state['curve'][i-1]['updates']
                and old['fit'] == identity and old['finished'] is False and fingerprint(old['checkpoint']),
                'inconsistent epoch receipt')
    store.save(path.parent/latest, dict(epoch=epoch, updates=state['updates'], fit=identity,
                                        checkpoint=digest(state), finished=state['finished']))


def _optimize(store, path, previous, binding, train, cfg, initial, state, check_inputs, max_epochs):
    from training.loop import learner
    begin = state['epoch'] if state else 0
    steps = (len(train['rows'])+cfg.batch-1)//cfg.batch

    def checkpoint(next_state):
        nonlocal previous, state
        epoch = next_state['epoch']
        require(epoch == (state['epoch'] if state else 0)+1 and next_state['updates'] == epoch*steps
                and next_state['finished'] is (epoch == cfg.epochs) and next_state['kl_stop'] is False,
                'unexpected checkpoint sequence')
        equal(next_state['plan'], binding['plan'], 'learner protocol')
        check_inputs()
        store.save(path, dict(binding=binding, state=next_state), previous=previous)
        previous = store.stamp(path)
        _receipt(store, path, binding, next_state)
        state = next_state
        if not state['finished'] and max_epochs and epoch-begin >= max_epochs:
            raise _Stop
        store.room()

    store.room(start=True)
    try:
        final = learner.fit(train, cfg, initial=initial, resume=state, checkpoint=checkpoint)
    except _Stop:
        require(state and not state['finished'], 'invalid pause')
    else:
        require(state and state['finished'], 'missing final callback')
        equal(state, final, 'published final')
    # Only evaluate the committed bytes, including after an intentional pause.
    saved = store.load(path)
    equal(saved['binding'], binding, 'stored fit binding')
    equal(saved['state'], state, 'stored checkpoint')
    return saved['state']


def _score(store, root, key, state, head, datasets, check_inputs):
    train, dev, *cal = datasets
    path = root/('score-'+key+'.json.gz')
    cached = store.stamp(path) is not None
    baseline = None
    if cal:
        # The logistic control is itself a fit. Never repeat it just because
        # the development prefix grew or scoring stopped before publication.
        prior = root/'baselines.json.gz'
        if not cached and store.stamp(prior) is None:
            store.room(start=True)
            baseline = evaluation.baselines(train)
            check_inputs()
            store.save(prior, baseline)
        baseline = store.load(prior)
        equal(baseline['train'], shards.dataset_id(train), 'baseline training set')
    if not cached:
        store.room(start=True)
        score = learning._score(head, state, dev, cal[0] if cal else None, baseline)
        check_inputs()
        store.save(path, dict(snapshot=key, formal_admission=False, score=score))
    saved = store.load(path)
    require(saved['snapshot'] == key and saved['formal_admission'] is False, 'wrong score provenance')
    score = saved['score']
    equal(score['fit'], state['plan'], 'score plan')
    equal(score['curve'], state['curve'], 'score curve')
    require(score['checkpoint'] == digest(state), 'score of another checkpoint')
    model = state['model']
    if cal:
        scale = score['calibration']
        equal(score['evaluation']['baseline'], digest(baseline), 'scored baseline')
        require(scale['original'] == digest(model) and scale['set'] == shards.dataset_id(cal[0])
                and scale['temperature'] in evaluation.TEMPERATURES, 'wrong calibration')
        model = dict(model, temperature=scale['temperature'])
    else:
        require(score['calibration'] is None, 'unexpected calibration')
    equal(score['model'], model, 'scored model')
    report = score['evaluation']
    require(report['model'] == digest(model) and report['dataset'] == shards.dataset_id(dev),
            'wrong development evaluation')
    return dict(score=digest(saved), model=digest(model), evaluation=report, calibration=score['calibration'])


def _rounds(folder):
    ends = []
    for name in safeio.children(folder):
        require(name.isascii() and name.isdecimal() and len(name) == 3 and int(name) > 0,
                'unexpected model directory')
        with safeio.directory(folder/name):
            ends.append(int(name))
    return ends


def run(store, key, head, *, device, max_epochs=None):
    """Never update a train interval twice. A changed holdout can only rescore a finished model."""
    require(head in HEADS and device in ('cpu', 'cuda'), 'unsupported head or device')
    require(max_epochs is None or type(max_epochs) is int and max_epochs > 0, 'invalid epoch budget')
    body, parts = snapshot.verify(store, key)
    status = body['heads'][head]
    require(status['ready'], 'held '+head+': '+', '.join(status['reasons']))
    from training.loop import learner

    def check_inputs():
        for part in parts.values():
            part.inputs.check()

    target = parts['train']
    cfg = learning.settings(target, head, device=device)
    n = len(target.origin['families'])
    held = [learning.support(parts['dev'], head)]
    if head == 'value':
        held.append(learning.support(parts['calibration'], head))
    folder = store.folder('models', head)
    existing = _rounds(folder)
    ends = existing.copy()
    require(not ends or ends[-1] <= n, 'older training prefix')
    if not ends or ends[-1] < n:
        ends.append(n)
    first, initial, parent = 0, None, None
    for end in ends:
        store.room()
        interval = target.window(first, end)
        why = snapshot.reasons(head, dict(parts, train=interval))['reasons']
        require(not why, 'increment held: '+', '.join(why))
        train = learning.support(interval, head)
        data.compatible(train, *held)
        counts = learner.prepare(train, cfg, initial)
        plan = learner.protocol(train, cfg, initial)
        root = folder/f'{end:03}'
        path = root/'checkpoint.json.gz'
        state, source, stamp = None, key, None
        if end in existing:
            stamp = store.stamp(path)
            if stamp is not None:
                saved = store.load(path)
                state, source = saved['state'], saved['binding']['snapshot']
                require(isinstance(state, dict) and store.stamp(path) == stamp, 'invalid checkpoint')
            else:
                require(end == n and all(k.startswith('.pending-') for k in safeio.children(root)),
                        'missing checkpoint')
        require(fingerprint(source), 'invalid training snapshot')
        original = body if source == key else store.load(store.root/'snapshots'/(source+'.json.gz'), source)
        # Recompute the whole old train prefix against this independently verified snapshot.
        # Additional holdouts may differ. No training file or proof may be substituted.
        prefix = target.window(0, end)
        equal(original['reviews']['train'], dict(prefix.origin, parents=prefix.records), 'training prefix')
        for name in original['members']['train']:
            equal(body['files'][name], original['files'][name], 'training input bytes')
        binding = dict(schema='ab.rolling.fit.v1', formal_admission=False, code=body['code'],
                       snapshot=source, head=head, first=first, stop=end, previous=parent, plan=plan)
        if state is not None:
            equal(saved['binding'], binding, 'fit identity')
            _validate(train, cfg, initial, state, plan, counts)
            _receipt(store, path, binding, state)
        before = state['updates'] if state else 0
        reused = bool(state and state['finished'])
        if not reused:
            require(end == n and source == key, 'finish the original snapshot before advancing')
            store.folder('models', head, root.name)
            state = _optimize(store, path, stamp, binding, train, cfg, initial, state, check_inputs, max_epochs)
        parent = digest(dict(binding=binding, state=state))
        first, initial = end, state['model']

    result = dict(schema='ab.rolling.result.v1', formal_admission=False, snapshot=key, head=head,
                  checkpoint=parent, training_snapshot=source, device=device, epoch=state['epoch'],
                  interval=[binding['first'], n], resumed=bool(before and not reused), reused=reused,
                  previous_updates=before, new_updates=state['updates']-before, updates=state['updates'],
                  status='COMPLETE' if state['finished'] else 'INCOMPLETE')
    if state['finished']:
        result.update(_score(store, root, key, state, head, [train, *held], check_inputs))
    check_inputs()
    return result
