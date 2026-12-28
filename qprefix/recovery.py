"""One private cold-start Q fit per store, following the rolling epoch protocol."""
from __future__ import annotations

from continuity.source import equal
from rolling import fit
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import safeio

from .plan import RESEARCH
from .research import check_curve


def _receipts(store, path, binding, packed):
    """Bind each prior immutable receipt into the next atomic state.

    The rolling writer rejects missing earlier receipts and rollback. It may
    recreate only the current receipt after a crash between the two publishes.
    """
    epoch, prior = packed['epoch'], packed['prior']
    require(type(prior) is list and len(prior) == epoch-1 and all(map(fingerprint, prior)),
            'invalid Q checkpoint history')
    for i, key in enumerate(prior, 1):
        store.load(path.parent/f'epoch-{i}.json.gz', key)
    fit._receipt(store, path, binding, packed)
    return prior+[digest(store.load(path.parent/f'epoch-{epoch}.json.gz'))]


def run(store, audit, parts, train, cfg, plan, *, max_epochs=None, checkpoint=None):
    """Unlike the rolling streams, in-memory Q must supply all train summaries on every fit."""
    from training.loop import learner

    require(max_epochs is None or type(max_epochs) is int and 0 < max_epochs <= cfg.epochs,
            'invalid additional epoch limit')
    require(checkpoint is None or fingerprint(checkpoint), 'invalid checkpoint sha256')
    games = parts['train'].summaries
    counts = learner.prepare(train, cfg, games=games)
    binding = dict(schema='ab.qprefix.fit.v1', audit=digest(audit), snapshot=audit['snapshot'], plan=plan,
                   **RESEARCH)
    root = store.folder('qprefix')
    path = root/'checkpoint.json.gz'
    stamp = store.stamp(path)
    state, history = None, []
    steps = (len(train['rows'])+cfg.batch-1)//cfg.batch

    def inputs():
        for part in parts.values():
            part.inputs.check()

    def read():
        saved = store.load(path)
        require(store.stamp(path) == stamp and set(saved) == {'binding', 'state'}, 'changed Q checkpoint')
        equal(saved['binding'], binding, 'Q fit identity')
        packed = saved['state']
        require(set(packed) == {'epoch', 'updates', 'curve', 'plan', 'counts', 'model', 'optimizer',
                                'finished', 'kl_stop', 'prior'}, 'invalid Q state')
        check_curve(packed, steps, cfg.epochs)
        fit._validate(train, cfg, None, packed, plan, counts)
        if not packed['finished'] and store.stamp(root/f"epoch-{packed['epoch']}.json.gz") is None:
            # Validate an orphan before issuing its missing receipt. For a normal
            # unfinished checkpoint learner.fit checks the moments on restore.
            params = learner._parts(learner.Structured.restore(packed['model']), 'q')
            opt = learner.torch.optim.AdamW(params, lr=cfg.lr, foreach=False)
            learner._restore_optimizer(opt, params, packed['optimizer'], packed['updates'])
        inputs()
        ids = _receipts(store, path, binding, packed)
        packed.pop('prior')
        return packed, ids

    if stamp is None:
        require(all(n.startswith('.pending-') for n in safeio.children(root)), 'missing Q checkpoint')
    else:
        state, history = read()
    require(checkpoint is None or checkpoint in history, 'checkpoint not in Q history')
    begin = len(history)
    if begin == cfg.epochs:
        return state, history, begin*steps

    curve = digest(state['curve'] if state else [])

    def publish(current):
        nonlocal stamp, history, curve
        check_curve(current, steps, cfg.epochs)
        require(current['epoch'] == len(history)+1 and current['finished'] is (current['epoch'] == cfg.epochs)
                and current['kl_stop'] is False, 'unexpected Q checkpoint sequence')
        require(digest(current['curve'][:-1]) == curve, 'changed Q curve history')
        curve = digest(current['curve'])
        equal(current['plan'], plan, 'Q protocol')
        equal(current['counts'], counts, 'Q counts')
        inputs()
        packed = dict(current, prior=history)
        store.save(path, dict(binding=binding, state=packed), previous=stamp)
        stamp = store.stamp(path)
        history = _receipts(store, path, binding, packed)
        if max_epochs and len(history)-begin >= max_epochs and not current['finished']:
            raise fit._Stop
        store.room()

    store.room(start=True)
    inputs()
    try:
        final = learner.fit(train, cfg, games=games, resume=state, checkpoint=publish)
    except fit._Stop:
        final = None
        require(begin < len(history) < cfg.epochs, 'invalid Q pause')
    else:
        require(len(history) == cfg.epochs and final['finished'] is True, 'missing final Q checkpoint')
    # Score only a completely re-read and validated state, even on a fresh fit.
    saved, verified = read()
    equal(verified, history, 'published Q history')
    if final is not None:
        equal(saved, final, 'published Q fit')
    return saved, verified, begin*steps
