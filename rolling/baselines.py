"""One durable V control fit per training interval, independent of the holdout key."""
from __future__ import annotations

import gzip
import zlib

from continuity import learning
from continuity.source import equal
from training.loop import data, evaluation, shards
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import guard, safeio

from . import scoring, snapshot

_INVALID = (gzip.BadGzipFile, EOFError, zlib.error, ValueError, KeyError, TypeError, AttributeError,
            IndexError, OverflowError)
_PREFIX = 'baseline-fit-'
_SUFFIX = '.json.gz'


def _witness(store, root, key, state, binding, identity, done):
    """Read a complete historical evaluation as evidence of a digest, never as a cache hit."""
    saved = store.load(root/('score-'+key+_SUFFIX), done['score'] if done is not None else None)
    score = saved['score']
    report, scale = score['evaluation'], score['calibration']
    expected = dict(identity, snapshot=key, dev=report['dataset'], calibration=scale['set'],
                    baseline=report['baseline'])
    require(all(fingerprint(expected[k]) for k in ('dev', 'calibration', 'baseline')), 'bad score identity')
    if done is not None:
        require(done['code'] in (*snapshot.LEGACY_CODES, identity['code']), 'unknown score producer')
        equal(done, dict(expected, code=done['code'], score=digest(saved)), 'historical score receipt')
    else:
        # Only #206 published scores with no independent completion receipt.
        require(binding and binding['code'] == snapshot.PR206_CODE, 'unreceipted score')

    counts = report['counts'], dict(families=scale['families'])
    if binding:
        doc, parts = snapshot.verify(store, key)
        require(doc['heads']['value']['ready'] and (done is not None or doc['code'] == snapshot.PR206_CODE),
                'invalid historical snapshot')
        dev, cal = (learning.support(parts[s], 'value') for s in ('dev', 'calibration'))
        equal([expected['dev'], expected['calibration']], [shards.dataset_id(dev), shards.dataset_id(cal)],
              'historical holdouts')
        counts = data.validate(dev), data.validate(cal)
    scoring.validate(saved, expected, state, *counts)
    return expected['baseline']


def _history(store, root, names, state, binding, identity, wanted, *, migrate):
    """All keys share one baseline. A broken derived score is still repairable under #208."""
    keys = {n.split('-', 1)[1][:-len(_SUFFIX)] for n in names
            if n.startswith(('score-', 'receipt-')) and n.endswith(_SUFFIX)}
    require(keys or not migrate, 'no verified historical score')
    for key in sorted(keys):
        require(fingerprint(key), 'bad historical score name')
        marker = root/('receipt-'+key+_SUFFIX)
        if migrate:
            done = store.load(marker) if marker.name in names else None
            observed = _witness(store, root, key, state, binding, identity, done)
            require(observed == wanted, 'conflicting historical baseline')
            continue
        # An independent fit already pins the baseline. Only read the large
        # score if a receipt disagrees. One damaged score OR receipt must
        # remain repairable, but a matching pair for a different control must
        # never be overwritten by rescoring.
        if marker.name not in names:
            continue
        try:
            done = store.load(marker)
            if done['baseline'] == wanted or not fingerprint(done['score']):
                continue
            saved = store.load(root/('score-'+key+_SUFFIX), done['score'])
            observed = saved['score']['evaluation']['baseline']
        except guard.Paused:
            raise
        except _INVALID:
            continue
        require(observed != done['baseline'], 'conflicting historical baseline')


def _resolve(store, root, train, state, binding, identity, check_inputs):
    path, receipt = root/'baselines.json.gz', root/'baselines-receipt.json.gz'
    common = dict(schema='ab.rolling.baseline-fit.v1', formal_admission=False, head='value',
                  interval=root.name, fit=digest(binding) if binding else None, train=identity['train'],
                  checkpoint=identity['checkpoint'], model=identity['model'], plan=digest(state['plan']),
                  protocol=scoring.BASELINE_PROTOCOL)
    started = dict(common, status='started')
    names = set(safeio.children(root))
    copies = [n for n in names if n.startswith(_PREFIX)]
    require(len(copies) <= 1, 'multiple baseline fits')
    stamp = store.stamp(receipt)
    marker = store.load(receipt) if stamp is not None else None
    present = store.stamp(path) is not None
    if copies:
        # Atomic commit: the name pins the whole receipt AND the original result.
        name, = copies
        key = name[len(_PREFIX):-len(_SUFFIX)]
        require(name.endswith(_SUFFIX) and fingerprint(key), 'bad baseline fit name')
        original = store.load(root/name, key)
        ref = original['result']
    elif present:
        ref = store.load(path)
    else:
        require(stamp is None and not any(n.startswith(('score-', 'receipt-')) for n in names),
                'missing original baseline')
        store.room(start=True)
        check_inputs()
        # A pause before the fitted result is committed leaves an explicit
        # uncertain attempt. A subsequent invocation must not run LBFGS again.
        store.save(receipt, started)
        stamp = store.stamp(receipt)
        marker = store.load(receipt, digest(started))
        ref = evaluation.baselines(train)

    scoring.check_baseline(ref, train, identity['train'])
    wanted = digest(ref)
    fitted = dict(common, status='fitted', baseline=wanted)
    old = dict(train=identity['train'], baseline=wanted)
    if stamp is not None:
        require(digest(marker) in {digest(started), digest(fitted), digest(old)}, 'wrong baseline receipt')
    if copies:
        equal(original, dict(receipt=fitted, result=ref), 'baseline fit')
        if present:
            store.load(path, wanted)
    elif present:
        require(marker != started, 'orphaned baseline during fit')
    _history(store, root, names, state, binding, identity, wanted,
             migrate=not copies and present and marker != fitted)
    check_inputs()
    if not copies:
        original = dict(receipt=fitted, result=ref)
        key = digest(original)
        target = root/(_PREFIX+key+_SUFFIX)
        store.save(target, original)
        store.load(target, key)
    if stamp is None or marker == started:
        store.save(receipt, fitted, previous=stamp)
        store.load(receipt, digest(fitted))
    if not present:
        store.save(path, ref)
    return store.load(path, wanted)


def resolve(store, root, train, state, binding, identity, check_inputs):
    try:
        return _resolve(store, root, train, state, binding, identity, check_inputs)
    except guard.Paused:
        raise
    except _INVALID as exc:
        raise ValueError(f'baseline recovery required ({root.name}): {exc}') from exc
