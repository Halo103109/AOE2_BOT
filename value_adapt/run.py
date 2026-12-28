"""One experiment per private directory. Reuse PR 210's durable epoch and baseline protocol."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from pathlib import Path

from continuity.source import equal
from rolling import baselines, fit
from rolling.store import PROJECT, Store
from training.loop import evaluation
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import guard, safeio

from . import archive
from .paired import ARMS
from .study import Study, optimizer

SUFFIX = '.json.gz'
BINDING = 'binding'+SUFFIX
ARCHIVE = 'archive-'


@contextmanager
def private(args):
    """Use the same Linux lock and I/O primitives as rolling, with a distinct format."""
    store = Store(args.store)
    root = store.root
    require('..' not in root.parts and not root.is_relative_to(PROJECT)
            and not {'rl-loop', 'rl-loop-parallel'}.intersection(root.parts), 'unsafe private store')
    for study in (args.old, args.new):
        base = Path(study).absolute().parent
        if base.parts[-2:] == ('training', 'rl-loop'):
            base = base.parent.parent
        require('..' not in base.parts and not root.is_relative_to(base)
                and not base.is_relative_to(root), 'store overlaps study')
    require(not Path(args.checkpoint[0]).absolute().is_relative_to(root), 'checkpoint inside store')
    with safeio.directory(root) as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise guard.Paused('store-busy') from exc
        store.locked = True
        try:
            store.room(start=True)
            yield store
        finally:
            store.locked = False


def contents(root):
    return {n for n in safeio.children(root) if not n.startswith('.pending-')}


def _load(store, study, arm, names):
    root = store.root/arm
    path = root/('checkpoint'+SUFFIX)
    binding = dict(experiment=study.key, arm=arm, plan=study.binding['plans'][arm])
    if arm not in names or not contents(root):
        return binding, None, None
    stamp = store.stamp(path)
    require(stamp is not None, 'missing '+arm+' checkpoint')
    saved = store.load(path)
    equal(saved['binding'], binding, arm+' checkpoint binding')
    state = saved['state']
    fit._validate(study.train, study.cfg, study.initial[arm], state, binding['plan'],
                  study.binding['counts']['train'])
    if not state['finished']:
        optimizer(state)
    require(contents(root) <= {path.name, *(f'epoch-{i}'+SUFFIX for i in range(1, state['epoch']+1))},
            'unexpected '+arm+' epoch files')
    require(store.stamp(path) == stamp, 'checkpoint changed while reading')
    # A crash after fsync of the checkpoint but before its small receipt can
    # only repair that latest receipt. Earlier/later gaps fail closed.
    fit._receipt(store, path, binding, state)
    return binding, state, stamp


def _score(store, study, states, existing):
    root = store.folder('control')
    if existing:
        require(any(n.startswith('baseline-fit-') for n in contents(root)),
                'archive exists without original baseline')
    cold = states['cold']
    identity = dict(checkpoint=digest(cold), model=digest(cold['model']), train=study.binding['target_train'])
    ref = baselines.resolve(store, root, study.train, cold, study.binding, identity, study.check)
    if not existing:
        store.room(start=True)
        doc = archive.build(study, states, ref)
        archive.validate(doc)
        key = digest(doc)
        study.check()
        path = store.root/(ARCHIVE+key+SUFFIX)
        store.save(path, doc)
        del doc
    else:
        path = store.root/existing
        key = existing[len(ARCHIVE):-len(SUFFIX)]
    doc = store.load(path, key)
    require(digest(doc['binding']) == study.key, 'different archive binding')
    equal(doc['baseline'], ref, 'archive baseline')
    for arm in ARMS:
        equal(doc['scores'][arm]['checkpoint'], digest(states[arm]), 'archive checkpoint')
    if existing:
        archive.validate(doc)
        for arm in ARMS:
            evaluation.check_cached_temperature(states[arm]['model'], study.cal,
                                                doc['scores'][arm]['calibration']['temperature'])
    study.check()
    return dict(archive=key, file=path.name, report=digest(archive.native(doc)), paired=doc['paired'],
                temperatures={k: v['calibration']['temperature'] for k, v in doc['scores'].items()})


def run(args):
    budget = args.max_epochs
    require(budget is None or type(budget) is int and budget > 0, 'expected positive epoch limit')
    with private(args) as store:
        names = contents(store.root)
        archives = [n for n in names if n.startswith(ARCHIVE)]
        require(len(archives) <= 1 and all(n.endswith(SUFFIX) and fingerprint(n[len(ARCHIVE):-len(SUFFIX)])
                                           for n in archives), 'unexpected archive files')
        require(not names or BINDING in names and names <= {BINDING, *ARMS, 'control', *archives},
                'not a private value adaptation store')
        study = Study(args, store)
        store.save(store.root/BINDING, study.binding)
        store.load(store.root/BINDING, study.key)
        loaded = {arm: _load(store, study, arm, names) for arm in ARMS}
        for earlier, later in (('warm', 'cold'), ('cold', 'control')):
            state = loaded[earlier][1]
            require(later not in names and not archives or state and state['finished'],
                    'missing or unfinished '+earlier+' before '+later)
        states, progress = {}, {}
        for arm in ARMS:
            binding, state, stamp = loaded[arm]
            begin = state['epoch'] if state else 0
            before = state['updates'] if state else 0
            reused = bool(state and state['finished'])
            if not reused and budget != 0:
                path = store.folder(arm)/('checkpoint'+SUFFIX)
                state = fit._optimize(store, path, stamp, binding, study.train, study.cfg,
                                      study.initial[arm], state, study.check, budget)
                if budget is not None:
                    budget -= state['epoch']-begin
            updates = state['updates'] if state else 0
            progress[arm] = dict(epoch=state['epoch'] if state else 0, previous_updates=before,
                                 new_updates=updates-before, updates=updates, reused=reused,
                                 resumed=bool(before and not reused and updates > before),
                                 checkpoint=digest(state) if state else None)
            if state and state['finished']:
                states[arm] = state
        complete = len(states) == 2
        result = dict(schema='ab.value-adapt.run.v1', formal_admission=False, experiment=study.key,
                      status='COMPLETE' if complete else 'INCOMPLETE', device='cpu', arms=progress,
                      new_updates=sum(v['new_updates'] for v in progress.values()))
        if complete:
            result.update(_score(store, study, states, archives[0] if archives else None))
        study.check()
        return result
