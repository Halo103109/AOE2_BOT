"""Immutable JSON artifacts for one experimental run. No pickle, production model or registry."""
from __future__ import annotations

from contextlib import contextmanager
from math import fsum, isfinite, sqrt
import os
from pathlib import Path
import stat
import sys

from training.loop.protocol import digest, fingerprint, require
from training.referee_value import store

from .trial import ARMS, BUDGET, DISABLED, TRIAL

STEPS = [(arm, epoch) for arm in ARMS for epoch in range(BUDGET['every'], BUDGET['epochs']+1, BUDGET['every'])]
PROTOCOL, MODELS, REPORT = 'protocol.json.gz', 'models.json.gz', 'report.json.gz'
NAMES = [PROTOCOL, *(f'{a}-{e:03}.json.gz' for a, e in STEPS), MODELS, REPORT]


@contextmanager
def directory(root, *, create=False, reading=False):
    """One private directory per run. No links, unrecognized artifacts, holes or concurrent writer."""
    root = Path(root).absolute()
    require('..' not in root.parts and root.resolve() == root, 'use a direct output path')
    if create:
        root.mkdir(mode=0o700)
    require(root.is_dir(), 'missing experiment output directory')
    if sys.platform == 'linux':
        import fcntl
        from training.open_parallel import safeio
        with safeio.directory(root) as fd:
            fcntl.flock(fd, (fcntl.LOCK_SH if reading else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            yield root, _inventory(root)
    else:
        # The source reader is Linux-only. Offline seal verification is portable.
        yield root, _inventory(root)


def _inventory(root):
    present = set()
    for path in root.iterdir():
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'non-regular or linked experiment artifact')
        if not path.name.startswith('.partial-'):  # an interrupted atomic write, never read
            present.add(path.name)
    require(present == set(NAMES[:len(present)]), 'unknown artifact or missing earlier checkpoint')
    return len(present)


def _check_state(plan, arm, epoch, state):
    """A valid gzip checksum alone says nothing about whose optimizer this is."""
    definition = plan['fits'][arm]
    candidate = state['model']
    fit = state['plan']
    settings = definition['settings']
    n = plan['rows']['train']
    updates = epoch*((n+settings['batch']-1)//settings['batch'])
    trained = dict(epochs=epoch, updates=updates, rows=n, initial=plan['initial'])
    require(fit == dict(schema=plan['checkpoint_schema'], settings=settings, binding=plan['binding'],
                        spec=definition['spec'], torch=plan['runtime']['torch'], rows=n)
            and state['initial'] == plan['initial'] and state['epoch'] == epoch
            and state['updates'] == updates and len(state['curve']) == epoch
            and all(isfinite(v) for v in state['curve']), 'checkpoint protocol or budget mismatch')
    require(candidate['binding'] == plan['binding'] and candidate['trained'] == trained
            and candidate['temperature'] == 1. and candidate['calibration'] is None
            and digest(candidate['spec']) == definition['spec']
            and all(candidate[k] == settings[k] for k in ('architecture', 'view', 'seed', 'width')),
            'checkpoint model mismatch')
    require(len(state['optimizer']) == len(candidate['tensors']) and all(
        set(m) == {'step', 'exp_avg', 'exp_avg_sq'} and m['step'] == updates for m in state['optimizer']),
        'checkpoint optimizer mismatch')


def _squares(values):
    if isinstance(values, list):
        for item in values:
            yield from _squares(item)
    else:
        require(isfinite(values) and values >= 0., 'invalid AdamW second moment')
        yield values


def _progress(arm, state, prior):
    current = digest(state['model']['tensors'])
    previous = digest(prior['model']['tensors']) if prior else state['initial']
    require(current != previous and current != state['initial'], 'unchanged experiment parameters')
    # AdamW uses beta2=.999 and decoupled weight decay. Sum v across coordinates,
    # subtract the decayed previous moment and normalize the new interval's weights.
    # This measures the clipped gradient, including when a fit has just resumed.
    def total(s):
        return fsum(x for m in s['optimizer'] for x in _squares(m['exp_avg_sq']))

    steps = state['updates'] - (prior['updates'] if prior else 0)
    old, new = total(prior) if prior else 0., total(state)
    decay = .999**steps
    increase = new - decay*old
    require(steps > 0 and increase > old*steps*1.2e-7,  # allow for FP32 rounding during pure decay
            'no nonzero gradient in AdamW interval')
    return dict(arm=arm, epoch=state['epoch'], updates=state['updates'],
                weighted_rms_grad_norm=sqrt(increase/(1-decay)),
                nonzero_gradient=True, parameters_changed=True, before=previous, after=current)


class Journal:
    def __init__(self, root, count, plan):
        device = plan['runtime'].get('device', 'cpu')  # v1 CPU seals predate explicit device logging.
        budget = dict(BUDGET, device=device)
        require(plan['schema'] == TRIAL and all(plan[k] == v for k, v in DISABLED.items())
                and plan['evidence'] == digest(plan['source']) and plan['source']['budget'] == BUDGET
                and device in ('cpu', 'cuda') and plan['budget'] == budget and set(plan['fits']) == set(ARMS)
                and all(plan['fits'][arm]['settings'] == dict(budget, view='snapshot' if arm == 'snapshot' else 'history')
                        for arm in ARMS), 'unexpected experiment protocol')
        self.root, self.plan, self.count = root, plan, count
        self.run = digest(plan)
        if count:
            store.read(root/PROTOCOL, self.run)
        else:
            store.write(root/PROTOCOL, plan)
        self.tip = self.run
        self.states = {}
        self.progress = []
        self.steps = 0
        for i in range(1, min(count, 1+len(STEPS))):
            body = store.read(root/NAMES[i])
            self.record(body['state'], existing=body)

    def record(self, state, *, existing=None):
        arm, epoch = STEPS[self.steps]
        _check_state(self.plan, arm, epoch, state)
        prior = self.states.get(arm)
        require(not prior or state['curve'][:prior['epoch']] == prior['curve'], 'checkpoint curve does not continue')
        progress = _progress(arm, state, prior)
        body = dict(schema=TRIAL+'/step', run=self.run, previous=self.tip, arm=arm,
                    epoch=epoch, state=state, **DISABLED)
        if existing is None:
            self.tip = store.write(self.root/NAMES[1+self.steps], body)
        else:
            require(existing == body, 'broken checkpoint chain')
            self.tip = digest(body)
        self.states[arm] = state
        self.progress.append(progress)
        self.steps += 1

    def freeze(self, models):
        require(self.steps == len(STEPS) and set(models) == set(ARMS), 'unfinished experiment')
        body = dict(schema=TRIAL+'/models', run=self.run, tip=self.tip, models=models, **DISABLED)
        key = store.write(self.root/MODELS, body)
        return self.models(key), key

    def models(self, key=None):
        frozen = store.read(self.root/MODELS, key)
        models = frozen['models']
        require(frozen == dict(schema=TRIAL+'/models', run=self.run, tip=self.tip, models=models, **DISABLED)
                and set(models) == set(ARMS), 'different model seal')
        for arm, a in models.items():
            t = a['calibration']
            require(a == dict(self.states[arm]['model'], calibration=t, temperature=t['temperature'])
                    and t['data'] == self.plan['data']['calibration'] and t['after'] <= t['before']
                    and 0.05 <= t['temperature'] <= 20., 'calibrated artifact differs from checkpoint')
        return models

    def finish(self, scores, key):
        report = dict(schema=TRIAL+'/report', run=self.run, evidence=self.plan['evidence'], tip=self.tip,
                      models_sha256=key, scored='dev', calibrated='calibration', scaled='train',
                      data=self.plan['data'], budget=self.plan['budget'], scores=scores, **DISABLED)
        seal = store.write(self.root/REPORT, report)
        return self.completed(seal)

    def completed(self, seal=None):
        report = store.read(self.root/REPORT, seal)
        require(report['schema'] == TRIAL+'/report' and report['run'] == self.run and report['tip'] == self.tip
                and report['evidence'] == self.plan['evidence'] and report['data'] == self.plan['data']
                and report['budget'] == self.plan['budget'] and report['scores']['support'] == self.plan['support']
                and report['scaled'] == 'train' and report['calibrated'] == 'calibration'
                and report['scored'] == report['scores']['split'] == 'dev'
                and all(report[k] == v for k, v in DISABLED.items()), 'report from a different experiment')
        models = self.models(report['models_sha256'])
        require(all(report['scores']['details'][a]['calibration'] == models[a]['calibration'] for a in ARMS),
                'different calibration in report')
        return dict(status='EXPERIMENT_COMPLETE', run=self.run, evidence=report['evidence'], tip=self.tip,
                    seal=digest(report), models_sha256=report['models_sha256'], probability_scores=report['scores'],
                    budget=report['budget'], runtime=self.plan['runtime'], data=report['data'],
                    progress=self.progress, support_checked=True, **DISABLED)


def verify(out, seal, *, device=None):
    """Verify the retained external report digest through to every model, moment and protocol."""
    require(fingerprint(seal), 'expected retained report SHA-256')
    with directory(out, reading=True) as (root, count):
        require(count == len(NAMES), 'incomplete experiment')
        report = store.read(root/REPORT, seal)
        plan = store.read(root/PROTOCOL, report['run'])
        journal = Journal(root, count, plan)
        checked = journal.completed(seal)
        restored = None
        if device is not None:
            from .experiment import restore_states
            restored = restore_states(journal.states, device)
        return dict(status='VERIFIED', run=checked['run'], seal=seal, evidence=checked['evidence'],
                    runtime=checked['runtime'], budget=checked['budget'], data=checked['data'],
                    progress=checked['progress'], restored=restored,
                    models_sha256=checked['models_sha256'], checkpoints=len(STEPS), **DISABLED)
