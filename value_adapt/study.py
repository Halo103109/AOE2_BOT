"""Rebuild the existing continuity V protocol, including the original model's approval."""
from __future__ import annotations

from math import isfinite
import platform
from pathlib import Path

from continuity import learning
from continuity.__main__ import _accepted, _read
from continuity.source import equal
from rolling import snapshot
from training.loop import data, evaluation, pool, shards
from training.loop.protocol import digest, fingerprint, require
from training.open_data import migration
from training.open_parallel import safeio

from . import paired

NAMES = dict(warm='adapted', cold='target_only')


def code():
    return dict(package=pool._tree(Path(__file__).parent), rolling=snapshot.code(),
                continuity=pool._tree(Path(learning.__file__).parent), producer=migration.producer_sources())


def randomness(cfg):
    # Native learner.fit creates a private Random for each epoch. Structured
    # initialization uses torch's fork_rng, and no V layer samples during SGD.
    return dict(initial_seed=cfg.seed, shuffles=[digest([cfg.seed, 'value', i])
                                               for i in range(1, cfg.epochs+1)])


def optimizer(state):
    """Validate even unused/final AdamW moments. This never calls step()."""
    from training.loop import learner
    params = learner._parts(learner.Structured.restore(state['model']), 'value')
    opt = learner.torch.optim.AdamW(params, lr=state['plan']['settings']['lr'], foreach=False)
    learner._restore_optimizer(opt, params, state['optimizer'], state['updates'])


def check_model(model, fresh):
    equal({k: v for k, v in model.items() if k != 'tensors'},
          {k: v for k, v in dict(fresh, phases=['value']).items() if k != 'tensors'}, 'V model identity')
    for key, value in fresh['tensors'].items():
        if not key.startswith('reference.'):
            equal(model['tensors'][key], value, 'unrelated weights')


def check_curve(curve, samples, cfg):
    steps = (samples+cfg.batch-1)//cfg.batch
    require(len(curve) == cfg.epochs, 'unfinished value curve')
    for i, row in enumerate(curve, 1):
        require(type(row['epoch']) is type(row['updates']) is int and row['epoch'] == i
                and row['updates'] == i*steps and row['decision_kl'] is None
                and isfinite(row['loss']) and isfinite(row['grad_norm_max']) and row['grad_norm_max'] >= 0,
                'invalid value curve')


class Study:
    def __init__(self, args, store=None):
        from training.loop import learner
        require(args.device == 'cpu', 'only CPU value adaptation is supported')
        path, approved = args.checkpoint
        require(fingerprint(approved), 'pretraining checkpoint sha256 required')
        self.path = Path(path).absolute()
        self.stamp = safeio.stamp(safeio.info(self.path))
        artifact = _read(self.path, approved)
        history = _accepted(args.old, 'history', args.history)
        parts = {}
        for split, role in snapshot.ROLES.items():
            spec = getattr(args, role)
            if store is None:  # Compare a completed native continuity report without a private store.
                parts[split] = _accepted(args.new, role, spec)
            else:
                count, key = spec
                require(fingerprint(key), role+' acceptance sha256 required')
                part = parts[split] = snapshot.Part(store, args.new, split, int(count), None)
                part.review(key)
        snapshot.independent(parts)
        if store is not None:
            blocked = snapshot.reasons('value', parts)['reasons']
            require(not blocked, 'held value: '+', '.join(blocked))
        target, dev, cal = (parts[k] for k in ('train', 'dev', 'calibration'))
        self.parts = (history, target, dev, cal)
        learning.aligned(*self.parts)
        old, self.train, self.dev, self.cal = (learning.support(p, 'value') for p in self.parts)
        # The sharded indexes contain only reviewed metadata and seat audits.
        # They let an offline verifier reconstruct all four prefix approvals.
        self.indices = {p.role: ds.index for p, ds in zip(
            self.parts, (old, self.train, self.dev, self.cal), strict=True)}
        data.compatible(self.train, self.dev, self.cal)
        source = learning._verify(history, 'value', artifact, old, device=args.device)
        optimizer(artifact['checkpoint'])
        check_curve(artifact['checkpoint']['curve'], len(old['rows']),
                    learning.settings(history, 'value', device=args.device))
        cfg = self.cfg = learning.settings(target, 'value', device=args.device)
        counts = learner.prepare(self.train, cfg)
        self.fresh = learner._fresh_start(self.train, cfg, self.train['rows'], learner.Structured)
        initial, transfer = learning.transplant(source, self.fresh, 'value')
        self.initial = dict(warm=initial, cold=None)
        plans = {arm: learner.protocol(self.train, cfg, start) for arm, start in self.initial.items()}
        equal(plans['warm'], dict(plans['cold'], initial=transfer['initial']), 'arm protocols')
        self.binding = dict(schema='ab.value-adapt.binding.v1', formal_admission=False, head='value',
                            device=cfg.device, code=code(), python=platform.python_version(),
                            optimizer='AdamW/foreach=False', rng=randomness(cfg), plans=plans,
                            inputs={p.role: learning._binding(p) for p in self.parts},
                            pretraining=approved, transfer=transfer, history_train=shards.dataset_id(old),
                            history_updates=artifact['checkpoint']['updates'], target_train=shards.dataset_id(self.train),
                            dev=shards.dataset_id(self.dev), calibration=shards.dataset_id(self.cal),
                            counts=dict(history=artifact['checkpoint']['counts'], train=counts,
                                        dev=data.validate(self.dev), calibration=data.validate(self.cal)))
        self.key = digest(self.binding)
        self.check()

    def check(self):
        for part in self.parts:
            part.inputs.check()
        require(safeio.stamp(safeio.info(self.path)) == self.stamp, 'pretraining file changed')

    def compare(self, report):
        """Re-score a previously sealed adapt.v2 result. No baseline or model fitting."""
        from training.loop import predict
        common = {k: self.binding[k] for k in ('formal_admission', 'head', 'device', 'inputs',
                                               'pretraining', 'transfer', 'target_train')}
        equal({k: v for k, v in report.items() if k not in NAMES.values()},
              dict(common, schema='ab.continuity.adapt.v2'), 'adapt report identity')
        models, scores = {}, {}
        for arm, name in NAMES.items():
            item = report[name]
            equal(item['fit'], self.binding['plans'][arm], arm+' protocol')
            require(fingerprint(item['checkpoint']), 'missing checkpoint identity')
            check_curve(item['curve'], len(self.train['rows']), self.cfg)
            raw = dict(item['model'], temperature=1.)
            predict.validate(raw)
            check_model(raw, self.fresh)
            model, scale = evaluation.calibrate(raw, self.cal)
            equal(scale, item['calibration'], arm+' calibration')
            equal(model, item['model'], arm+' calibrated model')
            result = item['evaluation']
            require(result['dataset'] == self.binding['dev'] and result['model'] == digest(model),
                    'different development input or model')
            equal(result['counts'], self.binding['counts']['dev'], arm+' dev counts')
            models[arm], scores[arm] = model, result['scores']['v']
        evidence = paired.predictions(models['warm'], models['cold'], self.dev)
        summary = paired.summarize(evidence, scores)
        self.check()
        return dict(schema='ab.value-adapt.comparison.v1', formal_admission=False, report=digest(report),
                    experiment=self.key, dev=self.binding['dev'], calibration=self.binding['calibration'],
                    paired=summary)
