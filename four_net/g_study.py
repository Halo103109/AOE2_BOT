"""Independent history-G study. Each operation is explicit, with an externally retained pin."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from pi_match.runtime import _safe_path
from pi_parallel.store import _locked
from referee_trends import checkpoints, experiment, trial
from training.loop.protocol import digest, fingerprint, require
from training.referee_data import schema
from training.referee_value import contract, evaluate, inputs, store, study

from . import g_archive, g_data, referee
from .g_archive import RUN as PROTOCOL, FROZEN


def _part(p, split, whole, spec):
    """All registered games remain in coverage. Fit and loss use natural games only."""
    require(len(whole) and {r['split'] for r in whole.meta} == {split}
            and {r['family'] for r in whole.meta} == {j['family'] for j in p['jobs'][split]}
            and evaluate.on_schedule(whole).all(), 'mixed or incomplete G partition')
    status, reasons = inputs.support(spec, whole, 'history')
    coverage = evaluate.coverage(whole, status, reasons, {})
    require(inputs.REFUSED not in status, 'G unsupported context in '+split)
    part = whole.natural()
    require(len(part) and np.any(part.target != 1), 'no decided G game in '+split)
    coverage['natural_games'] = evaluate.fitted(part)
    coverage['history'] = {}
    for w in schema.WINDOWS_S:
        cols = [schema.V4.names.index(f'per_s_{w}.{k}') for k in trial.SIGNALS]
        count = int(part.mask[:, :, cols].all(axis=(1, 2)).sum())
        require(count, f'no two-seat G history for {w}s in '+split)
        coverage['history'][str(w)] = count
    holds = study.unsupported(split, coverage, p['gates'])
    if coverage['unresolved'] > p['gates']['max_unresolved']:
        holds.append('unresolved-coverage/'+split)
    return part, coverage, holds


def _prepare(p, data, preflight=referee.preflight):
    require(set(data) == set(g_data.OPEN), 'G needs train, dev and calibration only')
    train = data['train'].natural()
    require(len(train) and len({r['family'] for r in train.meta}) >= inputs.MIN_CATEGORY,
            'too few natural G training families')
    spec = inputs.fit_spec(train, p['gates']['exclude'])
    preflight(spec, p['entries'], p['jobs']['test'])
    require(inputs.history_support(spec) == list(schema.WINDOWS_S), 'incomplete G training history')
    parts, coverage, holds = {}, {}, []
    for split in g_data.OPEN:
        parts[split], coverage[split], reasons = _part(p, split, data[split], spec)
        holds.extend(reasons)
    return parts, spec, coverage, holds


def _initial(p, spec, source_paths):
    from training.referee_value import model
    fit = p['learner']
    net = model.Referee(inputs.sizes(spec), architecture='shared', width=fit['width'], seed=fit['seed'])
    transfer = p['config']['transfer']
    if transfer is not None:
        from joint_review.plan import registration
        old = referee.load(registration(**transfer), source_paths)
        # Both input matrices depend on the new vocabulary. Keep them freshly
        # initialized, even if two unrelated vocabularies happen to have equal size.
        for dst, src in ((net.player[2], old.net.player[2]), (net.space, old.net.space),
                         (net.head[2], old.net.head[2])):
            dst.load_state_dict(src.state_dict(), strict=True)
    else:
        require(not source_paths, 'unregistered G transfer')
    return net


def _weights(net):
    return {k: t.detach().cpu().tolist() for k, t in net.state_dict().items()}


def _optimizer(net, fit, state):
    import torch
    from training.referee_value import learner
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=fit['lr'], weight_decay=fit['weight_decay'], foreach=False)
    if state:
        learner._load(opt, params, state['optimizer'], state['updates'])
        require(digest(learner._dump(opt, params)) == digest(state['optimizer'])
                and digest(_weights(net)) == digest(state['model']['tensors']), 'G restore differs')
    return opt


def _epoch(net, opt, train, spec, run, previous):
    """The native AdamW objective, one deterministic epoch per publication, including warm starts."""
    import torch
    from training.referee_value import learner, model
    fit = run['fits']['history']['settings']
    epoch = previous['epoch']+1 if previous else 1
    n, batch = len(train), fit['batch']
    x = model.tensors(inputs.encode(spec, train, 'history'))
    y = torch.as_tensor(train.target)
    w = torch.as_tensor(contract.weights(train.meta)*n, dtype=torch.float32)
    order = learner.order(fit['seed'], epoch, n)
    total = 0.
    net.train()
    for i in range(0, n, batch):
        pick = order[i:i+batch]
        opt.zero_grad(set_to_none=True)
        loss = learner.objective(net, {k: v[pick] for k, v in x.items()}, y[pick], w[pick])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), fit['norm'], error_if_nonfinite=True)
        opt.step()
        total += loss.item()*len(pick)
    updates = epoch*((n+batch-1)//batch)
    budget = dict(schema=learner.CHECKPOINT, settings=fit, binding=run['binding'], spec=digest(spec),
                  torch=run['runtime']['torch'], rows=n)
    trained = dict(epochs=epoch, updates=updates, rows=n, initial=run['initial'])
    artifact = model.export(net, view='history', width=fit['width'], seed=fit['seed'], spec=spec,
                            binding=run['binding'], trained=trained)
    return dict(plan=budget, initial=run['initial'], epoch=epoch, updates=updates,
                curve=(previous['curve'] if previous else [])+[total/n],
                optimizer=learner._dump(opt, net.parameters()), model=artifact)


def _score(p, part, probs, train, split):
    gates = p['gates']
    cuts = evaluate.bands(train, gates['analysis'])
    scores = evaluate.score(probs, part, cuts, draws=gates['draws'])
    baseline = evaluate.score(np.tile(inputs.prior(train), (len(part), 1)), part, cuts, draws=gates['draws'])
    delta = evaluate.contrast([scores], [baseline], draws=gates['draws'])
    holds = []
    if max(r['ece'] for r in scores['reliability'].values()) > gates['max_ece']:
        holds.append('calibration-error/'+split)
    if delta['verdict'] != 'better':
        holds.append('no-gain-over-prior/'+split)
    return dict(scores=scores, prior=baseline, contrast=delta, hold=holds)


def _calibrate(run, state, parts, p):
    """All weights are fixed. Only this partition can set the temperature."""
    from training.referee_value import model
    artifact = state['model']
    net = model.restore(artifact).requires_grad_(False)

    def logits(split):
        part = parts[split]
        require({r['split'] for r in part.meta} == {split}
                and contract.content_id(part) == run['data'][split], 'G calibration or dev partition drift')
        return model.logits(net, inputs.encode(artifact['spec'], part, 'history'))

    cal = parts['calibration']
    t = evaluate.temperature(logits('calibration'), cal.target, cal.meta)
    require(not t['at_bound'] and .05 < t['temperature'] < 20 and t['after'] <= t['before'],
            'G temperature at bound or worsened')
    t['data'] = run['data']['calibration']
    frozen = dict(artifact, calibration=t, temperature=t['temperature'])
    dev = _score(p, parts['dev'], evaluate.probabilities(logits('dev'), t['temperature']), parts['train'], 'dev')
    return frozen, dev


class Study:
    """Open evidence only. No calls to the simulator, actor or test reader at construction."""
    _preflight = staticmethod(referee.preflight)
    _load = staticmethod(g_data._load)

    def __init__(self, config, registration, samples, evidence, *, source_paths=None, input_roots=(), fixture=False):
        self.samples = _safe_path(samples)
        self.sources = g_archive.roots(source_paths or {}) + g_archive.roots(input_roots)
        p = self.p = g_data.checked(config, registration)
        data, self.seen = g_data._load(p, self.samples, evidence)
        self._start(data, evidence, source_paths, fixture=fixture)

    def _start(self, data, evidence, source_paths, *, fixture=False):
        from training.referee_value import learner
        p, registration = self.p, digest(self.p)
        parts, spec, coverage, holds = _prepare(p, data, self._preflight)
        self.parts, self.spec = parts, spec
        with experiment._runtime('cpu') as runtime:
            self.initial = _initial(p, spec, source_paths)
        ids = {s: contract.content_id(d) for s, d in parts.items()}
        binding = dict(package=evidence, data=ids['train'], code=digest(p['code']), synthetic=fixture,
                       identity=dict(schema=p['schema'], registration=registration, controllers=p['controllers']),
                       **g_data.FLAGS)
        self.run = dict(schema=p['schema'], registration=registration, binding=binding,
                        identities=digest(self.seen), metadata=digest({s: d.meta for s, d in parts.items()}),
                        data=ids, coverage=coverage, hold=holds, runtime=runtime, initial=digest(_weights(self.initial)),
                        rows={s: len(d) for s, d in parts.items()}, checkpoint_schema=learner.CHECKPOINT,
                        fits=dict(history=dict(settings=p['learner'], spec=digest(spec))), **g_data.FLAGS)
        self.key = digest(self.run)

    def check(self):
        return dict(status='RESEARCH_ONLY', run=self.key, protocol=self.run)

    @contextmanager
    def _restore(self, folder, expected, *, write=False, frozen=False):
        """Read the entire ordered chain, requiring an independent tip even on resume."""
        from training.referee_value import model
        from copy import deepcopy
        require(fingerprint(expected) and digest(self.p) == self.run['registration'] and self.key == digest(self.run)
                and digest(self.spec) == self.run['fits']['history']['spec']
                and digest(_weights(self.initial)) == self.run['initial']
                and digest(self.seen) == self.run['identities']
                and digest({s: d.meta for s, d in self.parts.items()}) == self.run['metadata']
                and all(contract.content_id(d) == self.run['data'][s] for s, d in self.parts.items()),
                'changed G study inputs')
        root = g_archive.destination(folder, PROTOCOL, self.samples, *self.sources,
                                     create=write and expected == self.key)
        with _locked(root, 'G study busy'), experiment._runtime('cpu') as runtime:
            require(runtime == self.run['runtime'], 'G runtime mismatch')
            fit = self.p['learner']
            files = [PROTOCOL, *(f'g-step-{i:03}.json.gz' for i in range(1, fit['epochs']+1)), FROZEN]
            actual = g_archive.files(root)
            require(actual == set(files[:len(actual)]), 'G journal gap or unknown artifact')
            if not actual:
                require(write and expected == self.key and not frozen and not any(root.iterdir()), 'missing G run')
                store.write(root/PROTOCOL, self.run)
                actual.add(PROTOCOL)
            store.read(root/PROTOCOL, self.key)
            require(not write or FROZEN not in actual, 'G already frozen')
            require(not frozen or FROZEN in actual, 'missing frozen G')
            prior, tip, net = None, self.key, deepcopy(self.initial)
            for epoch, name in enumerate(files[1:-1], 1):
                if name not in actual:
                    break
                item = store.read(root/name)
                state = item['state']
                require(item == dict(run=self.key, previous=tip, state=state), 'broken G checkpoint chain')
                self._validate(epoch, state, prior)
                net = model.restore(state['model'])
                _optimizer(net, fit, state)
                prior, tip = state, digest(item)
            require(frozen or tip == expected, 'G checkpoint tip mismatch')
            if FROZEN in actual and not frozen:
                store.read(root/FROZEN, digest(self._final(prior, tip)))
            yield root, prior, tip, net, files

    def _validate(self, epoch, state, prior):
        checkpoints._check_state(self.run, 'history', epoch, state)
        require(not prior or state['curve'][:-1] == prior['curve'], 'discontinuous G loss curve')
        checkpoints._progress('history', state, prior)

    def resume(self, folder, tip):
        """Read-only weight and optimizer round trip. No update or model selection."""
        with self._restore(folder, tip) as (_, state, _, _, _):
            return dict(status='CHECKED', tip=tip, epoch=state['epoch'] if state else 0, updates=0)

    def step(self, folder, tip):
        """Exactly one authorized epoch. The first tip is check()['run']."""
        with self._restore(folder, tip, write=True) as (root, prior, _, net, files):
            epoch = prior['epoch']+1 if prior else 1
            fit = self.p['learner']
            require(epoch <= fit['epochs'], 'G budget exhausted')
            state = _epoch(net, _optimizer(net, fit, prior), self.parts['train'], self.spec, self.run, prior)
            self._validate(epoch, state, prior)
            item = dict(run=self.key, previous=tip, state=state)
            return dict(status='CHECKPOINT', epoch=epoch, tip=store.write(root/files[epoch], item))

    def _final(self, state, tip):
        require(state and state['epoch'] == self.p['learner']['epochs'], 'unfinished G fit')
        model, dev = _calibrate(self.run, state, self.parts, self.p)
        report = dict(run=self.key, tip=tip, model=digest(model), calibration=digest(model['calibration']),
                      dev=dev, hold=self.run['hold']+dev['hold'], status='RESEARCH_ONLY', **g_data.FLAGS)
        return dict(model=model, report=report)

    def freeze(self, folder, tip):
        with self._restore(folder, tip, write=True) as (root, state, _, _, _):
            bundle = self._final(state, tip)
            return dict(frozen=store.write(root/FROZEN, bundle), **bundle['report'])

    def load(self, folder, frozen):
        """Verify calibration, report, checkpoint, tensors and partition pins before inference."""
        with self._restore(folder, frozen, frozen=True) as (root, state, tip, _, _):
            bundle = store.read(root/FROZEN, frozen)
            artifact, report = bundle['model'], bundle['report']
            require(artifact.get('calibration') and digest(self._final(state, tip)) == frozen,
                    'missing or mismatched G calibration or report')
            g = referee.Referee(artifact, dict(model=report['model'], report=digest(report)),
                                dict(status='RESEARCH_ONLY', data=self.run['data']['calibration'],
                                     test_jobs=[digest(j) for j in self.p['jobs']['test']],
                                     controllers=self.p['controllers'],
                                     hold=report['hold'], frozen=frozen))
            self._preflight(g.spec, self.p['entries'], self.p['jobs']['test'])
            return g

    def collect_test(self, folder, frozen, root, actors, study_inputs, *, workers=1, input_roots=()):
        """Separate opt-in after freeze. No test worker sees any G output."""
        self.load(folder, frozen)
        return g_data._capture(self.p, root, actors, study_inputs, workers=workers, frozen=frozen,
                               protected=(self.samples, Path(folder), *self.sources, *g_archive.roots(input_roots)))

    def test(self, folder, frozen, samples, evidence):
        g = self.load(folder, frozen)
        data, _ = self._load(self.p, samples, evidence, frozen=frozen, exclude=self.seen)
        whole = data['test']
        blind = replace(whole, target=np.full(len(whole), -1, np.int64))
        with experiment._runtime('cpu'):
            rows, status, probs = referee.predict_frames(blind, g.spec, g.net, g.temperature)
        require(inputs.REFUSED not in status and len(probs) == len(whole), 'G refused independent frames')
        part, coverage, holds = _part(self.p, 'test', whole, self.spec)
        predictions = [dict(r, match=m['match'], seat=1) for r, m in zip(rows, whole.meta, strict=True)]
        result = _score(self.p, part, probs[whole.target >= 0], self.parts['train'], 'test')
        return dict(status='DIAGNOSTIC_ONLY', frozen=frozen, evidence=evidence, model=g.key,
                    hold=g.calibration['hold']+holds+result['hold'], coverage=coverage, test=result,
                    predictions=digest(predictions), rows=predictions, data=contract.content_id(part), **g_data.FLAGS)


def main(argv=None):
    """Offline only. Collecting new evidence requires a bound in-memory host."""
    import argparse
    from training.loop.protocol import encode, sealed
    from .plan import read

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('register', 'check', 'resume', 'step', 'freeze', 'load', 'test'):
        cmd = commands.add_parser(action, allow_abbrev=False)
        cmd.add_argument('--config', required=True, type=Path)
        if action == 'register':
            continue
        cmd.add_argument('--registration', required=True)
        cmd.add_argument('--samples', required=True, type=Path)
        cmd.add_argument('--evidence', required=True)
        cmd.add_argument('--source-paths', type=Path)
        if action == 'check':
            continue
        cmd.add_argument('--run', type=Path, required=True)
        cmd.add_argument('--frozen' if action in ('load', 'test') else '--tip', required=True)
        if action == 'test':
            cmd.add_argument('--test-samples', type=Path, required=True)
            cmd.add_argument('--test-evidence', required=True)
    args = parser.parse_args(argv)
    try:
        config = read(args.config)
        if args.action == 'register':
            p = g_data.register(config)
            result = dict(status='PLAN_ONLY', registration=digest(p), plan=p)
        else:
            paths = {k: _safe_path(v) for k, v in read(args.source_paths).items()} if args.source_paths else None
            roots = [v for v in (args.config, args.source_paths) if v]
            run = Study(config, args.registration, args.samples, args.evidence, source_paths=paths, input_roots=roots)
            if args.action == 'check':
                result = run.check()
            elif args.action == 'load':
                g = run.load(args.run, args.frozen)
                result = dict(status='RESEARCH_ONLY', model=g.key, report=g.report, calibration=g.calibration)
            elif args.action == 'test':
                result = run.test(args.run, args.frozen, args.test_samples, args.test_evidence)
            else:
                result = getattr(run, args.action)(args.run, args.tip)
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc)[:180] if type(exc) is ValueError else type(exc).__name__
        result = dict(status='BLOCKED', reason=reason)
    print(encode(sealed(dict(g_data.FLAGS, **result))).decode())
    return 3 if result['status'] == 'BLOCKED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
