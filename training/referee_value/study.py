"""One frozen experiment: matched fits, calibration, development comparison, sealed final.

Stages publish immutable files under OUT/<study id>. The study id covers the
package, plan and source code. PyTorch is imported only by stages that need it.
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np

from training.loop.protocol import digest, require

from . import contract, evaluate, inputs, store
from .contract import OPEN, SEALED

PLAN = 'aoe2.referee.plan.v1'
DEFAULT = Path(__file__).with_name('plan-v1.json')
VARIANTS = tuple(product(('linear', 'shared'), inputs.VIEWS))
KEYS = {'schema', 'seeds', 'epochs', 'batch', 'width', 'lr', 'weight_decay', 'norm', 'every', 'device',
        'min_families', 'max_unresolved', 'max_ece', 'draws', 'context', 'exclude', 'analysis'}


def load_plan(path=DEFAULT):
    return check_plan(contract.decode(Path(path).read_bytes()))


def check_plan(p):
    require(isinstance(p, dict) and set(p) == KEYS and p['schema'] == PLAN, 'unknown plan')
    require(isinstance(p['seeds'], list) and p['seeds'] and len(set(p['seeds'])) == len(p['seeds'])
            and all(type(s) is int and s >= 0 for s in p['seeds']), 'invalid seeds')
    require(set(p['min_families']) == set(contract.SPLITS)
            and all(type(n) is int and n >= 2 for n in p['min_families'].values()), 'invalid family minimum')
    require(0 <= p['max_unresolved'] <= 1 and 0 < p['max_ece'] <= 1 and type(p['draws']) is int
            and p['draws'] >= 100, 'invalid gate')
    require(set(p['context']) == {'shared', 'own'}, 'invalid context fields')
    require(isinstance(p['exclude'], list) and all(isinstance(n, str) for n in p['exclude']), 'invalid exclusions')
    require(p['analysis'] is None or set(p['analysis']) == {'growth', 'collapse'}, 'invalid analysis features')
    return p


def name(architecture, view):
    return f'{architecture}-{view}'


def holds(split, coverage, plan):
    """Why this split cannot support its stage. An empty list means go."""
    c, out = coverage['splits'][split], []
    if c['natural_families'] < plan['min_families'][split]:
        out.append(f'too-few-openings/{split}')
    if c['unresolved'] is None or c['unresolved'] > plan['max_unresolved']:
        out.append(f'unresolved-coverage/{split}')
    if not c['outcomes']['decided']:
        out.append(f'no-decided-match/{split}')
    return out


class Study:
    def __init__(self, package, plan, out):
        self.package, self.plan, self.out = Path(package), check_plan(plan), Path(out)
        self.manifest = contract.manifest(package)
        self.fields = contract.Fields(*(tuple(plan['context'][k]) for k in ('shared', 'own')))
        self.id = digest(dict(package=self.manifest.id, plan=plan, code=store.code_id()))
        self.root = self.out/self.id
        self._data = self._bound = None

    def data(self):
        """Natural frames of the three open splits. The sealed split stays undecoded."""
        if self._data is None:
            everything = contract.load(self.package, OPEN, fields=self.fields)
            self._coverage = everything.coverage
            self._data = {s: everything.split(s).natural() for s in OPEN}
        return self._data

    def coverage(self):
        self.data()
        return self._coverage

    def prepare(self):
        """(training frames, specification, holds). Nothing is optimized."""
        data, coverage = self.data(), self.coverage()
        reasons = [r for s in OPEN for r in holds(s, coverage, self.plan)]
        for k, feature in sorted((self.plan['analysis'] or dict(growth=None, collapse=None)).items()):
            if feature not in self.manifest.names:
                reasons.append(f'analysis-feature-missing/{k}')
        train = data['train']
        absent = sorted(set(self.plan['exclude'])-set(self.manifest.names))
        reasons += [f'excluded-feature-missing/{n}' for n in absent]
        spec = inputs.fit_spec(train, set(self.plan['exclude'])-set(absent)) if len(train) else None
        for h in contract.HORIZONS:
            if spec is None or h not in inputs.history_support(spec):
                reasons.append(f'no-observed-history/{h}s')
        return train, spec, reasons

    def binding(self, train):
        if self._bound is None:
            self._bound = self._binding(train)
        return self._bound

    def _binding(self, train):
        return dict(package=self.manifest.id, data=contract.content_id(train), code=store.code_id(),
                    study=self.id, identity=self.manifest.identity(), synthetic=self.manifest.synthetic,
                    fields=dict(shared=list(self.fields.shared), own=list(self.fields.own)),
                    coverage=self.coverage()['splits']['train'])

    def settings(self, architecture, view, seed):
        from .learner import Fit
        return Fit(architecture, view, seed, **{k: self.plan[k] for k in (
            'epochs', 'batch', 'width', 'lr', 'weight_decay', 'norm', 'every', 'device')})

    def describe(self):
        train, spec, reasons = self.prepare()
        per = (len(train)+self.plan['batch']-1)//self.plan['batch']
        warnings = []
        if not self.coverage()['splits']['train']['draw_families']:
            warnings.append('no natural draw in training, draw probability is only a prior')
        return dict(study=self.id, package=self.manifest.id, synthetic=self.manifest.synthetic,
                    holds=reasons, warnings=warnings, coverage=self.coverage(),
                    snapshot_features=[n for n in self.manifest.names if contract.window(n) is None],
                    trend_features=[n for n in self.manifest.names if contract.window(n) is not None],
                    vocab=spec and spec['vocab'],
                    fits=[f'{name(*v)}-s{s}' for v in VARIANTS for s in self.plan['seeds']],
                    updates_per_fit=per*self.plan['epochs'],
                    done=sorted(p.parent.name for p in self.root.glob('fits/*/calibrated.json.gz')))

    def _folder(self, architecture, view, seed):
        return self.root/'fits'/f'{name(architecture, view)}-s{seed}'

    def fit(self, *, progress=None):
        """Fit every variant under the same budget, continuing from published checkpoints."""
        from .learner import fit
        train, spec, reasons = self.prepare()
        require(not reasons, 'fit held: '+', '.join(reasons))
        store.write(self.root/'plan.json.gz', dict(plan=self.plan, package=self.manifest.id, code=store.code_id()))
        bound = self.binding(train)
        for (architecture, view), seed in product(VARIANTS, self.plan['seeds']):
            folder = self._folder(architecture, view, seed)
            saved = sorted(folder.glob('epoch-*.json.gz'))
            state = fit(train, spec, self.settings(architecture, view, seed), bound,
                        resume=store.read(saved[-1]) if saved else None,
                        checkpoint=lambda s: store.write(folder/f'epoch-{s["epoch"]:05}.json.gz', s))
            store.write(folder/'model.json.gz', state['model'])
            if progress is not None:
                progress(dict(stage='fit', variant=name(architecture, view), seed=seed,
                              updates=state['updates'], loss=state['curve'][-1]))
        first = {}
        for (architecture, view), seed in product(VARIANTS, self.plan['seeds']):
            start = store.read(self._folder(architecture, view, seed)/'model.json.gz')['trained']
            require(first.setdefault((architecture, seed), start) == start, 'views had unequal budgets or starts')

    def _artifacts(self, architecture, view, file):
        out = [store.read(self._folder(architecture, view, s)/file) for s in self.plan['seeds']]
        bound = self.binding(self.data()['train'])
        require(all(a['binding'] == bound and (a['architecture'], a['view'], a['seed']) == (architecture, view, s)
                    and a['trained']['epochs'] == self.plan['epochs'] for a, s in zip(out, self.plan['seeds'])),
                'model belongs to other data, code or budget')
        return out

    def calibrate(self):
        """One temperature per model, from the calibration split only."""
        from .model import logits, restore
        part = self.data()['calibration']
        out = {}
        for architecture, view in VARIANTS:
            for a in self._artifacts(architecture, view, 'model.json.gz'):
                raw = logits(restore(a), inputs.encode(a['spec'], part, view))
                t = evaluate.temperature(raw, part.target, part.meta)
                done = dict(a, temperature=t['temperature'], calibration=dict(t, data=contract.content_id(part)))
                folder = self._folder(architecture, view, a['seed'])
                store.write(folder/'calibrated.json.gz', done)
                out[folder.name] = t
        return out

    def _scores(self, part, cuts):
        from .predict import Predictor
        prior = inputs.prior(self.data()['train'])
        draws = self.plan['draws']
        reports = {'prior': [evaluate.score(np.tile(prior, (len(part), 1)), part, cuts, draws=draws)]}
        raw = {}
        for architecture, view in VARIANTS:
            artifacts = self._artifacts(architecture, view, 'calibrated.json.gz')
            key = name(architecture, view)
            reports[key] = [evaluate.score(p, part, cuts, draws=draws) for p in Predictor(artifacts).probs(part)]
            raw[key] = [evaluate.score(Predictor([dict(a, temperature=1.)]).probs(part)[0], part, cuts,
                                       draws=draws)['log_loss']['mean'] for a in artifacts]
        pairs = [(name(a, 'history'), name(a, 'snapshot')) for a in ('linear', 'shared')]
        pairs += [(name('shared', v), name('linear', v)) for v in inputs.VIEWS]
        pairs += [(name(*v), 'prior') for v in VARIANTS]
        contrasts = {}
        for a, b in pairs:
            base = reports[b]*len(self.plan['seeds']) if b == 'prior' else reports[b]
            contrasts[f'{a} - {b}'] = evaluate.contrast(reports[a], base, draws=draws)
        return dict(models=reports, uncalibrated_log_loss=raw, contrasts=contrasts)

    def _gate(self, chosen, scores, split, coverage):
        reasons = holds(split, coverage, self.plan)
        if self.manifest.synthetic:
            reasons.append('synthetic-data')
        if scores['contrasts'][f'{chosen} - prior']['verdict'] != 'better':
            reasons.append('no-gain-over-prior')
        for r in scores['models'][chosen]:
            if max(v['ece'] for v in r['reliability'].values()) > self.plan['max_ece']:
                reasons.append('calibration-error')
        architecture, view = chosen.split('-')
        if any(a['calibration']['at_bound'] for a in self._artifacts(architecture, view, 'calibrated.json.gz')):
            reasons.append('temperature-at-bound')
        return dict(eligible=not reasons, reasons=sorted(set(reasons)))

    def compare(self):
        """Development comparison and the one selection the sealed split may judge."""
        data = self.data()
        cuts = evaluate.bands(data['train'], self.plan['analysis'])
        scores = self._scores(data['dev'], cuts)

        def wins(a, b):
            return scores['contrasts'][f'{a} - {b}']['verdict'] == 'better'
        view = {a: 'history' if wins(name(a, 'history'), name(a, 'snapshot')) else 'snapshot'
                for a in ('linear', 'shared')}
        # The simpler model stays unless the network beats it on the same view.
        v = view['shared']
        chosen = name('shared', v) if wins(name('shared', v), name('linear', v)) else name('linear', view['linear'])
        report = dict(schema='aoe2.referee.compare.v1', study=self.id, split='dev',
                      synthetic=self.manifest.synthetic, selected=chosen, cuts=cuts,
                      gate=self._gate(chosen, scores, 'dev', self.coverage()), **scores)
        store.write(self.root/'compare.json.gz', report)
        return report

    def _sealed(self, folder):
        """The package that holds the sealed split, checked against this study by manifest only."""
        folder = Path(folder or self.package)
        m = contract.manifest(folder)
        require(SEALED in m.splits(), 'package has no sealed split, name one with --holdout')
        if m.id != self.manifest.id:
            require(m.identity() == self.manifest.identity() and m.salt == self.manifest.salt
                    and m.synthetic == self.manifest.synthetic, 'sealed package comes from another experiment')
            require(m.identities.isdisjoint(self.manifest.identities), 'sealed package repeats known openings')
        return folder, m

    def open_holdout(self, holdout=None):
        """Spend the sealed split on one frozen selection. Another study in OUT cannot reuse it."""
        chosen = store.read(self.root/'compare.json.gz')
        require(chosen['study'] == self.id, 'comparison belongs to another study')
        _, m = self._sealed(holdout)
        receipt = dict(schema='aoe2.referee.holdout.v1', package=m.id, study=self.id,
                       selected=chosen['selected'], selection=digest(chosen))
        path = self.out/'holdout'/f'{m.id}.json.gz'
        if path.exists():
            require(store.read(path) == receipt, 'sealed split already spent on another selection')
        store.write(path, receipt)
        return receipt

    def final(self, holdout=None):
        """Score the frozen selection once. It cannot change what was selected."""
        chosen = store.read(self.root/'compare.json.gz')
        receipt = self.open_holdout(holdout)
        sealed = contract.load(self._sealed(holdout)[0], (SEALED,), fields=self.fields, receipt=receipt)
        scores = self._scores(sealed.natural(), chosen['cuts'])
        report = dict(schema='aoe2.referee.final.v1', study=self.id, split=SEALED,
                      synthetic=self.manifest.synthetic, selected=chosen['selected'], receipt=receipt,
                      coverage=sealed.coverage, gate=self._gate(chosen['selected'], scores, SEALED, sealed.coverage),
                      **scores)
        store.write(self.root/'final.json.gz', report)
        return report

    def predictor(self, chosen=None):
        from .predict import Predictor
        chosen = chosen or store.read(self.root/'compare.json.gz')['selected']
        require(chosen in {name(*v) for v in VARIANTS}, 'unknown variant')
        return Predictor(self._artifacts(*chosen.split('-'), 'calibrated.json.gz'))


def summary(report):
    """The short form for a terminal. The full tables stay in the published file."""
    models = {}
    for k, runs in report['models'].items():
        models[k] = [dict(log_loss=r['log_loss'], brier=r['brier'],
                          ece={o: round(v['ece'], 4) for o, v in r['reliability'].items()}) for r in runs]
    return dict(study=report['study'], split=report['split'], synthetic=report['synthetic'],
                selected=report['selected'], gate=report['gate'], models=models, contrasts=report['contrasts'])


def fixture_plan(plan=None, **changes):
    """Small budgets for the synthetic package. The gate still refuses synthetic data."""
    from .fixture import ANALYSIS
    p = json.loads(json.dumps(plan or load_plan()))
    p.update(epochs=4, batch=32, width=8, lr=.003, every=2, seeds=[0, 1], draws=200, max_unresolved=.5,
             min_families=dict.fromkeys(contract.SPLITS, 2), exclude=[], analysis=dict(ANALYSIS))
    p.update(changes)
    return check_plan(p)
