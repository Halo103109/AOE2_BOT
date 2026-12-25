"""One frozen experiment: matched fits, calibration, development comparison, sealed final.

Stages publish immutable files under OUT/<study id>. The study id covers the
package, plan, source code and the frozen proof: the complete open collection and
the sealed schedule chosen with it. Models, selection, receipt and final report name
the same proof. PyTorch is imported only by stages that need it.

The sealed games live in their own package. No stage before `final` opens it, and `final` needs a
receipt that `authorize` wrote into the study registry, which is separate from OUT.
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np

from training.loop.protocol import digest, require
from training.open_data import gate
from training.referee_data import registry as studies

from . import contract, evaluate, inputs, readiness, store
from .contract import OPEN, SEALED

PLAN = 'aoe2.referee.plan.v2'
COMPARE, FINAL = 'aoe2.referee.compare.v3', 'aoe2.referee.final.v3'
DEFAULT = Path(__file__).with_name('plan-v2.json')
VARIANTS = tuple(product(('linear', 'shared'), inputs.VIEWS))
KEYS = {'schema', 'seeds', 'epochs', 'batch', 'width', 'lr', 'weight_decay', 'norm', 'every', 'device',
        'min_families', 'min_support', 'max_unresolved', 'max_ece', 'draws', 'context', 'exclude', 'analysis'}


def load_plan(path=DEFAULT):
    return check_plan(contract.decode(Path(path).read_bytes()))


def check_plan(p):
    require(isinstance(p, dict) and set(p) == KEYS and p['schema'] == PLAN, 'unknown plan')
    require(isinstance(p['seeds'], list) and p['seeds'] and len(set(p['seeds'])) == len(p['seeds'])
            and all(type(s) is int and s >= 0 for s in p['seeds']), 'invalid seeds')
    require(set(p['min_families']) == set(contract.SPLITS)
            and all(type(n) is int and n >= 2 for n in p['min_families'].values()), 'invalid family minimum')
    require(0 < p['min_support'] <= 1 and 0 <= p['max_unresolved'] <= 1 and 0 < p['max_ece'] <= 1
            and type(p['draws']) is int and p['draws'] >= 100, 'invalid gate')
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


def unsupported(split, support, plan):
    """Why the answered frames cannot stand for the whole split. The same rule holds for every split.

    Openings are counted over answered fixed-minute frames of games with a natural end. A seat-swapped
    match, a refused frame or one picked because of a later event adds no opening.
    """
    scorable, out = support['scorable'], []
    if not scorable['supported_families']:
        out.append(f'no-supported-prediction/{split}')
    elif scorable['supported_families'] < plan['min_families'][split]:
        out.append(f'too-few-supported-openings/{split}')
    if min(support['share'], scorable['share']) < plan['min_support']:
        out.append(f'support-coverage/{split}')
    return out


class Study:
    """synthetic=True is the separate entry for public test packages. Its gate can never pass."""
    def __init__(self, package, plan, out, *, synthetic=False, registry=None, collection=None, sources=None):
        self.package, self.plan, self.out = Path(package), check_plan(plan), Path(out)
        self.manifest = contract.manifest(package, synthetic=synthetic)
        require(self.manifest.seal is None, 'sealed package: name it with --holdout')
        # What proves that the package is the whole planned schedule. A formal fit needs it.
        self.collection = None if collection is None else readiness.bind(collection, self.manifest, sources)
        self.proof = self.collection and self.collection['proof']
        self._behind = collection, sources
        self.fields = contract.Fields(*(tuple(plan['context'][k]) for k in ('shared', 'own')))
        self.id = digest(dict(package=self.manifest.id, plan=plan, code=store.code_id(), proof=self.proof))
        self.root = self.out/self.id
        self._registry = registry
        self._data = self._train = self._bound = None

    def outdated(self, schedule=None):
        """Why sealed games made by this code could never match this package. See readiness.outdated."""
        return readiness.outdated(self.manifest, schedule or (self.collection and self.collection['sealed_schedule']))

    advice = staticmethod(readiness.advice)     # for the host, which imports no model code

    def admitted(self, home=None):
        """Raise unless a preregistered study has its registration, its diagnosis and the admission of this head.

        The fit, the recording permit, every recording batch and the final authorization ask this one question.
        home is the recorded study, by default the one named as sources. Other studies are asked nothing.
        """
        folder, sources = self._behind
        gate.permit_referee(self.collection['plan'], self.collection['study'], home or sources, folder)

    def data(self):
        """Usable frames of the three open splits, unresolved games included."""
        if self._data is None:
            everything = contract.load(self.package, OPEN, fields=self.fields, synthetic=self.manifest.synthetic)
            self._coverage = everything.coverage
            self._data = {s: everything.split(s) for s in OPEN}
        return self._data

    def coverage(self):
        self.data()
        return self._coverage

    def training(self):
        """(frames to fit, specification or None). A frame the model would refuse is not fitted either."""
        if self._train is None:
            train = self.data()['train'].natural()
            missing = set(self.plan['exclude'])-set(self.manifest.names)
            spec = inputs.fit_spec(train, set(self.plan['exclude'])-missing) if len(train) else None
            if spec:
                train = train.take(self._answered(spec, train))
            self._train = train, spec
        return self._train

    def _answered(self, spec, part):
        # Refusal depends on context only, which both views share.
        return np.array(inputs.support(spec, part, 'history')[0]) != inputs.REFUSED

    def _support(self, spec, part, view='history', cuts=None):
        return evaluate.coverage(part, *inputs.support(spec, part, view), cuts or {})

    def prepare(self):
        """(training frames, specification, holds). Nothing is optimized."""
        data, coverage = self.data(), self.coverage()
        train, spec = self.training()
        reasons = [r for s in OPEN for r in holds(s, coverage, self.plan)]
        for k, feature in sorted((self.plan['analysis'] or dict(growth=None, collapse=None)).items()):
            if feature not in self.manifest.names:
                reasons.append(f'analysis-feature-missing/{k}')
        reasons += [f'excluded-feature-missing/{n}' for n in sorted(set(self.plan['exclude'])-set(self.manifest.names))]
        for h in contract.HORIZONS:
            if spec is None or h not in inputs.history_support(spec):
                reasons.append(f'no-observed-history/{h}s')
        if spec is None:
            reasons.append('no-supported-prediction/train')
        else:
            reasons += unsupported('train', self._support(spec, data['train']), self.plan)
        return train, spec, reasons

    def binding(self, train):
        if self._bound is None:
            self._bound = self._binding(train)
        return self._bound

    def _binding(self, train):
        return dict(package=self.manifest.id, data=contract.content_id(train), code=store.code_id(),
                    study=self.id, proof=self.proof, identity=self.manifest.identity(), synthetic=self.manifest.synthetic,
                    fields=dict(shared=list(self.fields.shared), own=list(self.fields.own)),
                    coverage=dict(self.coverage()['splits']['train'], fitted=evaluate.fitted(train)))

    def settings(self, architecture, view, seed):
        from .learner import Fit
        return Fit(architecture, view, seed, **{k: self.plan[k] for k in (
            'epochs', 'batch', 'width', 'lr', 'weight_decay', 'norm', 'every', 'device')})

    def describe(self):
        train, spec, reasons = self.prepare()
        per = (len(train)+self.plan['batch']-1)//self.plan['batch']
        warnings = []
        if not evaluate.fitted(train)['draw_families']:
            warnings.append('no natural draw among the fitted frames, draw probability is only a prior')
        support = {s: self._support(spec, self.data()[s]) for s in OPEN if len(self.data()[s])} if spec else {}
        # Known before any fit, so an unanswerable dev or calibration split need not cost a training run.
        warnings += [r for s in ('dev', 'calibration') if s in support for r in unsupported(s, support[s], self.plan)]
        report = dict(holds=reasons, coverage=self.coverage(), support=support)
        return dict(study=self.id, proof=self.proof, package=self.manifest.id, synthetic=self.manifest.synthetic,
                    **report, warnings=warnings, formal=readiness.describe(self, report),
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
        train, spec, reasons = self.prepare()
        if not self.manifest.synthetic:
            reasons = self.describe()['formal']['reasons']
        hint = None if self.manifest.synthetic else readiness.advice(self.outdated())
        require(not reasons, 'fit held: '+', '.join(reasons)+(f'. {hint}' if hint else ''))
        if not self.manifest.synthetic:
            self.admitted()
        from .learner import fit
        store.write(self.root/'plan.json.gz', dict(plan=self.plan, package=self.manifest.id, code=store.code_id(),
                                                    proof=self.proof))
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
        # The study id depends on the proof, so without it no stage would find or judge the right models.
        require(self.manifest.synthetic or self.proof, 'formal stages need the collection behind this package')
        out = [store.read(self._folder(architecture, view, s)/file) for s in self.plan['seeds']]
        require(all('proof' in a['binding'] for a in out), 'older model without a frozen proof, fit it again')
        bound = self.binding(self.training()[0])
        require(all(a['binding'] == bound and (a['architecture'], a['view'], a['seed']) == (architecture, view, s)
                    and a['trained']['epochs'] == self.plan['epochs'] for a, s in zip(out, self.plan['seeds'])),
                'model belongs to other data, code or budget')
        return out

    def calibrate(self):
        """One temperature per model, from answered fixed-minute frames of the calibration split only."""
        whole, spec = self.data()['calibration'], self.training()[1]
        reasons = unsupported('calibration', self._support(spec, whole), self.plan)
        require(not reasons, 'calibration held: '+', '.join(reasons))
        from .model import logits, restore
        part = whole.take(self._answered(spec, whole) & (whole.target >= 0) & evaluate.on_schedule(whole))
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

    def _calibrated(self):
        return {name(*v): self._artifacts(*v, 'calibrated.json.gz') for v in VARIANTS}

    def _scores(self, part, cuts):
        """Judge with the real Predictor. Only frames it answers are scored, and coverage says how many those are.

        Fixed minutes decide. Frames chosen because of a later event are reported apart and decide nothing.
        """
        from .predict import Predictor
        prior, draws = inputs.prior(self.training()[0]), self.plan['draws']
        natural, minute = part.target >= 0, evaluate.on_schedule(part)
        support, reports, raw, events = {}, {}, {}, {}
        for key, artifacts in self._calibrated().items():
            status, reasons, probs = Predictor(artifacts).judge(part)
            support[key] = evaluate.coverage(part, status, reasons, cuts)
            answered = np.array(status) != inputs.REFUSED
            keep, late = (natural & answered & k for k in (minute, ~minute))
            if late.any():
                events[key] = [evaluate.score(p[late], part.take(late), cuts, draws=draws) for p in probs]
                events.setdefault('prior', [evaluate.score(np.tile(prior, (int(late.sum()), 1)), part.take(late), cuts,
                                                           draws=draws)])
            if not keep.any():
                continue
            judged = part.take(keep)
            reports.setdefault('prior', [evaluate.score(np.tile(prior, (len(judged), 1)), judged, cuts, draws=draws)])
            reports[key] = [evaluate.score(p[keep], judged, cuts, draws=draws) for p in probs]
            raw[key] = [evaluate.score(Predictor([dict(a, temperature=1.)]).judge(part)[2][0][keep], judged, cuts,
                                       draws=draws)['log_loss']['mean'] for a in artifacts]
        contrasts = {}
        if reports:
            pairs = [(name(a, 'history'), name(a, 'snapshot')) for a in ('linear', 'shared')]
            pairs += [(name('shared', v), name('linear', v)) for v in inputs.VIEWS]
            pairs += [(name(*v), 'prior') for v in VARIANTS]
            for a, b in pairs:
                base = reports[b]*len(self.plan['seeds']) if b == 'prior' else reports[b]
                contrasts[f'{a} - {b}'] = evaluate.contrast(reports[a], base, draws=draws)
        return dict(support=support, models=reports, uncalibrated_log_loss=raw, contrasts=contrasts, events=events)

    def _gate(self, chosen, scores, split, coverage):
        reasons = holds(split, coverage, self.plan)
        if self.manifest.synthetic:
            reasons.append('synthetic-data')
        for support in [scores['support'][chosen]] if chosen else scores['support'].values():
            reasons += unsupported(split, support, self.plan)
        if chosen and scores['models']:
            if scores['contrasts'][f'{chosen} - prior']['verdict'] != 'better':
                reasons.append('no-gain-over-prior')
            for r in scores['models'][chosen]:
                if max(v['ece'] for v in r['reliability'].values()) > self.plan['max_ece']:
                    reasons.append('calibration-error')
            if any(a['calibration']['at_bound'] for a in self._calibrated()[chosen]):
                reasons.append('temperature-at-bound')
        return dict(eligible=not reasons, reasons=sorted(set(reasons)))

    def _frozen(self):
        """Digest of every calibrated model, so a selection names weights and not only a variant."""
        return {f'{k}-s{a["seed"]}': digest(a) for k, artifacts in self._calibrated().items() for a in artifacts}

    def compare(self):
        """Development comparison and the one selection the sealed games may judge."""
        train, spec = self.training()
        cuts = evaluate.bands(train, self.plan['analysis'])
        scores = self._scores(self.data()['dev'], cuts)

        def wins(a, b):
            return scores['contrasts'][f'{a} - {b}']['verdict'] == 'better'
        chosen = None       # without one supported prediction there is nothing to select
        if scores['models']:
            view = {a: 'history' if wins(name(a, 'history'), name(a, 'snapshot')) else 'snapshot'
                    for a in ('linear', 'shared')}
            # The simpler model stays unless the network beats it on the same view.
            v = view['shared']
            chosen = name('shared', v) if wins(name('shared', v), name('linear', v)) else name('linear', view['linear'])
        report = dict(schema=COMPARE, study=self.id, proof=self.proof, split='dev',
                      synthetic=self.manifest.synthetic, selected=chosen, cuts=cuts, scope=inputs.scope(spec),
                      artifacts=self._frozen(), gate=self._gate(chosen, scores, 'dev', self.coverage()), **scores)
        store.write(self.root/'compare.json.gz', report)
        return report

    def _selection(self):
        """The published comparison, still describing exactly the models on disk."""
        chosen = store.read(self.root/'compare.json.gz')
        require(chosen['schema'] == COMPARE, 'older comparison without a frozen proof, fit and compare again')
        require((chosen['study'], chosen['proof']) == (self.id, self.proof), 'comparison belongs to another study')
        require(chosen['selected'], 'nothing was selected: '+', '.join(chosen['gate']['reasons']))
        require(chosen['artifacts'] == self._frozen(), 'models changed after the selection')
        return chosen

    def registry(self):
        require(self._registry is not None, 'final needs the study registry')
        if not isinstance(self._registry, studies.Registry):
            self._registry = studies.Registry(self._registry)
        root, out = self._registry.root, self.out.resolve()
        require(root != out and root not in out.parents and out not in root.parents,
                'keep the study registry apart from the results')
        return self._registry

    def _sealed(self, folder):
        """The sealed package, checked against this study by its manifest only."""
        m = contract.manifest(folder, synthetic=self.manifest.synthetic)
        require(m.seal is not None, 'package has no sealed split')
        require(m.seal == self.registry().id, 'sealed package belongs to another study registry')
        require(m.identity() == self.manifest.identity() and m.salt == self.manifest.salt,
                'sealed package comes from another experiment')
        require(m.identities.isdisjoint(self.manifest.identities), 'sealed package repeats known openings')
        return m

    def _declared(self, holdout):
        """(games, their tasks) of the sealed export request. Invented data may also name its sealed package."""
        if Path(holdout).is_dir():
            m = self._sealed(holdout)
            require(m.synthetic, 'name the sealed export request, a package does not say which task a game fills')
            return studies.games(m.raw), None
        from training.referee_data import replay
        body = replay.request(contract.decode(Path(holdout).read_bytes()), Path(holdout).parent)
        require(body['seal'] == self.registry().id and body['salt'] == self.manifest.salt
                and body['fixture'] == self.manifest.synthetic, 'sealed request comes from another experiment')
        found = replay.declared(body)
        require(self.manifest.identities.isdisjoint(v for row in found for v in row),
                'sealed request repeats known openings')
        if not self.manifest.synthetic:
            readiness.check_sealed(self.collection, body['schedule'])
        return found, replay.assignments(body)

    def _receipt(self, chosen, games, tasks, permit):
        return dict(study=self.id, selection=digest(chosen), selected=chosen['selected'], package=self.manifest.id,
                    synthetic=self.manifest.synthetic, salt=self.manifest.salt, games=games, proof=self.proof,
                    tasks=tasks, permit=permit)

    def authorize(self, holdout):
        """Spend the named sealed games on the frozen selection. Cannot be undone.

        Real games need the recording permit of this very selection, and their host must have finished all of
        them. The host reads its own recordings again for that. Nothing about a result is read or told.
        """
        chosen = self._selection()
        require(self.manifest.synthetic or chosen['gate']['eligible'],
                'selection failed on dev: '+', '.join(chosen['gate']['reasons']))
        if not self.manifest.synthetic:
            require(self.collection, 'the frozen sealed schedule is needed, name the collection')
            require(not self.collection['holds'], 'collection held: '+', '.join(self.collection['holds']))
            self.admitted()
        games, tasks = self._declared(holdout)
        if self.manifest.synthetic:
            return self.registry().authorize(**self._receipt(chosen, games, tasks, None))
        permit, _ = self.registry().permit(self.proof['schedule'])
        return self.registry().authorize(plan=self.collection['sealed_schedule'],
                                         **self._receipt(chosen, games, tasks, permit))

    def final(self, holdout):
        """Score the authorized selection once. A repeat returns the recorded result and opens no sealed row."""
        chosen, m = self._selection(), self._sealed(holdout)
        registry = self.registry()
        games = studies.games(m.raw)
        issued = registry.issued(games)
        require(issued, 'no holdout authorization for this selection')
        # Only the permit and the pairing of recordings and tasks come from the receipt. All else must be this study's own.
        receipt = registry.receipt(**self._receipt(chosen, games, issued['tasks'], issued['permit']))
        report = registry.result(receipt)
        if not self.manifest.synthetic:
            readiness.check_exported(self.collection, receipt, m.raw['matches'])
        if report is None:
            sealed = contract.load(holdout, (SEALED,), fields=self.fields, synthetic=self.manifest.synthetic,
                                   registry=registry, receipt=receipt)
            scores = self._scores(sealed, chosen['cuts'])
            report = registry.settle(receipt, dict(
                schema=FINAL, study=self.id, proof=self.proof, split=SEALED, synthetic=self.manifest.synthetic,
                selected=chosen['selected'], receipt=receipt, holdout=m.id, coverage=sealed.coverage,
                gate=self._gate(chosen['selected'], scores, SEALED, sealed.coverage), **scores))
        store.write(self.root/'final.json.gz', report)
        return report

    def predictor(self, chosen=None):
        from .predict import Predictor
        chosen = chosen or self._selection()['selected']
        require(chosen in {name(*v) for v in VARIANTS}, 'unknown variant')
        return Predictor(self._artifacts(*chosen.split('-'), 'calibrated.json.gz'))


def _brief(models):
    return {k: [dict(log_loss=r['log_loss'], brier=r['brier'],
                     ece={o: round(v['ece'], 4) for o, v in r['reliability'].items()}) for r in runs]
            for k, runs in models.items()}


def summary(report):
    """The short form for a terminal. The full tables stay in the published file."""
    support = {k: {n: v for n, v in s.items() if n != 'strata'} for k, s in report['support'].items()}
    return dict(study=report['study'], split=report['split'], synthetic=report['synthetic'],
                selected=report['selected'], gate=report['gate'], support=support, models=_brief(report['models']),
                contrasts=report['contrasts'], event_frames=_brief(report['events']))


def fixture_plan(plan=None, **changes):
    """Small budgets for the synthetic package. The gate still refuses synthetic data."""
    from .fixture import ANALYSIS
    p = json.loads(json.dumps(plan or load_plan()))
    p.update(epochs=4, batch=32, width=8, lr=.003, every=2, seeds=[0, 1], draws=200, max_unresolved=.5,
             min_families=dict.fromkeys(contract.SPLITS, 2), exclude=[], analysis=dict(ANALYSIS))
    p.update(changes)
    return check_plan(p)
