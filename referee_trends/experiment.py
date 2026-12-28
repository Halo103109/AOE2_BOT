"""Four equal-budget V4 fits over already checked, immutable open measurements."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import sys

import numpy as np

from training.loop.protocol import digest, require
from training.referee_data import schema
from training.referee_value import contract, evaluate, inputs

from . import FAMILIES, PLAN, ROLES
from .checkpoints import Journal, NAMES, STEPS, directory
from .trial import ARMS, BUDGET, COUNT, DISABLED, SIGNALS, TRIAL

# All arms keep the same current state and grids. No reserved housing, tech,
# control or position rate is silently added to the population-only arm.
ECONOMY_ARMY = ('stock.', 'carried.', 'unit.', 'army.', 'work.', 'structure.', 'site.', 'queue.',
                'asset.', 'ledger.', 'paid_for.', 'finished.', 'lost.', 'damage_taken.')


def specification(base, arm):
    require(arm in ARMS, 'unknown experimental view')
    excluded = []
    for name, mask in zip(base['names'], base['excluded'], strict=True):
        hide = mask
        if contract.window(name) is not None:
            key = name.split('.', 1)[1].removeprefix('relative.')
            if arm == 'population':
                hide |= key != 'population.used'
            if arm == 'economy_army':
                hide |= not key.startswith(ECONOMY_ARMY)
        excluded.append(hide)
    return dict(base, excluded=excluded)


def _load(split, report, tickets, identities):
    """One copy of each scheduled frame only, in the reviewed order. Never read a seat tensor."""
    entries = [t for t in tickets if t.match['split'] == split]
    matches = {t.match['match_id']: t.match for t in entries}
    facts = report['splits'][split]['global_measurements']
    n = facts['scheduled_frames']
    require(len(entries) == len(matches) == COUNT and n >= COUNT, 'incomplete measured prefix')
    ident = digest([split, report['prefixes'][split], facts['files_digest']])
    # This in-memory representation has a deliberately different identity from every formal package.
    m = contract.Manifest(ident, dict(schema=TRIAL, purpose='open-experiment'), schema.V4.names,
                          schema.V4.channels, '', None, matches, identities, False)
    fields = contract.Fields()
    arrays = {}
    for k, shape in [('values', (n, 2, len(m.names))),
                     ('grid', (n, 2, len(m.channels), schema.GRID, schema.GRID))]:
        arrays[k] = np.empty(shape, np.float32)
        arrays['mask' if k == 'values' else 'grid_mask'] = np.empty(shape, bool)
    shared, own, targets, meta = [], [], [], []
    outcomes = Counter(decided=0, draw=0, unresolved=0, invalid=0)
    for ticket in entries:
        result = ticket.read()
        match = ticket.match
        require(result['match'] == match, 'changed global measurement')
        ends = {r['perspective']: r['outcome'] for r in result['labels']}
        terminal = ends[1]
        outcomes['decided' if terminal in ('win', 'loss') else terminal] += 1
        for raw in result['frames']:
            if not contract.scheduled({'reason': raw['sample_reason']}):
                continue
            x, row = contract.frame(m, raw, fields)
            require(row['tick'] < match['end_tick'] and row['match'] == match['match_id']
                    and row['family'] == match['family'] and row['split'] == split
                    and set(row['sides']) == {1, 2}, 'invalid scheduled example')
            for key in arrays:
                arrays[key][len(meta)] = x[key]
            shared.append(x['shared'])
            own.append(x['own'])
            label = ends[row['sides'][0]]
            require(label in (*contract.NATURAL, 'unresolved'), 'unverified ending')
            targets.append(-1 if label == 'unresolved' else contract.NATURAL.index(label))
            meta.append(row)
        del result
    require(len(meta) == n and {r['match'] for r in meta} == set(matches)
            and outcomes == report['splits'][split]['outcomes'], 'different measured rows or outcomes')
    contract._check_relative(m.names, arrays['values'], arrays['mask'])
    return contract.Examples(m, fields, **arrays, shared=shared, own=own, target=np.array(targets, np.int64),
                             meta=meta, coverage={})


def _supported(report, tickets, plan):
    identities = frozenset(t.match[k] for t in tickets for k in (*contract.UNIQUE, 'family', 'opening'))
    coverage, data, holds = {}, {}, []
    for split in ('train', 'calibration', 'dev'):
        whole = _load(split, report, tickets, identities)
        if split == 'train':
            spec = inputs.fit_spec(whole.natural(), plan['exclude'])
        # Context refusals are identical in all four views. Use the full history
        # view to flag out-of-range features without changing a comparison set.
        status, reasons = inputs.support(spec, whole, 'history')
        stats = coverage[split] = evaluate.coverage(whole, status, reasons, {})
        if min(stats['share'], stats['scorable']['share']) < plan['min_support']:
            holds.append('support-coverage/'+split)
        keep = (np.array(status) != inputs.REFUSED) & (whole.target >= 0)
        require(evaluate.on_schedule(whole).all(), 'event-only example in experiment')
        part = data[split] = whole.take(keep)
        stats['included'] = evaluate.fitted(part)
        if stats['included']['families'] != FAMILIES or not np.any(part.target != 1):
            holds.append('missing-supported-natural-families/'+split)
        stats['usable_history'] = {}
        for w in schema.WINDOWS_S:
            indices = [schema.V4.names.index(f'per_s_{w}.{name}') for name in SIGNALS]
            valid = part.mask[:, :, indices].all(axis=(1, 2))
            stats['usable_history'][str(w)] = int(valid.sum())
            if not valid.any():
                holds.append(f'missing-supported-history/{split}/{w}')
        del whole
    for source in {t.inputs for t in tickets}:
        source.check()
    return data, spec, coverage, holds


def _protocol(ready, data, specs, support):
    import torch
    from training.referee_value import learner, model

    train = data['train']
    ids = {s: contract.content_id(part) for s, part in data.items()}
    binding = dict(package=train.manifest.id, data=ids['train'], code=ready['source']['learner_code'],
                   identity=dict(schema=TRIAL), proof=None, synthetic=False, **DISABLED)
    fits = {}
    for arm in ARMS:
        view = 'snapshot' if arm == 'snapshot' else 'history'
        fits[arm] = dict(settings=asdict(learner.Fit(view=view, **BUDGET)), spec=digest(specs[arm]))
    net = model.Referee(inputs.sizes(specs['snapshot']), architecture=BUDGET['architecture'],
                        width=BUDGET['width'], seed=BUDGET['seed'])
    initial = digest({k: t.tolist() for k, t in net.state_dict().items()})
    return dict(schema=TRIAL, evidence=ready['evidence'], source=ready['source'], budget=BUDGET, fits=fits,
                binding=binding, data=ids, rows={s: len(d) for s, d in data.items()}, support=support,
                initial=initial, checkpoint_schema=learner.CHECKPOINT,
                runtime=dict(python=sys.version.split()[0], numpy=str(np.__version__), torch=str(torch.__version__),
                             threads=torch.get_num_threads()), **DISABLED)


class _Pause(Exception):
    pass


def _train(journal, train, specs, limit):
    from training.referee_value import learner

    before = journal.steps

    def checkpoint(state):
        journal.record(state)
        if journal.steps-before == limit and journal.steps < len(STEPS):
            raise _Pause

    for arm in ARMS:
        previous = journal.states.get(arm)
        if previous and previous['epoch'] == BUDGET['epochs']:
            continue
        settings = learner.Fit(**journal.plan['fits'][arm]['settings'])
        learner.fit(train, specs[arm], settings, journal.plan['binding'], resume=previous, checkpoint=checkpoint)
    require(journal.steps == len(STEPS), 'unequal budgets')


def _logits(artifact, part):
    from training.referee_value import model
    return model.logits(model.restore(artifact), inputs.encode(artifact['spec'], part, artifact['view']))


def _calibrate(journal, cal):
    require({r['split'] for r in cal.meta} == {'calibration'}, 'temperature requires calibration only')
    calibrated = {}
    for arm in ARMS:
        artifact = journal.states[arm]['model']
        t = evaluate.temperature(_logits(artifact, cal), cal.target, cal.meta)
        calibrated[arm] = dict(artifact, temperature=t['temperature'],
                               calibration=dict(t, data=journal.plan['data']['calibration']))
    # Read back the frozen models before calling the development scorer.
    return journal.freeze(calibrated)


def _score(models, train, dev, plan, support):
    require({r['split'] for r in dev.meta} == {'dev'}, 'development scoring only')
    cuts = evaluate.bands(train, plan['analysis'])
    draws = plan['draws']
    prior = np.tile(inputs.prior(train), (len(dev), 1))
    scores = dict(prior=evaluate.score(prior, dev, cuts, draws=draws))
    details, warnings = {}, []
    for s in ROLES:
        if not support[s]['included']['draw_families']:
            warnings.append('no-natural-draw/'+s)
    for arm, a in models.items():
        logits = _logits(a, dev)
        p = evaluate.probabilities(logits, a['temperature'])
        other = evaluate.probabilities(_logits(a, dev.swapped()), a['temperature'])
        error = float(abs(p-other[:, ::-1]).max())
        require(error < 1.e-5, 'seat symmetry failure')
        score = scores[arm] = evaluate.score(p, dev, cuts, draws=draws)
        raw = evaluate.losses(evaluate.probabilities(logits), dev.target)
        details[arm] = dict(calibration=a['calibration'], max_swap_error=error,
                            max_sum_error=float(abs(p.sum(1)-1).max()),
                            uncalibrated={k: evaluate.interval(evaluate.by_family(x, dev.meta), draws=draws)
                                          for k, x in raw.items()})
        if a['calibration']['at_bound']:
            warnings.append('temperature-at-bound/'+arm)
        if max(v['ece'] for v in score['reliability'].values()) > plan['max_ece']:
            warnings.append('ece-above-formal-limit/'+arm)
    pairs = [(a, 'prior') for a in ARMS]+[(a, 'snapshot') for a in ARMS[1:]]
    pairs += [('history', 'population'), ('history', 'economy_army')]
    paired = {a+'-minus-'+b: evaluate.contrast([scores[a]], [scores[b]], draws=draws) for a, b in pairs}
    return dict(split='dev', outcomes=list(contract.NATURAL), support=support, metrics=scores, details=details,
                paired=paired, bootstrap=dict(unit='opening-family', draws=draws, level=.95), warnings=warnings)


def execute(ready, tickets, out, *, resume, limit, expected_tip):
    require(ready['status'] == 'EVIDENCE_READY' and ready['evidence'] == digest(ready['source']),
            'invalid experiment evidence')
    report = ready['source']['audit']
    plan = json.loads(PLAN.read_bytes())
    require(digest(plan) == report['gaps']['plan_sha256'], 'formal plan changed after review')
    data, base, support, holds = _supported(report, tickets, plan)
    if holds:
        return dict(ready, status='BLOCKED', support_checked=True, support=support, holds=holds)
    import torch
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        specs = {arm: specification(base, arm) for arm in ARMS}
        protocol = _protocol(ready, data, specs, support)
        with directory(out, create=not resume) as (root, count):
            require(not resume or count, 'missing experiment protocol for resume')
            journal = Journal(root, count, protocol)
            require(expected_tip is None or journal.tip == expected_tip, 'different retained checkpoint digest')
            if count == len(NAMES):
                return dict(journal.completed(), resumed=True, new_checkpoints=0, real_fit=False)
            start = journal.steps
            try:
                _train(journal, data['train'], specs, limit)
            except _Pause:
                return dict(status='PAUSED', real_fit=True, run=journal.run, evidence=ready['evidence'],
                            checkpoints=journal.steps, new_checkpoints=journal.steps-start, tip=journal.tip,
                            total_checkpoints=len(STEPS), support_checked=True, probability_scores=None, **DISABLED)
            models, key = _calibrate(journal, data['calibration'])
            scores = _score(models, data['train'], data['dev'], plan, support)
            return dict(journal.finish(scores, key), real_fit=True, resumed=resume, new_checkpoints=journal.steps-start)
    finally:
        torch.set_num_threads(threads)
