"""Four equal-budget V4 fits over already checked, immutable open measurements."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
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


@contextmanager
def _runtime(device):
    """One process, one device. Pin stable settings only, never free memory or timing."""
    import torch
    from training.referee_value import learner

    require(device in ('cpu', 'cuda'), 'unknown experiment device')
    with learner._repeatable(device):
        threads = torch.get_num_threads()
        runtime = dict(python=sys.version.split()[0], numpy=str(np.__version__), torch=str(torch.__version__),
                       device=device, threads=1, deterministic=True, dtype='float32')
        if device == 'cuda':
            index = torch.cuda.current_device()
            gpu = torch.cuda.get_device_properties(index)
            runtime.update(index=index, gpu=gpu.name, capability=[gpu.major, gpu.minor],
                           memory_bytes=gpu.total_memory, cuda=torch.version.cuda,
                           cudnn=torch.backends.cudnn.version(), cublas=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                           tf32=False)
            matmul = torch.backends.cuda.matmul
            cudnn = torch.backends.cudnn
            saved = matmul.allow_tf32, cudnn.allow_tf32, cudnn.benchmark
        try:
            torch.set_num_threads(1)
            if device == 'cuda':
                matmul.allow_tf32 = cudnn.allow_tf32 = cudnn.benchmark = False
            yield runtime
        finally:
            if device == 'cuda':
                matmul.allow_tf32, cudnn.allow_tf32, cudnn.benchmark = saved
            torch.set_num_threads(threads)


def _protocol(ready, data, specs, support, runtime):
    from training.referee_value import learner, model

    # Keep the reviewed evidence (including its CPU reference budget) device independent.
    budget = dict(BUDGET, device=runtime['device'])
    train = data['train']
    ids = {s: contract.content_id(part) for s, part in data.items()}
    binding = dict(package=train.manifest.id, data=ids['train'], code=ready['source']['learner_code'],
                   identity=dict(schema=TRIAL), proof=None, synthetic=False, **DISABLED)
    fits = {}
    for arm in ARMS:
        view = 'snapshot' if arm == 'snapshot' else 'history'
        fits[arm] = dict(settings=asdict(learner.Fit(view=view, **budget)), spec=digest(specs[arm]))
    net = model.Referee(inputs.sizes(specs['snapshot']), architecture=budget['architecture'],
                        width=budget['width'], seed=budget['seed'])
    initial = digest({k: t.tolist() for k, t in net.state_dict().items()})
    return dict(schema=TRIAL, evidence=ready['evidence'], source=ready['source'], budget=budget, fits=fits,
                binding=binding, data=ids, rows={s: len(d) for s, d in data.items()}, support=support,
                initial=initial, checkpoint_schema=learner.CHECKPOINT, runtime=runtime, **DISABLED)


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


def restore_states(states, device):
    """Read-only device round trip. AdamW counters remain on CPU as in the fitter."""
    import torch
    from training.referee_value import learner, model

    with _runtime(device) as runtime:
        for arm in ARMS:
            state = states[arm]
            net = model.restore(state['model']).to(device)
            params = list(net.parameters())
            opt = torch.optim.AdamW(params, lr=BUDGET['lr'], weight_decay=BUDGET['weight_decay'], foreach=False)
            learner._load(opt, params, state['optimizer'], state['updates'])
            require(all(p.device.type == device and all(opt.state[p][k].device == p.device
                        for k in ('exp_avg', 'exp_avg_sq')) for p in params), 'wrong restore device')
            # No arithmetic is involved in an FP32 copy. Only the forward passes use tolerances.
            tensors = {k: t.detach().cpu().tolist() for k, t in net.state_dict().items()}
            require(tensors == state['model']['tensors'] and learner._dump(opt, params) == state['optimizer'],
                    'weight or optimizer restore mismatch')
    return dict(runtime=runtime, arms=list(ARMS), weights_checked=True, optimizer_checked=True, updates=0)


LOGIT_TOLERANCE = dict(atol=1.e-5, rtol=1.e-4)


def _logits(artifact, part, device):
    from training.referee_value import model
    encoded = inputs.encode(artifact['spec'], part, artifact['view'])
    logits = model.logits(model.restore(artifact), encoded, device=device)
    require(bool(np.isfinite(logits).all()), 'non-finite experiment logits')
    error = None
    if device == 'cuda':
        # Compare identical frozen weights and inputs, never independently optimized models.
        reference = model.logits(model.restore(artifact), encoded, device='cpu')
        error = float(abs(logits-reference).max())
        require(np.allclose(logits, reference, **LOGIT_TOLERANCE),
                f'CUDA/CPU logits outside tolerance (max absolute error {error})')
    return logits, error


def _calibrate(journal, cal):
    require({r['split'] for r in cal.meta} == {'calibration'}, 'temperature requires calibration only')
    calibrated = {}
    for arm in ARMS:
        artifact = journal.states[arm]['model']
        logits, error = _logits(artifact, cal, journal.plan['budget']['device'])
        t = evaluate.temperature(logits, cal.target, cal.meta)
        calibrated[arm] = dict(artifact, temperature=t['temperature'],
                               calibration=dict(t, data=journal.plan['data']['calibration'],
                                                max_cpu_logit_error=error))
    # Read back the frozen models before calling the development scorer.
    return journal.freeze(calibrated)


def _score(models, train, dev, plan, support, device):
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
        logits, direct_error = _logits(a, dev, device)
        p = evaluate.probabilities(logits, a['temperature'])
        swapped, swapped_error = _logits(a, dev.swapped(), device)
        other = evaluate.probabilities(swapped, a['temperature'])
        error = float(abs(p-other[:, ::-1]).max())
        require(error < 1.e-5, 'seat symmetry failure')
        score = scores[arm] = evaluate.score(p, dev, cuts, draws=draws)
        raw = evaluate.losses(evaluate.probabilities(logits), dev.target)
        details[arm] = dict(calibration=a['calibration'], max_swap_error=error,
                            max_cpu_logit_error=direct_error, swapped_max_cpu_logit_error=swapped_error,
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
                paired=paired, bootstrap=dict(unit='opening-family', draws=draws, level=.95), warnings=warnings,
                cpu_logit_tolerance=LOGIT_TOLERANCE if device == 'cuda' else None)


def execute(ready, tickets, out, *, resume, limit, expected_tip, device='cpu'):
    require(ready['status'] == 'EVIDENCE_READY' and ready['evidence'] == digest(ready['source']),
            'invalid experiment evidence')
    report = ready['source']['audit']
    plan = json.loads(PLAN.read_bytes())
    require(digest(plan) == report['gaps']['plan_sha256'], 'formal plan changed after review')
    with _runtime(device) as runtime:
        data, base, support, holds = _supported(report, tickets, plan)
        if holds:
            return dict(ready, status='BLOCKED', support_checked=True, support=support, holds=holds)
        specs = {arm: specification(base, arm) for arm in ARMS}
        protocol = _protocol(ready, data, specs, support, runtime)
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
                            runtime=runtime, budget=protocol['budget'], data=protocol['data'], progress=journal.progress,
                            total_checkpoints=len(STEPS), support_checked=True, probability_scores=None, **DISABLED)
            models, key = _calibrate(journal, data['calibration'])
            scores = _score(models, data['train'], data['dev'], plan, support, device)
            return dict(journal.finish(scores, key), real_fit=True, resumed=resume, new_checkpoints=journal.steps-start)
