"""Read-only check of what an imitation policy could learn, and what it did learn.

    python -m tools.loop_policy_diagnosis STUDY            data and simple baselines, no torch
    python -m tools.loop_policy_diagnosis STUDY --model    also the frozen clone in heads/clone

STUDY is the frozen folder with protocol.json.gz. Only the finished train and dev
references and their clone shards are opened, plus heads/clone with --model. Test,
league, unseen opponents, V, Q and PPO files are never opened. Nothing is written,
fitted or gated.

Three baselines never see the game. "delegate" always picks action 0. "prior" picks
the legal action the teacher chose most often in training decisions with a choice,
every opening weighing the same. "mask" does so separately for each exact set of
legal actions and falls back to "prior" for a set absent from training. Equal shares
go to the lower action number.

"after_contact" looks at decisions with a choice while fewer than three screens are
visible: recent_drop if the last decision with three or more was at most 60 game
seconds ago, never_seen if the game had none so far. A drop may mean lost sight,
deaths or retreat. The record does not tell which. Choices are intents, not payments.

The combined_* groups hold decisions where screen_scout_full is legal: switches with
and without a visible spearman line, and any decision with fewer than three visible
screens. teacher_changed holds decisions with a choice where the teacher's action
differs from its previous such decision in that game.

All scores predict the teacher's action in states the teacher itself reached. They
say nothing about payments, states the policy would reach, or winning.

Run from the project root without AOE2_sim on PYTHONPATH. That checkout has its
own package named tools, which would hide this one.

Exit status: 0 report printed, 2 missing, damaged or foreign evidence.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import fmean
import sys
from types import SimpleNamespace
import zlib

from training.loop import archive, data, games, league, metrics, response, shards
from training.loop.actions import ACTIONS, COMBINED, extra_names
from training.loop.observation import FIELDS
from training.loop.protocol import digest, require
from training.loop.representation import TABLES

SCHEMA = 'ab.loop.policy-diagnosis.v1'
SPLITS = ('train', 'dev')
STRATA = ('controllable', 'switch', 'switch_now', 'first_switch', 'first_switch_now',
          'combined_spears', 'combined_no_spears', 'combined_few_screens', 'teacher_changed')
LINES = dict(archer='bows', skirmisher='screens', scout='scouts', mix='bows+screens', bank='bank')
SIDES = {'bows': 'bows', 'bows+screens': 'bows+counter', 'delegate': 'delegate',
         **dict.fromkeys(('screens', 'scouts', 'screens+scouts'), 'counter')}
PHASES = ('recent_drop', 'never_seen')
RECENT_S = 60
SPEARS = FIELDS.index('visible_spears')-len(FIELDS)
DAMAGE = (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, EOFError, ImportError,
          RuntimeError, zlib.error)
OPTIONS = TABLES['options'].columns
CARRIED = tuple((name, OPTIONS.index(column)) for name, column in
                (('bows', 'bows'), ('screens', 'screens'), ('scouts', 'horses')))
SCOPE = ('Same-state prediction of teacher actions on teacher trajectories. '
         'Not payments, not closed-loop play, not a win rate, not a gate.')


class Evidence(ValueError):
    """Already names the evidence that failed."""


def _reason(exc):
    """Never print a path. The archive may live in a private directory."""
    if isinstance(exc, FileNotFoundError):
        return 'not finished: file missing'
    if isinstance(exc, OSError):
        return type(exc).__name__+': unreadable or damaged file'
    if isinstance(exc, ImportError):
        return f'cannot import {exc.name}, --model needs torch'
    return f'{type(exc).__name__}: {str(exc)[:200]}'


class _Step:
    """Name the evidence that failed, without its location."""
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, _):
        if isinstance(exc, DAMAGE) and not isinstance(exc, Evidence):
            raise Evidence(f'{self.name}: {_reason(exc)}') from None


def intent(label):
    """Production line of a menu label. A posture alone is not a production choice."""
    name, stance = label
    if name == 'base':
        return 'delegate' if stance == 'base' else 'posture'
    if name == COMBINED:
        return 'screens+scouts'
    return LINES.get(name.removesuffix('_full'), 'other')


def side(label):
    """Bows, a counter to screens, both, delegation or something else."""
    return SIDES.get(intent(label), 'other')


def _settings(frozen):
    opts = frozen['plan']['settings']
    return dict(book=frozen['book'], rules=frozen['rules'], economy_s=opts['economy_s'], period=opts['period'],
                tasks=['value', 'clone', 'q'], probes=opts['probes'], alternatives=opts['alternatives'],
                screen_probe=opts.get('screen_probe', False))


def load(home, frozen, split):
    """Bind the clone shards to the frozen schedule and to the games they came from."""
    require(split in SPLITS, 'only train or dev may be opened')
    plan, root = frozen['plan'], home/'reference'/split
    jobs = list(games.schedule(plan['cases'], frozen['openings'][split], [plan['teach']], plan['known'],
                               salt=plan['salt'], split=split, stage='reference'))
    settings = _settings(frozen)
    with _Step(split+' schedule'):
        body = dict(jobs=jobs, pool=frozen['pool'], entries=frozen['entries'], engine=frozen['engine'],
                    settings=settings)
        require(digest(archive.read(root/'schedule.json.gz')) == digest(body), 'another study')
    with _Step(split+' results'):
        results = archive.read(root/'results.json.gz')
        league.verify(SimpleNamespace(identity=frozen['pool'], engine=frozen['engine']), jobs, results)
        require(all(s['source'] == 'sim' and s['artifact'] ==
                    digest(dict(pool=frozen['pool'], job=s['job'], options=settings)) for s in results),
                'not the scheduled simulator games')
    with _Step(split+' clone data'):
        ds = shards.open_index(root/'datasets'/'clone')
        expected = dict(task='clone', split=split, behavior=None, salt=plan['salt'],
                        **{k: frozen[k] for k in ('reference', 'engine')})
        require(dict(ds, audits=0, rows=0) == dict(expected, audits=0, rows=0)
                and ds.index['results'] == digest(results) and not ds.index['untriggered'],
                'index of another study or result file')
        known = {s['match']: s for s in results}
        require(len(ds.index['chunks']) == len(known) == len(ds['audits'])
                and {c['match']: (c['family'], c['seed'], c['source']) for c in ds.index['chunks']} ==
                {m: (s['job']['family'], s['job']['seed'], s['source']) for m, s in known.items()},
                'games and shards differ')
        for a in ds['audits']:
            s = known[a['match']]
            require((a['seat'], a['count'], a['target']) == (s['job']['seat'], s['subject']['decisions'],
                    s['subject']['target']), 'trajectory differs from its game')
        ds.validate(for_fit=False)
    return ds, {m: s['job'] for m, s in known.items()}


def observe(ds, jobs, labels, scorer=None):
    """Keep what the report needs from each decision. Observations are dropped."""
    out = []
    for batch in shards.batches(ds['rows'], 128):
        outputs = [None]*len(batch) if scorer is None else scorer.many(batch)
        for r, z in zip(batch, outputs, strict=True):
            legal, options = r['state']['choices'], r['state']['tables']['options']
            seen, switch = response.visible(r), bool(response.intents(r))
            combined, spears = (COMBINED, 'base') in [labels[k] for k in legal], r['x'][SPEARS] > 0
            require(len(r['mask']) == len(labels) and all(
                tuple(tags[:2]) == labels[k] for k, (_, tags) in zip(legal, options, strict=True)),
                'menu labels differ from the frozen action list')
            top = None
            if z is not None:
                pi = z['pi']
                require(len(pi) == len(r['mask']), 'policy and menu differ')
                top = max(range(len(pi)), key=pi.__getitem__)
                require(r['mask'][top] and not any(p for p, ok in zip(pi, r['mask'], strict=True) if not ok),
                        'illegal policy action')
            out.append(dict(
                family=r['family'], match=r['match'], tick=r['tick'], opponent=jobs[r['match']]['opponent'],
                legal=tuple(legal), teacher=r['expert'], model=top, weight=r['weight'],
                carried=[name for name, i in CARRIED if options[0][0][i] > 0],
                controllable=len(legal) > 1, visible=seen, switch=switch,
                switch_now=bool(response.alternatives(r)), first_switch=False, first_switch_now=False,
                combined_spears=combined and switch and spears, teacher_changed=False,
                combined_no_spears=combined and switch and not spears,
                combined_few_screens=combined and not seen))
    for kind in ('switch', 'switch_now'):
        first = {}
        for r in out:
            if r[kind] and (r['match'] not in first or r['tick'] < first[r['match']]['tick']):
                first[r['match']] = r
        for r in first.values():
            r['first_'+kind] = True
    _phases(out, jobs)
    _changes(out)
    return out


def _changes(rows):
    """Forced decisions are no choice, so they neither change nor reset anything."""
    last = {}
    for r in sorted(rows, key=lambda r: (r['match'], r['tick'])):
        if r['controllable']:
            r['teacher_changed'] = last.get(r['match'], r['teacher']) != r['teacher']
            last[r['match']] = r['teacher']


def _phases(rows, jobs):
    """Time since three screens were last visible, on the clock of each game."""
    last = {}
    for r in sorted(rows, key=lambda r: (r['match'], r['tick'])):
        if r['visible']:
            last[r['match']] = r['tick']
            r['phase'] = 'visible'
        elif r['match'] not in last:
            r['phase'] = 'never_seen'
        else:
            # The simulator's own default is 2 when a case names no clock.
            hz = jobs[r['match']]['case']['game'].get('hz', 2)
            r['phase'] = 'recent_drop' if r['tick']-last[r['match']] <= RECENT_S*hz else 'older_drop'


def weigh(rows, one=1.):
    """Equal openings, then equal games of an opening, then equal decisions of a game."""
    count = Counter(r['match'] for r in rows)
    played = defaultdict(set)
    for r in rows:
        played[r['family']].add(r['match'])
    return [one/(len(played)*len(played[r['family']])*count[r['match']]) for r in rows]


def learn_prior(rows):
    """Rank teacher actions of one training set. Exact shares keep every tie a tie."""
    rows = [r for r in rows if r['controllable']]
    require(rows, 'no training decision offers a choice')
    share, chosen, offered = Counter(), Counter(), Counter()
    for r, w in zip(rows, weigh(rows, Fraction(1)), strict=True):
        share[r['teacher']] += w
        chosen[r['teacher']] += 1
        offered.update(r['legal'])
    order = sorted(offered, key=lambda k: (-share[k], k))
    return order, [dict(action=k, share=float(share[k]), chosen=chosen[k], offered=offered[k]) for k in order]


def guess(order, legal):
    """An action never offered in training ranks last. The lowest number wins there too."""
    return next((k for k in order if k in legal), min(legal))


def learn_masks(rows):
    """The teacher's most common action for each exact menu, each opening weighing the same."""
    menus = defaultdict(list)
    for r in rows:
        if r['controllable']:
            menus[r['legal']].append(r)
    out = {}
    for legal, group in menus.items():
        share = Counter()
        for r, w in zip(group, weigh(group, Fraction(1)), strict=True):
            share[r['teacher']] += w
        out[legal] = min(share, key=lambda k: (-share[k], k))
    return out


def _shares(rows, value):
    weights = weigh(rows)
    share, count, families = Counter(), Counter(), defaultdict(set)
    for r, w in zip(rows, weights, strict=True):
        k = value(r)
        share[k] += w
        count[k] += 1
        families[k].add(r['family'])
    return {k: dict(decisions=count[k], openings=len(families[k]), share=round(share[k], 6))
            for k in sorted(count, key=lambda k: (-count[k], str(k)))}


def _carried(rows, name):
    """Military orders of the base controller in the decisions left to it."""
    return dict(Counter('+'.join(r['carried']) or 'none' for r in rows if r[name] == 0))


def _groups(rows, opponents):
    """Every stratum over all games, then once per opponent of the schedule."""
    for name in STRATA:
        members = [r for r in rows if r[name]]
        yield name, 'all', members
        for other in opponents:
            yield name, other, [r for r in members if r['opponent'] == other]


def _nested(entries):
    out = {}
    for name, other, value in entries:
        out.setdefault(name, {})[other] = value
    return out


def describe(rows, opponents, labels):
    """What the teacher did, and how much of it was a choice."""
    def one(group):
        if not group:
            return dict(decisions=0, games=0, openings=0)
        return dict(decisions=len(group), games=len({r['match'] for r in group}),
                    openings=len({r['family'] for r in group}),
                    legal_actions=dict(sorted(Counter(len(r['legal']) for r in group).items())),
                    teacher=_shares(group, lambda r: intent(labels[r['teacher']])),
                    delegated_orders=_carried(group, 'teacher'))
    return dict(decisions=len(rows), games=len({r['match'] for r in rows}),
                openings=len({r['family'] for r in rows}), forced=sum(not r['controllable'] for r in rows),
                strata=_nested((name, other, one(group)) for name, other, group in _groups(rows, opponents)))


def _score(rows, name, labels):
    """Exact action and production line, plus recall for each line the teacher chose."""
    weights = weigh(rows)
    line = {k: intent(label) for k, label in enumerate(labels)}
    table = defaultdict(Counter)
    for r in rows:
        table[line[r['teacher']]][line[r[name]]] += 1
    recall = {}
    for k in sorted(table):
        group = [r for r in rows if line[r['teacher']] == k]
        inner = weigh(group)
        recall[k] = dict(decisions=len(group), openings=len({r['family'] for r in group}),
                         action=round(sum(w*(r[name] == r['teacher']) for r, w in zip(group, inner)), 6),
                         line=round(sum(w*(line[r[name]] == k) for r, w in zip(group, inner)), 6),
                         predicted=dict(table[k].most_common()))
    return dict(action=round(sum(w*(r[name] == r['teacher']) for r, w in zip(rows, weights)), 6),
                line=round(sum(w*(line[r[name]] == line[r['teacher']]) for r, w in zip(rows, weights)), 6),
                by_teacher_line=recall)


def _paired(rows, a, b, draws):
    """Exact-action hits of a minus b. The interval resamples whole openings."""
    count = Counter(r['match'] for r in rows)
    pairs = [dict(family=r['family'], candidate=float(r[a] == r['teacher']),
                  baseline=float(r[b] == r['teacher']), weight=1/count[r['match']]) for r in rows]
    out = metrics.paired(pairs, draws=draws)
    each = {}
    for family in sorted({p['family'] for p in pairs}):
        group = [p for p in pairs if p['family'] == family]
        each[family] = round(fmean([p['candidate']-p['baseline'] for p in group],
                                   [p['weight'] for p in group]), 6)
    return dict({k: round(out[k], 6) for k in ('delta', 'low', 'high')}, openings=out['families'],
                better=sum(v > 0 for v in each.values()), worse=sum(v < 0 for v in each.values()),
                by_opening=each)


def after_contact(rows, opponents, labels, names):
    """What each chooser wants while fewer than three screens are visible, and what the menu allowed."""
    kind = [side(label) for label in labels]

    def one(group):
        if not group:
            return dict(decisions=0, games=0, openings=0)
        offers = [{kind[k] for k in r['legal']} for r in group]
        return dict(decisions=len(group), games=len({r['match'] for r in group}),
                    openings=len({r['family'] for r in group}),
                    offered=dict(bows=sum('bows' in v for v in offers), counter=sum('counter' in v for v in offers),
                                 both=sum({'bows', 'counter'} <= v for v in offers)),
                    intents={k: _shares(group, lambda r: kind[r[k]]) for k in names},
                    delegated_orders={k: _carried(group, k) for k in names})
    return {phase: {other: one([r for r in rows if r['controllable'] and r['phase'] == phase
                                and other in ('all', r['opponent'])]) for other in ('all', *opponents)}
            for phase in PHASES}


def _beyond(rows, base):
    """Copying the baseline scores zero where it missed, however common its favourite is."""
    missed = [r for r in rows if r[base] != r['teacher']]
    return {'same_as_'+base: round(sum(w*(r['model'] == r[base]) for r, w in
                                       zip(rows, weigh(rows), strict=True)), 6),
            base+'_missed': len(missed), 'openings': len({r['family'] for r in missed}),
            'model_hits_there': round(sum(w*(r['model'] == r['teacher']) for r, w in
                                          zip(missed, weigh(missed), strict=True)), 6) if missed else None}


def _coverage(rows):
    known = [r for r in rows if r['mask_known']]
    return dict(decisions=len(known), openings=len({r['family'] for r in known}),
                share=round(sum(w for r, w in zip(rows, weigh(rows), strict=True) if r['mask_known']), 6),
                action=round(sum(w*(r['mask'] == r['teacher']) for r, w in
                                 zip(known, weigh(known), strict=True)), 6) if known else None)


def compare(rows, opponents, labels, names, draws):
    def one(group):
        if not group:
            return dict(decisions=0, openings=0)
        out = dict(decisions=len(group), openings=len({r['family'] for r in group}),
                   hits={k: _score(group, k, labels) for k in names},
                   mask_seen_in_train=_coverage(group),
                   paired={'-'.join(k): _paired(group, *k, draws)
                           for k in (('prior', 'delegate'), ('mask', 'prior'))})
        if 'model' in names:
            out['paired'].update({'model-'+k: _paired(group, 'model', k, draws)
                                  for k in ('prior', 'delegate', 'mask')})
            out.update({'beyond_'+k: _beyond(group, k) for k in ('prior', 'mask')})
        return out
    return _nested((name, other, one(group)) for name, other, group in _groups(rows, opponents))


def load_model(home, frozen, train, dev):
    """The published clone and its lineage. A held gate is reported, not judged."""
    root, plan = home/'heads'/'clone', frozen['plan']
    with _Step('clone model'):
        spec, final, report, gate = (archive.read(root/(name+'.json.gz'))
                                     for name in ('model', 'final', 'assessment', 'gate'))
        key = digest(spec)
        cfg = dict(plan['learner'])
        cfg.update(cfg.pop('tasks')['clone'])
        origin = final['plan']
        require(spec['phases'] == ['clone'] and spec['reference'] == frozen['reference']
                and spec['width'] == origin['settings']['width'], 'model of another study or stage')
        require(final['finished'] is True and digest(final['model']) == key and origin['phase'] == 'clone'
                and origin['initial'] is None and origin['data'] == shards.dataset_id(train)
                and all(origin['settings'][k] == v for k, v in cfg.items()), 'model from another fit')
        require(report['model'] == key and report['dataset'] == shards.dataset_id(dev)
                and gate['model'] == key and gate['assessment'] == digest(report),
                'assessment of another model or data')
    return spec, report, gate['hold']


def open_scorer(spec, device):
    """Import torch only here, so the data mode never needs it."""
    import torch
    from training.loop.rich import StructuredScorer
    require(device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable')
    return StructuredScorer(spec, device=device)


def _reproduced(rows, report):
    """Published accuracy, by its own row weights, against this inference run."""
    rows = [r for r in rows if r['controllable']]
    mass = sum(r['weight'] for r in rows)
    mine = sum(r['weight']*(r['model'] == r['teacher']) for r in rows)/mass if mass else None
    old = report['nontrivial_accuracy']
    same = mine is old if None in (mine, old) else abs(mine-old) <= 1e-9
    return dict(published=old, here=mine, equal=same)


def diagnose(home, *, model=False, device='cpu'):
    """Return a JSON-ready report, or raise Evidence naming the evidence that failed."""
    home = Path(home)
    with _Step('protocol'):
        frozen = archive.read(home/'protocol.json.gz')
        plan = frozen['plan']
        labels = tuple(map(tuple, ACTIONS+extra_names(plan['settings'].get('extras'))))
        known, draws = plan['known'], plan['gate']['draws']
    sets = {}
    for split in SPLITS:
        with _Step(split):
            sets[split] = load(home, frozen, split)
    (train, _), (dev, _) = sets['train'], sets['dev']
    with _Step('train and dev'):
        data.check([a for ds in (train, dev) for a in ds['audits']], salt=plan['salt'])
    info = scorer = None
    if model:
        spec, published, hold = load_model(home, frozen, train, dev)
        with _Step('inference'):
            scorer = open_scorer(spec, device)
        info = dict(sha256=digest(spec), device=device, imitation_gate_hold=hold)
    with _Step('train decisions'):
        fitted = observe(*sets['train'], labels)
        order, table = learn_prior(fitted)
        menus = learn_masks(fitted)
    with _Step('dev decisions'):
        held = observe(*sets['dev'], labels, scorer)
    names = ('prior', 'delegate', 'mask')
    for r in held:
        prior = guess(order, r['legal'])
        r.update(prior=prior, delegate=0, mask=menus.get(r['legal'], prior), mask_known=r['legal'] in menus)
    if model:
        names += ('model',)
        info['nontrivial_accuracy'] = _reproduced(held, published)
    return dict(
        schema=SCHEMA, study=digest(frozen), name=plan['name'], teacher=plan['teach'], opponents=known,
        mode='model' if model else 'data', scope=SCOPE,
        datasets={k: shards.dataset_id(ds) for k, (ds, _) in sets.items()},
        weighting='equal openings, then equal games, then equal decisions, within each group',
        prior=dict(learned_from='train decisions with a choice', tie='lower action number', ranking=[
            dict(row, label='/'.join(labels[row['action']]), line=intent(labels[row['action']]))
            for row in table]),
        mask=dict(learned_from='train decisions with a choice', menus=len(menus), fallback='prior'),
        data={k: describe(rows, known, labels) for k, rows in (('train', fitted), ('dev', held))},
        after_contact=dict(train=after_contact(fitted, known, labels, ['teacher']),
                           dev=after_contact(held, known, labels, ['teacher', *(k for k in names if k != 'delegate')])),
        model=info, dev=compare(held, known, labels, names, draws))


def main(argv=None):
    parser = ArgumentParser(prog='python -m tools.loop_policy_diagnosis', description=__doc__.splitlines()[0])
    parser.add_argument('study', type=Path, metavar='STUDY', help='folder containing protocol.json.gz')
    parser.add_argument('--model', action='store_true', help='also run the frozen clone (needs torch)')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='only used with --model')
    args = parser.parse_args(argv)
    try:
        out, status = diagnose(args.study, model=args.model, device=args.device), 0
    except DAMAGE as exc:
        out, status = dict(schema=SCHEMA, error=str(exc) if isinstance(exc, Evidence) else _reason(exc)), 2
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))
    return status


if __name__ == '__main__':
    sys.exit(main())
