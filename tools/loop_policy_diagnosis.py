"""Read-only check of what an imitation policy could learn, and what it did learn.

    python -m tools.loop_policy_diagnosis STUDY            data and simple baselines, no torch
    python -m tools.loop_policy_diagnosis STUDY --model    also the frozen clone in heads/clone

STUDY is the frozen folder with protocol.json.gz. Only the finished train and dev
references, clone shards and each game's summary/recording are opened, plus
heads/clone with --model. Only the clone portion of each recording is used.
Test, league, unseen opponents, V/Q/PPO datasets and models, and referee evidence
are never opened. Nothing is written, fitted or gated.

Three original baselines need no observation. "delegate" always picks action 0. "prior" picks
the legal action the teacher chose most often in training decisions with a choice,
every opening weighing the same. "menu" does the same among training decisions with
exactly the same set of legal actions, and falls back to "prior" for a set training
never offered. Equal shares go to the lower action number. A policy that only matches
"menu" has not shown that it reads the battle.
The separate aligned controls optimize the whole controllable-population
scoring weights on train. One uses only the legal set, the other only exact
public option descriptions. Positive gain alone cannot prove battle reading.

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
from math import isfinite
from pathlib import Path
from statistics import fmean
import sys
from types import SimpleNamespace
import zlib

from training.loop import archive, data, games, league, metrics, policy_baseline, response, shards, value_strata
from training.loop.actions import ACTIONS, COMBINED, extra_names
from training.loop.protocol import digest, fingerprint, require
from training.loop.predict import policy_choice
from training.loop.representation import TABLES

SCHEMA = 'ab.loop.policy-diagnosis.v1'
SPLITS = ('train', 'dev')
STRATA = ('controllable', 'switch', 'switch_now', 'first_switch', 'first_switch_now')
LINES = dict(archer='bows', skirmisher='screens', scout='scouts', mix='bows+screens', bank='bank')
DAMAGE = (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, EOFError, ImportError,
          RuntimeError, zlib.error)
OPTIONS = TABLES['options'].columns
CARRIED = tuple((name, OPTIONS.index(column)) for name, column in
                (('bows', 'bows'), ('screens', 'screens'), ('scouts', 'horses')))
SCOPE = ('Same-state prediction of teacher actions on teacher trajectories. '
         'Not payments, not closed-loop play, not a win rate, not a gate.')
MEASURES = dict(
    action_match='dev hits and paired differences, teacher action in the same state',
    paid_production=None, terminal_return=None,
    unknown='No baseline or policy action was executed here, so its payments and results are unknown.')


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
    pool = SimpleNamespace(identity=frozen['pool'], engine=frozen['engine'], entries=frozen['entries'])
    with _Step(split+' schedule'):
        require(root.resolve() == home.resolve()/'reference'/split, 'different partition directory')
        body = dict(jobs=jobs, pool=frozen['pool'], entries=frozen['entries'], engine=frozen['engine'],
                    settings=settings)
        require(digest(archive.read(value_strata._inside(root, root/'schedule.json.gz', exact=True))) == digest(body),
                'another study')
    with _Step(split+' results'):
        results = archive.read(value_strata._inside(root, root/'results.json.gz', exact=True))
        league.verify(pool, jobs, results)
        require(all(s['source'] == 'sim' and s['artifact'] ==
                    digest(dict(pool=frozen['pool'], job=s['job'], options=settings)) for s in results),
                'not the scheduled simulator games')
    with _Step(split+' clone data'):
        directory = root/'datasets'/'clone'
        value_strata._inside(root, directory/'index.json.gz', exact=True)
        ds = shards.open_index(directory)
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
        for chunk in ds.index['chunks']:
            require(fingerprint(chunk['key']), 'invalid part key')
            value_strata._inside(root, directory/(chunk['key']+'.json.gz'), exact=True)
        ds.validate(for_fit=False)
    # The validated aggregate is still only a claims index. Bind the opponent
    # to the per-game receipt and exact clone shard before reporting any name.
    proof = value_strata.verify_archive(ds, root, pool=pool, jobs=jobs, expected_settings=settings)
    return ds, proof


def menu_key(legal, size):
    """The complete legal set, whatever its order. A broken menu is refused, never guessed."""
    require(isinstance(legal, (list, tuple)) and legal, 'missing or empty legal menu')
    require(all(type(k) is int and 0 <= k < size for k in legal) and len(set(legal)) == len(legal)
            and 0 in legal, 'invalid legal menu')
    return tuple(sorted(legal))


def _choice(z, mask):
    """The favourite of one frozen policy output. The lowest number wins a tie."""
    return policy_choice(z, mask)


def observe(ds, opponents, labels, scorer=None):
    """Keep what the report needs from each decision. Observations are dropped."""
    if isinstance(opponents, value_strata.Attribution):
        require(opponents.dataset == shards.dataset_id(ds), 'attribution of another dataset')
        opponents = {a['match']: (opponents.where[a['match'], a['seat']] or {}).get('opponent')
                     for a in ds['audits']}
    out = []
    for batch in shards.batches(ds['rows'], 128):
        outputs = [None]*len(batch) if scorer is None else scorer.many(batch)
        for r, z in zip(batch, outputs, strict=True):
            legal, options = r['state']['choices'], r['state']['tables']['options']
            key = menu_key(legal, len(labels))
            require(list(legal) == [k for k, ok in enumerate(r['mask']) if ok], 'menu and mask differ')
            require(type(r['expert']) is int and r['expert'] in key, 'no legal teacher label')
            require(len(r['mask']) == len(labels) and all(
                tuple(tags[:2]) == labels[k] for k, (_, tags) in zip(legal, options, strict=True)),
                'menu labels differ from the frozen action list')
            top = None if scorer is None else _choice(z, r['mask'])
            out.append(dict(
                family=r['family'], match=r['match'], tick=r['tick'], opponent=opponents[r['match']],
                split=r['split'], legal=key, teacher=r['expert'], model=top, weight=r['weight'],
                option_key=policy_baseline.option_key(key, options),
                carried=[name for name, i in CARRIED if options[0][0][i] > 0],
                controllable=len(legal) > 1, switch=bool(response.intents(r)),
                switch_now=bool(response.alternatives(r)), first_switch=False, first_switch_now=False))
    for kind in ('switch', 'switch_now'):
        first = {}
        for r in out:
            if r[kind] and (r['match'] not in first or r['tick'] < first[r['match']]['tick']):
                first[r['match']] = r
        for r in first.values():
            r['first_'+kind] = True
    return out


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


def learn_menus(rows, size):
    """The training favourite of each complete legal set. Openings weigh the same within a set."""
    require(all(r['split'] == 'train' for r in rows), 'menu frequencies may only use train')
    groups = defaultdict(list)
    for r in rows:
        if r['controllable']:
            groups[menu_key(r['legal'], size)].append(r)
    require(groups, 'no training decision offers a choice')
    best, table = {}, []
    for menu, group in sorted(groups.items()):
        order, ranking = learn_prior(group)
        best[menu] = order[0]
        table.append(dict(menu=list(menu), action=order[0], share=ranking[0]['share'], decisions=len(group),
                          games=len({r['match'] for r in group}), openings=len({r['family'] for r in group}),
                          teacher={str(r['action']): r['chosen'] for r in ranking if r['chosen']}))
    return best, table


def guess_menu(best, order, chosen, legal, size):
    """An action and where it came from. Every fallback uses training counts alone.

    seen_menu: training offered exactly this set.
    unseen_menu_prior: it did not, so take the best legal action of the global prior.
    unseen_menu_no_teacher_action: nor did the teacher ever choose one of these actions
    in training, so the global prior only breaks a tie at zero.
    """
    menu = menu_key(legal, size)
    if menu in best:
        return best[menu], 'seen_menu'
    return guess(order, menu), ('unseen_menu_prior' if chosen.intersection(menu)
                                else 'unseen_menu_no_teacher_action')


def _unseen(rows):
    """Every set of legal actions that development offered and training did not."""
    groups = defaultdict(list)
    for r in rows:
        if r['controllable'] and r['menu_source'] != 'seen_menu':
            groups[r['legal']].append(r)
    return [dict(menu=list(menu), action=group[0]['menu'], source=group[0]['menu_source'], decisions=len(group),
                 openings=len({r['family'] for r in group})) for menu, group in sorted(groups.items())]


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
                    delegated_orders=dict(Counter('+'.join(r['carried']) or 'none' for r in group
                                                  if r['teacher'] == 0)))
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
    return dict(delta=round(out['delta'], 6),
                low=round(out['low'], 6) if out['families'] > 1 else None,
                high=round(out['high'], 6) if out['families'] > 1 else None,
                openings=out['families'],
                interval_support=policy_baseline.support(out['families']),
                better=sum(v > 0 for v in each.values()), worse=sum(v < 0 for v in each.values()),
                by_opening=each)


def _beyond(rows, base):
    """Copying the baseline scores zero here, however common its favourite is."""
    missed = [r for r in rows if r[base] != r['teacher']]
    return {'same_as_'+base: round(sum(w*(r['model'] == r[base])
                                       for r, w in zip(rows, weigh(rows), strict=True)), 6),
            base+'_missed': len(missed), 'openings': len({r['family'] for r in missed}),
            'model_hits_there': round(sum(w*(r['model'] == r['teacher']) for r, w in
                                          zip(missed, weigh(missed), strict=True)), 6) if missed else None}


def compare(rows, opponents, labels, names, draws):
    pairs = [('prior', 'delegate'), ('menu', 'prior'), ('menu', 'delegate')]
    if 'model' in names:
        pairs += [('model', k) for k in ('menu', 'prior', 'delegate')]

    def paired(group):
        return {a+'-'+b: _paired(group, a, b, draws) for a, b in pairs}

    def one(group):
        if not group:
            return dict(decisions=0, openings=0)
        out = dict(decisions=len(group), openings=len({r['family'] for r in group}),
                   hits={k: _score(group, k, labels) for k in names}, paired=paired(group),
                   menu_coverage=_shares(group, lambda r: r['menu_source']))
        # Without the fallback rows, "menu" is purely the frequency of the same legal set.
        seen = [r for r in group if r['menu_source'] == 'seen_menu']
        out['seen_menus'] = dict(decisions=len(seen), openings=len({r['family'] for r in seen}),
                                 paired=paired(seen) if seen else None)
        if 'model' in names:
            out.update(beyond_prior=_beyond(group, 'prior'), beyond_menu=_beyond(group, 'menu'))
        # Keep the original conditionally weighted menu and its scores.
        # These additional controls use the GLOBAL training controllable
        # population's weights, then score exactly the same held rows.
        aligned = ('weighted_menu', 'option_only')
        new_pairs = [('weighted_menu', 'menu'), ('option_only', 'weighted_menu')]
        if 'model' in names:
            new_pairs += [('model', key) for key in aligned]
        out['aligned'] = dict(hits={k: _score(group, k, labels) for k in aligned},
                              paired={a+'-'+b: _paired(group, a, b, draws) for a,b in new_pairs},
                              menu_support=_shares(group, lambda r: r['menu_support']),
                              option_support=_shares(group, lambda r: r['option_support']))
        return out
    return _nested((name, other, one(group)) for name, other, group in _groups(rows, opponents))


def load_model(home, frozen, train, dev):
    """The published clone and its lineage. A held gate is reported, not judged."""
    root, plan = home/'heads'/'clone', frozen['plan']
    with _Step('clone model'):
        require(root.resolve() == home.resolve()/'heads'/'clone', 'different clone directory')
        spec, final, report, gate = (archive.read(value_strata._inside(root, root/(name+'.json.gz'), exact=True))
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
        old = report['nontrivial_accuracy']
        require(old is None or type(old) in (int, float) and 0 <= old <= 1 and isfinite(old),
                'invalid published nontrivial accuracy')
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
    require((mine is None) == (old is None), 'published accuracy has wrong decision support')
    same = mine is old if None in (mine, old) else abs(mine-old) <= 1e-9
    return dict(published=old, here=mine, equal=same)


def diagnose(home, *, model=False, device='cpu'):
    """Return a JSON-ready report, or raise Evidence naming the evidence that failed."""
    home = Path(home)
    with _Step('protocol'):
        require((home/'protocol.json.gz').resolve() == home.resolve()/'protocol.json.gz', 'different protocol file')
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
        best, menus = learn_menus(fitted, len(labels))
        chosen = {row['action'] for row in table if row['chosen']}
        population = [r for r in fitted if r['controllable']]
        aligned = policy_baseline.learn(population, weigh(population, Fraction(1)))
        control = policy_baseline.Controls(aligned)
    with _Step('dev decisions'):
        held = observe(*sets['dev'], labels, scorer)
    names = ('prior', 'delegate', 'menu')
    for r in held:
        action, source = guess_menu(best, order, chosen, r['legal'], len(labels))
        r.update(prior=guess(order, r['legal']), delegate=0, menu=action, menu_source=source)
        r.update(control.choices(r))
    if model:
        names += ('model',)
        with _Step('clone assessment'):
            info['nontrivial_accuracy'] = _reproduced(held, published)
    attribution = {}
    for split, (_, proof) in sets.items():
        rows = fitted if split == 'train' else held
        attribution[split] = dict(trajectories=len(proof.where), mapped=len(proof.where)-sum(proof.reasons.values()),
                                  unmapped=proof.reasons, invalid_records=proof.invalid_records,
                                  unknown_decisions=sum(r['opponent'] is None for r in rows), evidence=proof.origin)
    return dict(
        schema=SCHEMA, study=digest(frozen), name=plan['name'], teacher=plan['teach'], opponents=known,
        mode='model' if model else 'data', scope=SCOPE, measures=MEASURES,
        datasets={k: shards.dataset_id(ds) for k, (ds, _) in sets.items()},
        attribution=attribution,
        weighting='equal openings, then equal games, then equal decisions, within each group',
        prior=dict(learned_from='train decisions with a choice', tie='lower action number', ranking=[
            dict(row, label='/'.join(labels[row['action']]), line=intent(labels[row['action']]))
            for row in table]),
        menu_prior=dict(learned_from='train decisions with a choice', key='complete legal set, any order',
                        weighting='equal openings, then equal games, then equal decisions, within each set',
                        tie='lower action number', fallback='global train prior', menus=menus,
                        unseen_in_train=_unseen(held)),
        aligned_controls=dict(train=shards.dataset_id(train), source_model=info['sha256'] if model else None,
                              parameters=dict(policy_baseline.PARAMETERS, weighting='equal openings, then equal games, then equal decisions over all train choices'),
                              table=aligned),
        data={k: describe(rows, known, labels) for k, rows in (('train', fitted), ('dev', held))},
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
