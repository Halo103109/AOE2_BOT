"""Read-only forecast of which heads a finished reference stage can support.

    python -m tools.loop_support STUDY

STUDY is the frozen folder with protocol.json.gz. Only the results and dataset
indexes of the train, dev and calibration references are opened. No shard, test,
league or model file is read and nothing is written. Needs neither torch nor sim.

blocked_by   the frozen fit would refuse this head for the same reason
not_advised  the fit would accept it, but the labels could not show what it learned
warnings     worth reading before the next stage

Exit code 1 means present evidence is damaged or does not belong to the protocol.
The real fit still validates every shard.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

from training.loop import comparison, games, league, shards, strata
from training.loop.archive import read
from training.loop.actions import ACTIONS, extra_names
from training.loop.branches import audit_claims, audit_gap, consistent, execution_group, q_support
from training.loop.evaluation import q_coverage
from training.loop.protocol import OUTCOMES, digest, require

SCHEMA = 'ab.loop.support.v1'
HEADS = dict(clone=('train', 'dev'), value=('train', 'dev', 'calibration'), q=('train', 'dev'))
SPLITS = ('train', 'dev', 'calibration')
DAMAGE = (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, EOFError,
          OverflowError, RecursionError, zlib.error)


def _get(path, check):
    """('complete', value), ('missing', None) or ('invalid', reason)."""
    if not path.is_file():
        return 'missing', None
    try:
        value = read(path)
        check(value)
    except DAMAGE as e:
        return 'invalid', f'{type(e).__name__}: {e}'[:200]
    return 'complete', value


def _limits(plan, task):
    cfg = dict(plan['learner'])
    cfg.update(cfg.pop('tasks')[task])
    return {k: cfg[k] for k in ('min_families', 'max_censored')}


def _stratum(job):
    return job['case']['name']+'/'+job['opponent']


def _branched(summary):
    return sum(p['status'] == 'branched' for p in summary['probes'])


def _unresolved(task, audit):
    return audit['censored'] if task == 'q' else audit['target'] == 'unresolved'


def _ending_claims(chunks, known, split, salt):
    """Partly audited groups contribute only individually valid receipts."""
    out = []
    for c in chunks:
        out.extend(t for a in c['audits'] for t in audit_claims(a, split=split, salt=salt))
    # A branch may also coincide with a parent game with no intervention.
    for s in known.values():
        parent = {k: s['job'][k] for k in ('family', 'seed', 'split')}
        out.extend(dict(parent, final=s['hash'], seat=s['job'][seat], target=s[side]['target'],
                        action='parent')
                   for seat, side in (('seat', 'subject'), ('against', 'opponent')))
    return out


def _check_endings(chunks, known, split, salt, menu_size):
    """Stored branch endings against each other and against their own parent game."""
    consistent(_ending_claims(chunks, known, split, salt))
    for c in chunks:
        s = known[c['match']]
        probes = [p for p in s['probes'] if p['status'] == 'branched']
        for a in c['audits']:
            origin = dict(seed=c['seed'], split=split, seat=s['job']['seat'],
                          source='sim-branch' if s['source'] == 'sim' else 'synthetic')
            require(all(k not in a or type(a[k]) is type(v) and a[k] == v for k, v in origin.items()),
                    'intervention identity differs from its scheduled game')
            if audit_gap(a, split=split, salt=salt) is None:
                matching = [p for p in probes if p.get('start') == a['start']]
                require(len(matching) == 1 and type(matching[0].get('tick')) is int
                        and matching[0]['tick'] == a['tick']
                        and isinstance(matching[0].get('choices'), list)
                        and all(type(k) is int for k in matching[0]['choices'])
                        and matching[0]['choices'] == [t['action'] for t in a['attempts']]
                        and max(a['legal']) < menu_size, 'intervention differs from its recorded probe')
                if 'execution' in matching[0] or any('execution' in t for t in a['attempts']):
                    require(matching[0].get('execution') == execution_group(a['attempts'], a['tick']),
                            'intervention execution differs from its recorded probe')
                if 'comparison' in matching[0] or 'comparison' in a:
                    require(matching[0].get('comparison') == a.get('comparison'),
                            'intervention comparison differs from its recorded probe')
        cover = q_coverage(c['audits'], split, salt=salt)
        if cover['status'] == 'complete':
            total = cover['total']
            old = all('comparison' not in a for a in c['audits'])
            recorded = {k: c['stats'][k] for k in comparison.COUNTS if k in c['stats']}
            require(type(c['stats']['samples']) is int
                    and total['labels']+total['legacy_labels'] == c['stats']['samples']
                    and type(c['groups']) is int
                    and c['groups'] == sum(bool(comparison.labelled(a)) or 'comparison' not in a
                                           and not a['censored'] for a in c['audits'])
                    and (recorded == comparison.counts(c['audits']) or old and not recorded)
                    and c['stats']['source'] == ('sim-branch' if s['source'] == 'sim' else 'synthetic'),
                    'index labels disagree with its attempts')
    # Detect repeated intervention keys across chunks while still inside the
    # index validation boundary, so damaged history is reported as invalid.
    q_coverage([a for c in chunks for a in c['audits']], split, salt=salt)


def _check_results(frozen, split):
    plan = frozen['plan']
    jobs = list(games.schedule(plan['cases'], frozen['openings'][split], [plan['teach']], plan['known'],
                               salt=plan['salt'], split=split, stage='reference'))
    pool = SimpleNamespace(identity=frozen['pool'], engine=frozen['engine'])
    return lambda results: league.verify(pool, jobs, results)


def _check_index(frozen, split, task, results):
    """The index must describe exactly these games. Its shards stay closed."""
    known = {s['match']: s for s in results}
    expected = dict(schema=shards.SCHEMA, task=task, split=split, behavior=None, results=digest(results),
                    salt=frozen['plan']['salt'], **{k: frozen[k] for k in ('reference', 'engine')})

    def check(index):
        require({k: index[k] for k in expected} == expected, 'index of another study or result file')
        chunks, empty = index['chunks'], index['untriggered']
        require(len(chunks)+len(empty) == len(results) and (task == 'q' or not empty)
                and {c['match']: (c['family'], c['seed'], c['source']) for c in chunks+empty} ==
                {m: (s['job']['family'], s['job']['seed'], s['source']) for m, s in known.items()},
                'incomplete index')
        require(not any(_branched(known[c['match']]) for c in empty), 'branched game listed as untriggered')
        for c in chunks:
            summary, audits = known[c['match']], c['audits']
            require(all(a['match'] == c['match'] and a['family'] == c['family'] for a in audits)
                    and len(audits) == c['stats']['episodes'] == (_branched(summary) if task == 'q' else 1)
                    and sum(_unresolved(task, a) for a in audits) == c['stats']['censored']
                    and (task == 'q' or audits[0]['target'] == summary['subject']['target']),
                    'index disagrees with its games')
        if task == 'q':
            _check_endings(chunks, known, split, index['salt'],
                           len(ACTIONS+extra_names(frozen['plan']['settings'].get('extras'))))
    return check


def _load(home, frozen):
    out = {}
    for split in SPLITS:
        root = home/'reference'/split
        state, results = _get(root/'results.json.gz', _check_results(frozen, split))
        files = {'results': (state, results)}
        for task in (t for t, splits in HEADS.items() if split in splits):
            path = root/'datasets'/task/'index.json.gz'
            if state == 'complete':
                files[task] = _get(path, _check_index(frozen, split, task, results))
            else:
                # An index cannot be judged without the games it was built from.
                files[task] = (state, 'results unusable' if state == 'invalid' else None)
        out[split] = files
    # The fit combines train/dev; this read-only forecast must not endorse a
    # shared complete session with inconsistent results or an aliased opening.
    q_splits = HEADS['q']
    if all(out[s]['q'][0] == 'complete' for s in q_splits):
        try:
            claims = []
            for s in q_splits:
                index = out[s]['q'][1]
                results = {g['match']: g for g in out[s]['results'][1]}
                claims.extend(_ending_claims(index['chunks'], results, s, index['salt']))
            consistent(claims)
        except DAMAGE as e:
            why = f'{type(e).__name__}: {e}'[:200]
            for s in q_splits:
                out[s]['q'] = ('invalid', why)
    return out


def _counts(task, index):
    """The same totals the sharded dataset reports, from its index alone."""
    chunks = index['chunks']
    audits = [a for c in chunks for a in c['audits']]
    support = q_support(index) if task == 'q' else dict(
        samples=sum(c['stats']['samples'] for c in chunks),
        families=len({c['family'] for c in chunks if c['groups']}))
    return dict(support, episodes=len(audits), unresolved=sum(_unresolved(task, a) for a in audits),
                sources=sorted({c['stats']['source'] for c in chunks}))


def _takeover(results):
    """What the demonstrator did instead of the base controller, and what was paid."""
    rows = [(s['job']['family'], s['subject']) for s in results]
    seen = [r['screen_response'] for _, r in rows if r['screen_response']['first_tick'] is not None]
    paid = {}
    for seconds in ('60', '120'):
        done = [r['windows'][seconds]['paid'] for r in seen if r['windows'][seconds]['complete']]
        paid[seconds] = dict(complete_games=len(done), **{k: sum(p[k] for p in done)
                                                          for k in ('bows', 'screens', 'scouts')})
    decisions, overrides = (sum(r[k] for _, r in rows) for k in ('decisions', 'changes'))
    return dict(games=len(rows), decisions=decisions, overrides=overrides,
                override_share=overrides/decisions if decisions else None,
                override_games=sum(r['changes'] > 0 for _, r in rows),
                override_families=len({f for f, r in rows if r['changes']}),
                screen_contact_games=len(seen), switch_intents=sum(r['intent'] for r in seen),
                immediate_switches=sum(r['switchable'] for r in seen), paid_after_contact=paid)


def _outcomes(results):
    """Endings per opponent. Knowing only the opponent must not look like skill."""
    layers = defaultdict(Counter)
    for s in results:
        layers[_stratum(s['job'])][s['subject']['target']] += 1
    total = sum(layers.values(), Counter())
    resolved = len(results)-total['unresolved']

    def best(counts):
        return max(n for k, n in counts.items() if k != 'unresolved') if set(counts)-{'unresolved'} else 0
    evidence = strata.report(results)
    ended = {s['job']['family'] for s in results if s['subject']['target'] != 'unresolved'}
    return dict(labels={k: total[k] for k in OUTCOMES}, games=len(results),
                unresolved_share=total['unresolved']/len(results), resolved_families=len(ended),
                constant_guess=best(total)/resolved if resolved else None,
                opponent_only_guess=sum(map(best, layers.values()))/resolved if resolved else None,
                informative_strata=evidence['informative_strata'], hold=evidence['hold'],
                strata=evidence['strata'])


def _contrasts(results, index):
    """Why Q starts exist or not, and whether siblings ended differently."""
    jobs = {s['match']: s['job'] for s in results}
    probes = defaultdict(Counter)
    for s in results:
        for p in s['probes']:
            probes[p.get('trigger', 'clock')][p['status']] += 1
    layers = {_stratum(j): Counter() for j in jobs.values()}
    families = defaultdict(set)
    unknown = 0
    for c in index['chunks']:
        name = _stratum(jobs[c['match']])
        for a in c['audits']:
            if audit_gap(a, split=index['split'], salt=index['salt']) is not None:
                unknown += 1
                continue
            verdict = comparison.status(a)
            if verdict == 'unverified':
                unknown += 1
                continue
            kind = ('unresolved' if verdict == 'undecided' else 'refused' if verdict == 'refused' else
                    'different' if comparison.separated(a) else 'same')
            layers[name][kind] += 1
            if kind == 'different':
                families[name].add(c['family'])
    kinds = ('same', 'different', 'refused', 'unresolved')
    total = sum(layers.values(), Counter())
    return dict(probes={k: dict(sorted(v.items())) for k, v in sorted(probes.items())},
                no_payment_difference=sum(v['no-payment-difference'] for v in probes.values()),
                starts=sum(total.values()), unverified_starts=unknown, **{k: total[k] for k in kinds},
                informative_families=len(set().union(*families.values())),
                strata={k: dict({n: v[n] for n in kinds}, informative_families=len(families[k]))
                        for k, v in sorted(layers.items())})


def _coverage(split, status, index):
    """All recorded trials of one partition. Unreadable history stays unknown."""
    done = status == 'complete'
    out = q_coverage([a for c in index['chunks'] for a in c['audits']] if done else None, split,
                     salt=index['salt'] if done else None)
    return dict(out, status=out['status'] if done else status,
                games=len(index['chunks'])+len(index['untriggered']) if done else None,
                untriggered_games=len(index['untriggered']) if done else None)


def _blocks(task, split, counts, limits):
    """Mirror the order of the frozen admission checks for one partition."""
    if task == 'q' and not counts['episodes']:
        return ['no-intervention-opportunities/'+split]
    out = []
    if counts['sources'] != ['sim-branch' if task == 'q' else 'sim']:
        out.append('not-simulator-data/'+split)
    if task == 'q':
        return out+[r+'/'+split for r in comparison.holds(counts, split, **limits)]
    if not counts['samples']:
        out.append('no-labeled-rows/'+split)
    if task != 'clone' and counts['unresolved'] > limits['max_censored']*counts['episodes']:
        out.append('unresolved-over-limit/'+split)
    if split == 'train' and counts['families'] < limits['min_families']:
        out.append('too-few-openings/train')
    return out


def _judge(task, facts, limits, screen):
    """Reasons from the complete partitions only."""
    blocked, against, warnings = [], [], []
    for split, f in facts.items():
        blocked += _blocks(task, split, f['data'], limits)
    train, dev = facts.get('train'), facts.get('dev')
    if task == 'clone':
        if train and not train['takeover']['overrides']:
            blocked.append('no-actionable-demonstration/train')
        elif train and train['takeover']['override_families'] < limits['min_families']:
            warnings.append('few-override-openings/train')
        if dev and not dev['takeover']['overrides']:
            warnings.append('imitation-gate-will-hold/no-examples/override')
        if dev and screen and not dev['takeover']['switch_intents']:
            warnings.append('imitation-gate-will-hold/no-examples/screen_switch')
    if task == 'value':
        for split, f in facts.items():
            out = f['outcomes']
            if split == 'train' and sum(out['labels'][k] > 0 for k in OUTCOMES if k != 'unresolved') < 2:
                blocked.append('no-outcome-separation/train')
            # The fit counts an opening even when none of its games ended.
            if split == 'train' and out['resolved_families'] < limits['min_families']:
                against.append('few-resolved-openings/train')
            (against if split == 'train' else warnings).extend(h+'/'+split for h in out['hold'])
            warnings.extend(f'only-seat-or-side-differs/{k}/{split}' for k in out['informative_strata']
                            if not out['strata'][k]['openings_differ'])
    if task == 'q':
        if train and not train['contrasts']['unverified_starts']:
            layers = train['contrasts']['strata']
            found = [k for k, v in layers.items() if v['different']]
            if len(found) == 1 < len(layers):
                warnings.append('contrast-from-one-opponent/'+found[0])
    return blocked, against, warnings


def report(home):
    """Return a JSON-ready forecast. Raises only when the protocol itself is unusable."""
    home = Path(home)
    frozen = read(home/'protocol.json.gz')
    plan = frozen['plan']
    files = _load(home, frozen)
    describe = dict(clone=lambda r, i: dict(takeover=_takeover(r)),
                    value=lambda r, i: dict(outcomes=_outcomes(r)),
                    q=lambda r, i: dict(contrasts=_contrasts(r, i)))
    heads = {}
    for task, splits in HEADS.items():
        limits, facts = _limits(plan, task), {}
        state = {s: files[s][task] for s in splits}
        for split, (status, index) in state.items():
            if status == 'complete':
                results = files[split]['results'][1]
                facts[split] = dict(data=_counts(task, index), **describe[task](results, index))
        blocked, against, warnings = _judge(task, facts, limits, plan['settings'].get('screen_probe', False))
        covers = {s: _coverage(s, *v) for s, v in state.items()} if task == 'q' else None
        if covers is not None:
            blocked += ['unverified-intervention-audits/'+s for s, v in covers.items()
                        if v['status'] == 'partial' or v['consistency']['status'] == 'conflict']
        statuses = {s for s, _ in state.values()}
        status = ('invalid' if 'invalid' in statuses else 'incomplete' if 'missing' in statuses else
                  'held' if blocked else 'not-advised' if against else 'ready')
        heads[task] = dict(status=status, missing=[s for s, v in state.items() if v[0] == 'missing'],
                           blocked_by=blocked, not_advised=against, warnings=warnings,
                           limits=limits, splits=facts)
        if task == 'q':
            heads[task]['coverage'] = covers
    evidence = {s: {k: status for k, (status, _) in v.items()} for s, v in files.items()}
    states = {status for v in evidence.values() for status in v.values()}
    return dict(schema=SCHEMA, study=digest(frozen), name=plan['name'],
                evidence=('invalid' if 'invalid' in states else 'incomplete' if 'missing' in states else
                          'complete'),
                files=evidence, errors={f'{s}/{k}': why for s, v in files.items()
                                        for k, (status, why) in v.items() if status == 'invalid'},
                fit_heads=[k for k, h in heads.items() if h['status'] == 'ready'], heads=heads,
                scope='Forecast from results and indexes. The fit still validates every shard.')


def main(argv=None):
    parser = ArgumentParser(prog='python -m tools.loop_support', description=__doc__.split('\n')[0])
    parser.add_argument('study', type=Path, help='frozen study folder containing protocol.json.gz')
    path = parser.parse_args(argv).study
    try:
        out = report(path)
    except DAMAGE as e:
        parser.error(f'cannot assess {path}: {type(e).__name__}: {e}')
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
    return int(out['evidence'] == 'invalid')


if __name__ == '__main__':
    raise SystemExit(main())
