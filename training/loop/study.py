"""Declarative, frozen experiment plan. Constructing a study does not run it."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path

from . import engines, games, league, siege
from .pool import Pool, builtin, entry, name_ok
from .protocol import digest, require
from .representation import inventory
from .rewards import REWARD

DEFAULT = Path(__file__).resolve().parents[2]/'experiments/learning/structured-v2.json'
SCHEMA = 'ab.loop.study.v1'
# Such a study only collects train, dev and calibration references. It never fits or opens a test.
PILOT = 'reference-pilot'


def load_plan(path=DEFAULT):
    return json.loads(Path(path).read_bytes())


def _split_sizes(plan):
    n = plan['families']
    cfg = plan['policy']
    require(set(n) == {'train', 'dev', 'calibration', 'qualify', 'assessment', 'league'}
            and set(cfg) == {'updates', 'families_per_update', 'replay_period', 'dev_per_update'}
            and all(type(v) is int and v > 0 for v in (*n.values(), *cfg.values())),
            'invalid stage budget')
    return dict(train=n['train']+cfg['updates']*cfg['families_per_update'],
                dev=n['dev']+n['qualify']+cfg['updates']*cfg['dev_per_update'],
                calibration=n['calibration'], test=n['assessment']+n['league'])


def assignments(plan):
    sizes = _split_sizes(plan)
    numbers = games.allocate(plan['first_seed'], sizes, plan['salt'])
    n = plan['families']
    count = plan['policy']
    out = {'train': numbers['train'][:n['train']], 'dev': numbers['dev'][:n['dev']],
           'calibration': numbers['calibration'], 'qualification': numbers['dev'][-n['qualify']:],
           'test': numbers['test'][:n['assessment']], 'league': numbers['test'][n['assessment']:]}
    for i in range(count['updates']):
        for partition, name, k in [('train', 'update', 'families_per_update'),
                                   ('dev', 'audit', 'dev_per_update')]:
            first = n[partition]+i*count[k]
            out[f'{name}-{i+1}'] = numbers[partition][first:first+count[k]]
    return out


class Study:
    def __init__(self, plan, *, entries=None, models=None, scripts=None, hosts=None,
                 trusted=(), incumbent=None, rules=None, book=None):
        self.config = p = deepcopy(plan)
        require(p['schema'] == SCHEMA and name_ok(p['name']) and isinstance(p['salt'], str)
                and set(p)-{'opening', 'engine', 'profile', 'purpose'} == {'schema', 'name', 'salt', 'first_seed', 'settings', 'cases',
                               'teach', 'known', 'unseen', 'anchors', 'families', 'learner',
                               'policy', 'gate', 'max_ece'} and ('engine' in p) == ('profile' in p)
                and p.get('purpose', PILOT) == PILOT, 'unknown study contract')
        # Before anything is built: equal rules and openings do not mean an equal engine.
        engines.admit(p.get('engine'))
        self.seeds = assignments(p)
        self.limits = league.Limits(**p['gate'])
        self.incumbent = incumbent
        self.models = dict(models or {})
        self.scripts, self.hosts, self.trusted = scripts, hosts, trusted
        self.rules, self.book = deepcopy(rules), deepcopy(book)
        from sim.rules import Rules
        from sim.match import openings
        profile = Rules.from_dict(self.rules) if self.rules is not None else Rules.load()
        # A plan that names its engine also names its rules and book, so a forgotten profile is refused.
        source = dict(rules=profile.fingerprint, book=digest(openings(self.book)))
        require('profile' not in p or p['profile'] == source,
                'the plan was frozen for other rules or another opening book, see --profile')
        if 'opening' in p:
            start = p['opening']
            require(self.book is not None and self.rules is not None and isinstance(start, dict)
                    and set(start)-{'safe_radius'} == {'rules', 'book', 'add'}
                    and start['rules'] == profile.fingerprint and start['book'] == digest(self.book),
                    'wrong or missing source profile for opening')
            additions = start['add']
            require(isinstance(additions, list) and additions and all(
                isinstance(item, list) and len(item) == 3 and isinstance(item[0], str)
                and item[0] in profile.types and all(type(v) in (float, int) and isfinite(v) for v in item[1:])
                for item in additions), 'invalid symmetric opening additions')
            self.book['start'].extend(deepcopy(additions))
            if 'safe_radius' in start:
                # The generator reserves only each start object's center.
                # A prepared building also needs its footprint kept clear.
                radius = start['safe_radius']
                require(type(radius) is int and isinstance(self.book.get('landscape'), dict)
                        and radius >= self.book['landscape'].get('safe_radius', 6),
                        'invalid landscape reservation')
                self.book['landscape']['safe_radius'] = radius
        self.profile = dict(source='explicit' if self.rules is not None else 'simulator-default',
                            units=len(profile.types), technologies=len(profile.techs),
                            civilizations=len(profile.civilizations), rules=profile.fingerprint,
                            book=digest(openings(self.book)))
        self.entries = builtin() if entries is None else deepcopy(entries)
        opts = p['settings']
        switch = opts.get('screen_probe', False)
        require(set(opts)-{'extras', 'screen_probe', 'siege'} == {'period', 'scope', 'tactics', 'reserve', 'economy_s',
                              'probes', 'alternatives', 'gamma', 'lam'} and type(opts['period']) is int
                and opts['period'] > 0 and type(opts['economy_s']) is int and opts['economy_s'] > 0
                and opts['scope'] in ('order', 'period') and type(opts['tactics']) is bool
                and len(opts['reserve']) == 4 and all(type(v) is int and v >= 0 for v in opts['reserve'])
                and 0 < opts['gamma'] <= 1 and 0 <= opts['lam'] <= 1
                and type(switch) is bool and (opts['probes'] or switch)
                and all(type(t) is int and t >= 0 for t in opts['probes'])
                and opts['probes'] == sorted(set(opts['probes']))
                and type(opts['alternatives']) is int and opts['alternatives'] >= (5 if switch else 3),
                'invalid decision settings')
        require(0 <= p['max_ece'] <= 1 and all(p['families'][k] >= self.limits.min_families
                for k in ('qualify', 'assessment', 'league')), 'insufficient gate budget')
        learn = p['learner']
        require(set(learn['tasks']) == {'clone', 'ppo', 'value', 'q'}
                and min(p['families']['train'], p['policy']['families_per_update']) >= learn['min_families'],
                'invalid model or insufficient training budget')
        self.authority = {k: opts[k] for k in ('tactics', 'scope', 'reserve')}
        if opts.get('extras'):
            require(learn['architecture'] == 'structured', 'extra menu needs variable-size output')
            self.authority['extras'] = opts['extras']
        if 'siege' in opts:
            self.authority['siege'] = siege.settings(opts['siege'])
            require(self.authority['siege'] is not None, 'empty siege plan')
        require(p['teach'] != 'base' and self.entries[p['teach']]['origin'] in ('visible-rule', 'checkpoint'),
                'need an identified menu demonstrator')
        base = self.entries['base']
        self.strategy = base['strategy']
        if 'bottom' in base['controller']:
            self.authority['bottom'] = base['controller']['bottom']
        rule = p['teach'] if self.entries[p['teach']]['origin'] == 'visible-rule' else 'rule'
        require(rule in self.entries and self.entries[rule]['origin'] == 'visible-rule',
                'a checkpoint demonstrator still needs a visible rule control')
        self.comparators = list(dict.fromkeys(['base', rule, p['teach']]))
        self.rule = rule
        for n in self.comparators:
            info = self.entries[n]
            require(info['strategy'] == self.strategy and info['controller'].get('bottom') in
                    (None, self.authority.get('bottom')), 'unmatched control bottom')
            info['controller'].update(self.authority)
        if incumbent is not None:
            require(incumbent in self.models, 'missing incumbent artifact')
            self.entries['incumbent'] = entry('past-model', 'checkpoint', self.strategy,
                                               sha256=incumbent, **self.authority)
        pool = self.pool()
        self.engine = pool.engine
        self._validate_population(pool, profile)
        self.reference = digest(dict(engine=self.engine, cases=p['cases'], authority=opts,
                                subject=pool.policy_id(p['teach']),
                                opponents=[pool.policy_id(k) for k in p['known']],
                                seats={n: pool.policy_id(n) for n in self.fixed_partners()},
                                profile=self.profile))
        self.frozen = dict(plan=p, openings=self.seeds, reference=self.reference, engine=self.engine,
                           pool=pool.identity, entries=pool.entries, reward=REWARD, incumbent=incumbent,
                           sensors=inventory(), profile=self.profile, rules=self.rules, book=self.book)
        self.id = digest(self.frozen)

    def fixed_partners(self):
        return sorted({n for case in self.config['cases'] for n in case['lineup'] if n not in ('@', '?')})

    def _validate_population(self, pool, profile):
        p = self.config
        for names in (p['known'], p['unseen'], p['anchors']):
            require(names and len(set(names)) == len(names) and all(n in pool.entries for n in names),
                    'unknown or repeated opponent')
        seen = p['known']+p['anchors']+self.fixed_partners()+self.comparators
        if self.incumbent:
            seen.append('incumbent')
        require(all(n in pool.entries and pool.entries[n]['origin'] != 'host-diagnostic'
                    for n in seen+p['unseen']), 'unknown or diagnostic participant')
        pool.independence(seen, p['unseen'])
        cases = p['cases']
        require(cases and len({c['name'] for c in cases}) == len(cases), 'invalid study cases')
        from sim.match import Match
        for case in cases:
            list(games.layouts(case))
            match = Match(**case['game'])
            require(all(not civ or civ in profile.civilizations for civ in match.civs),
                    'case civilization absent from selected profile')
            require(match.limit_s >= p['settings']['economy_s'] and
                    p['settings']['period'] >= match.interval, 'invalid decision or audit clock')
        require(not any(k in pool.entries for k in ('candidate', 'imitation', 'behavior', 'historical')),
                'reserved pool labels')

    def pool(self, extra=None):
        entries, weights = deepcopy(self.entries), dict(self.models)
        for name, spec in (extra or {}).items():
            key = digest(spec)
            weights[key] = spec
            entries[name] = entry('learned', 'checkpoint', self.strategy, sha256=key, **self.authority)
        return Pool(entries, models=weights, scripts=self.scripts, hosts=self.hosts, trusted=self.trusted)

    def reference_jobs(self, split):
        require(split in ('train', 'dev', 'calibration', 'test'), 'invalid data split')
        p = self.config
        opponents = p['unseen'] if split == 'test' else p['known']
        return list(games.schedule(p['cases'], self.seeds[split], [p['teach']], opponents,
                                   salt=p['salt'], split=split, stage='reference'))

    def population(self, split):
        """Name evaluation opponents explicitly. Test performance is out of population."""
        pool = self.pool()
        names = self.config['unseen' if split == 'test' else 'known']
        return dict(reference=self.reference, held_out_opponents=split == 'test',
                    demonstrator=self.config['teach'],
                    opponents={k: pool.policy_id(k) for k in names})

    def qualification_jobs(self):
        p = self.config
        return list(games.schedule(p['cases'], self.seeds['qualification'], p['unseen'], p['anchors'],
                                   salt=p['salt'], split='dev', stage='qualification'))

    def controls(self):
        return [*self.comparators, 'imitation']+(['incumbent'] if self.incumbent else [])

    def league_jobs(self):
        p = self.config
        return list(league.slate(p['cases'], self.seeds['league'], salt=p['salt'], split='test',
                                 contenders=['candidate', *self.controls()], common=p['known'],
                                 challenges=p['unseen']))

    def policy_opponents(self, step):
        opponents = list(self.config['known'])+['behavior']
        if step > 1 and step % self.config['policy']['replay_period'] == 0:
            opponents.append('imitation')
            if step > 2:
                opponents.append('historical')
        if self.incumbent:
            opponents.append('incumbent')
        return opponents

    def audit_jobs(self, step):
        subjects = ['candidate', 'behavior', *self.comparators]
        if step > 1:
            subjects.append('imitation')
        return list(games.schedule(self.config['cases'], self.seeds[f'audit-{step}'],
                    subjects, self.config['known'], salt=self.config['salt'],
                    split='dev', stage='audit'))

    def policy_jobs(self, step):
        return list(games.schedule(self.config['cases'], self.seeds[f'update-{step}'],
                    ['behavior'], self.policy_opponents(step), salt=self.config['salt'],
                    split='train', stage='ppo'))

    def describe(self):
        p = self.config
        stages = {k: len(self.reference_jobs(k)) for k in ('train', 'calibration', 'dev', 'test')}
        settings = p['settings']
        triggers = len(settings['probes']) + int(settings.get('screen_probe', False))
        forks = (stages['train']+stages['dev']+stages['test'])*triggers*settings['alternatives']
        rounds = range(1, p['policy']['updates']+1)
        stages.update(qualification=len(self.qualification_jobs()), league=len(self.league_jobs()),
                      ppo=sum(len(self.policy_jobs(i)) for i in rounds),
                      audit=sum(len(self.audit_jobs(i)) for i in rounds))
        cases = [dict(name=c['name'], terrain=c['game'].get('terrain', 'open'),
                      teams=c['game']['teams'], civs=c['game'].get('civs', [])) for c in p['cases']]
        return dict(study=self.id, reference=self.reference, engine=self.engine, simulator=p.get('engine'), reward=REWARD,
                    profile=self.profile, actors={k: v['origin'] for k, v in self.entries.items()},
                    families={k: len(v) for k, v in self.seeds.items()},
                    schedule=stages, max_full_games=sum(stages.values()), max_continuations=forks,
                    cases=cases, authority=self.authority,
                    experimental=siege.experimental(self.authority.get('siege')), controls=self.controls(),
                    learning=p['learner'], limits=asdict(self.limits), representation=inventory(),
                    intervention_probes=settings['probes'], screen_probe=settings.get('screen_probe', False),
                    discount=dict(gamma=settings['gamma'], lam=settings['lam']),
                    population=self.population('train'), challenge_population=self.population('test'),
                    policy=p['policy'],
                    status='configuration-only')
