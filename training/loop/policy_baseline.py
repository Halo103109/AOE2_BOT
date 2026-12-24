"""Read-only, train-derived controls for same-state policy diagnostics.

The controls use ONLY the legal mask or the complete aligned public option
descriptors. No opponent, hidden state, outcome or fitted network feature is
used in their choice. They are not actors, labels, execution or a gate.
"""
from collections import Counter, defaultdict
from fractions import Fraction

from . import data, shards
from .protocol import digest, fingerprint, require

SCHEMA = 'ab.loop.policy-controls.v1'
# Diagnostic support, not a new imitation/promotion threshold.
MIN_FAMILIES = 8
PARAMETERS = dict(min_families=MIN_FAMILIES, weighting='published-nontrivial-row-weight',
                  options='exact legal set and aligned public option descriptions',
                  tie='lower action number', fallback='weighted train menu, then global train prior')


def support(n):
    return 'unseen' if n == 0 else 'low_support' if n < MIN_FAMILIES else 'sufficient_support'


def option_key(legal, options):
    return digest([list(legal), options])


def record(row):
    legal = tuple(i for i, ok in enumerate(row['mask']) if ok)
    require(legal and legal[0] == 0 and list(legal) == row['state']['choices']
            and row['expert'] in legal, 'invalid policy control observation')
    return dict(legal=legal, option_key=option_key(legal, row['state']['tables']['options']),
                teacher=row['expert'], family=row['family'], match=row['match'],
                seat=row['seat'], split=row['split'], weight=row['weight'],
                controllable=len(legal) > 1)


def learn(rows, weights=None):
    """Optimize a fixed-menu/option predictor for the supplied global scoring weights.

    The caller chooses the scoring population BEFORE looking at individual
    menus. In contrast to a conditional per-menu equal-game prior, this
    fits each key with the same weights and denominator as the global score.
    """
    menus, options, offered, counts = {}, {}, set(), Counter()
    stream = ((r, r['weight']) for r in rows) if weights is None else zip(rows, weights, strict=True)
    for r, w in stream:
        require(r['split'] == 'train' and r['controllable'] and w > 0, 'only train choices')
        legal, teacher = tuple(r['legal']), r['teacher']
        require(teacher in legal, 'invalid teacher choice')
        w = Fraction(w)
        offered.update(legal)
        counts[teacher] += w
        for groups, key in ((menus, legal), (options, r['option_key'])):
            group = groups.setdefault(key, [Counter(), set(), 0])
            group[0][teacher] += w
            group[1].add(r['family'])
            group[2] += 1

    def table(groups, field):
        return [dict(**{field: list(k) if field == 'menu' else k},
                     action=min(g[0], key=lambda a: (-g[0][a], a)),
                     families=len(g[1]), decisions=g[2], support=support(len(g[1])))
                for k, g in sorted(groups.items())]
    return dict(prior=sorted(offered, key=lambda a: (-counts[a], a)),
                menus=table(menus, 'menu'), options=table(options, 'key'))


COUNTS = {'action', 'families', 'decisions', 'support'}


def _natural(value):
    return type(value) is int and value >= 0


def check_table(table):
    """Refuse a table that learn() cannot have written, before any row becomes a dict key.

    An option row names no legal set. Only the train data can tell whether its
    action was offered, see check_support.
    """
    require(isinstance(table, dict) and set(table) == {'prior', 'menus', 'options'}
            and all(isinstance(rows, list) for rows in table.values()), 'invalid frozen policy control table')
    prior = table['prior']
    require(all(map(_natural, prior)) and len(set(prior)) == len(prior), 'invalid frozen control prior')
    for name, field in (('menus', 'menu'), ('options', 'key')):
        seen = set()
        for r in table[name]:
            require(isinstance(r, dict) and set(r) == COUNTS | {field}, 'invalid frozen control row')
            key = r[field]
            if field == 'menu':
                require(isinstance(key, list) and all(map(_natural, key)) and len(key) > 1
                        and key[0] == 0 and key == sorted(set(key)), 'invalid frozen control menu')
                key = tuple(key)
            else:
                require(fingerprint(key), 'invalid frozen control option')
            require(key not in seen, f'repeated frozen control {field}')
            seen.add(key)
            require(_natural(r['action']) and r['action'] in (key if field == 'menu' else prior),
                    'illegal frozen control')
            require(_natural(r['families']) and _natural(r['decisions'])
                    and 0 < r['families'] <= r['decisions'] and r['support'] == support(r['families']),
                    'invalid frozen control support')
    require(set(prior) == {a for r in table['menus'] for a in r['menu']}, 'invalid frozen control prior')


def check_support(table, train):
    """Match every row of a checked table with the decisions of its own train data.

    Counts and legal sets only. The learned action is not derived again, so a legal
    but different action is not detected here.
    """
    menus, options = {}, {}
    for row in train['rows']:
        if sum(row['mask']) < 2:
            continue
        r = record(row)
        for groups, key in ((menus, r['legal']), (options, r['option_key'])):
            group = groups.setdefault(key, [r['legal'], set(), 0])
            group[1].add(r['family'])
            group[2] += 1
    for name, groups, rows in (('menus', menus, {tuple(r['menu']): r for r in table['menus']}),
                               ('options', options, {r['key']: r for r in table['options']})):
        require(rows.keys() == groups.keys(), f'frozen control {name} are not those of the train data')
        for key, (legal, families, decisions) in groups.items():
            r = rows[key]
            require(r['action'] in legal, 'illegal frozen control')
            require((r['families'], r['decisions']) == (len(families), decisions),
                    'frozen control support differs from the train data')


class Controls:
    def __init__(self, table):
        check_table(table)
        self.order = table['prior']
        self.menus = {tuple(r['menu']): r for r in table['menus']}
        self.options = {r['key']: r for r in table['options']}

    def choices(self, row):
        legal = tuple(row['legal'])
        menu = self.menus.get(legal)
        ordinary = next((a for a in self.order if a in legal), min(legal))
        action = ordinary if menu is None else menu['action']
        opt = self.options.get(row['option_key'])
        other = action if opt is None else opt['action']
        require(action in legal and other in legal, 'illegal frozen control')
        return dict(weighted_menu=action, option_only=other,
                    menu_support=support(0 if menu is None else menu['families']),
                    option_support=support(0 if opt is None else opt['families']))


def _identity(train, model):
    require(train['task'] == 'clone' and train['split'] == 'train' and 'clone' in model['phases']
            and model['reference'] == train['reference'], 'only matching clone train data')
    return dict(schema=SCHEMA, train=shards.dataset_id(train), source_model=digest(model),
                parameters=dict(PARAMETERS), reference=train['reference'], engine=train['engine'],
                salt=train['salt'], families=sorted({a['family'] for a in train['audits']}),
                seeds=sorted({a['seed'] for a in train['audits']}),
                matches=sorted({a['match'] for a in train['audits']}))


def freeze(train, model):
    """Compute a deterministic diagnostic artifact with explicit train/model identity."""
    data.validate(train)
    identity = _identity(train, model)
    rows = (record(r) for r in train['rows'] if sum(r['mask']) > 1)
    return dict(identity, table=learn(rows))


def verify_source(artifact, train, model):
    """Check provenance and legality of a published immutable artifact; do not refit its table."""
    require(all(artifact.get(k) == v for k, v in _identity(train, model).items()),
            'wrong frozen policy control provenance')
    check_table(artifact.get('table'))
    check_support(artifact['table'], train)


def admitted(artifact, held, spec):
    require(artifact['schema'] == SCHEMA and artifact['parameters'] == PARAMETERS
            and fingerprint(artifact['train']) and fingerprint(artifact['source_model'])
            and held['task'] == 'clone' and held['split'] in ('dev', 'test')
            and all(artifact[k] == held[k] for k in ('reference', 'engine', 'salt'))
            and all(set(artifact[key]).isdisjoint(a[field] for a in held['audits'])
                    for key, field in (('families', 'family'), ('seeds', 'seed'), ('matches', 'match'))),
            'wrong policy control population or overlapping training families')
    if spec['phases'] == ['clone']:
        require(artifact['source_model'] == digest(spec), 'policy controls of another clone')
    return Controls(artifact['table'])


class Comparison:
    """Stream the exact published nontrivial decision set and its row weights."""
    def __init__(self, artifact, held, spec):
        self.artifact = artifact
        self.control = admitted(artifact, held, spec)
        self.mass = 0.
        self.hits = Counter()
        self.scope = defaultdict(lambda: [0, set(), 0.])
        self.n = 0
        self.families = set()

    def add(self, row, top):
        r = record(row)
        if not r['controllable']:
            return
        choices = self.control.choices(r)
        w = r['weight']
        self.n += 1
        self.families.add(r['family'])
        self.mass += w
        for k, a in (('model', top), ('weighted_menu', choices['weighted_menu']),
                     ('option_only', choices['option_only'])):
            self.hits[k] += w*(a == r['teacher'])
        for key in ('menu_support', 'option_support'):
            item = self.scope[key, choices[key]]
            item[0] += 1
            item[1].add(r['family'])
            item[2] += w

    def report(self):
        scores = {k: self.hits[k]/self.mass if self.mass else None
                  for k in ('model', 'weighted_menu', 'option_only')}
        return dict(status='diagnostic-only' if self.mass else 'no-choice',
                    artifact=digest(self.artifact), train=self.artifact['train'],
                    source_model=self.artifact['source_model'], parameters=self.artifact['parameters'],
                    decisions=self.n, families=len(self.families), weight=self.mass, accuracy=scores,
                    gain={k: scores['model']-scores[k] if self.mass else None
                          for k in ('weighted_menu', 'option_only')},
                    coverage={key: {status: dict(decisions=self.scope[key, status][0],
                                    families=len(self.scope[key, status][1]),
                                    share=self.scope[key, status][2]/self.mass if self.mass else None)
                                    for status in ('unseen', 'low_support', 'sufficient_support')}
                              for key in ('menu_support', 'option_support')},
                    paid_production=None, terminal_return=None,
                    interpretation='Same-state action agreement only; positive gain is not proof of battle reading or winning.')
