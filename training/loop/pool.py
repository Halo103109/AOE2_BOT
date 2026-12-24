"""Explicit opponent identities and opt-in, local-only controller bindings."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re

from . import siege
from .actions import PRODUCTION, extra_names
from .predict import Frozen
from .protocol import digest, fingerprint, require
from .runner import Binding

ORIGINS = ('sim-proxy', 'visible-rule', 'checkpoint', 'per-subset', 'verified-script', 'host-diagnostic')
KINDS = dict(zip(ORIGINS, ('base', 'fixed', 'network', 'external', 'external', 'external'), strict=True))


def name_ok(s):
    return isinstance(s, str) and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', s) is not None


def _tree(directory):
    paths = sorted(p for p in directory.rglob('*') if p.is_file()
                   and p.suffix in ('.py', '.json') and not
                   {'__pycache__', 'tests', 'examples'}.intersection(p.relative_to(directory).parts))
    require(paths, 'empty code tree')
    # Git checkouts may use different line endings on Colab and Windows.
    return digest({p.relative_to(directory).as_posix(): sha256(
        p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths})


@lru_cache(maxsize=1)
def build_id():
    """Fingerprint the executing Python sources, including the session adapter."""
    import sim.session
    return dict(sim=_tree(Path(sim.session.__file__).resolve().parents[1]),
                loop=_tree(Path(__file__).resolve().parent), siege=siege.micro_id())


def entry(family, origin, strategy='balanced', **options):
    return dict(family=family, origin=origin, strategy=strategy, controller=dict(kind=KINDS[origin], **options))


def builtin():
    return {
        'base': entry('governor-balanced', 'sim-proxy', scope='period'),
        'pressure': entry('governor-rush', 'sim-proxy', 'rush'),
        'economy': entry('governor-boom', 'sim-proxy', 'boom'),
        'rule': entry('visible-rule', 'visible-rule', scope='period'),
        'range-pressure': entry('counter-range', 'visible-rule', 'rush',
                                priority=['archer_full', 'archer'], scope='period'),
        'screen-pressure': entry('counter-screen', 'visible-rule', 'rush',
                                 priority=['skirmisher_full', 'skirmisher'], scope='period'),
        'stable-pressure': entry('counter-scout', 'visible-rule', 'rush',
                                 priority=['scout_full', 'scout'], scope='period'),
    }


@dataclass(frozen=True)
class Host:
    """A trusted application supplies this in memory, never by loading a dotted path.

    receipt must itself be pinned by the host's independent allowlist. A matched
    local script hash cannot on its own establish runtime or behavioral parity.
    """
    receipt: dict
    factory: object

    def verify(self, key, engine, scope, allow):
        r = self.receipt
        require(digest(r) in allow and callable(self.factory) and r['schema'] == 'ab.loop.host.v1'
                and r['binding'] == key and r['engine'] == engine and scope in r['scopes']
                and all(fingerprint(r[k]) for k in ('package', 'runtime', 'observation_audit',
                                                   'command_trace', 'real_comparison'))
                and r['per'] == 'passed' and r['xs'] in ('passed', 'absent')
                and r['unsupported'] == [] and r['fallbacks'] == [], 'unverified teacher host')


class Pool:
    """No entry becomes strong by name, publisher, or an unaudited win rate."""
    def __init__(self, entries, *, models=None, scripts=None, hosts=None, trusted=()):
        self.entries = deepcopy(entries)
        self.models = {}
        self.scripts = dict(scripts or {})
        self.hosts = dict(hosts or {})
        self.trusted = frozenset(trusted)
        self.engine = digest(build_id())
        require(entries and all(name_ok(k) for k in entries), 'invalid pool ID')
        for name, info in self.entries.items():
            c = info['controller']
            require(set(info) == {'family', 'origin', 'strategy', 'controller'}
                    and name_ok(info['family']) and name_ok(info['strategy'])
                    and info['origin'] in ORIGINS and KINDS[info['origin']] == c['kind'],
                    'invalid opponent identity')
            require(set(c) <= {'kind', 'tactics', 'scope', 'reserve', 'priority', 'sha256', 'bottom', 'extras',
                               'siege'}, 'unknown controller option')
            require(type(c.get('tactics', False)) is bool and c.get('scope', 'order') in ('order', 'period')
                    and (c['kind'] == 'fixed' or 'priority' not in c)
                    and all(p in PRODUCTION for p in c.get('priority', [])), 'invalid controller options')
            extra_names(c.get('extras'))
            require('siege' not in c or siege.settings(c['siege']) and c['kind'] != 'external'
                    and 'bottom' not in c, 'a siege plan needs the plain public Governor')
            if c['kind'] in ('network', 'external'):
                key = c['sha256']
                require(fingerprint(key), 'unversioned weights or program')
                if c['kind'] == 'network':
                    model = Frozen((models or {})[key])
                    require(model.sha256 == key and 'clone' in model.phases, 'untrained or stale actor')
                    self.models[key] = model
                elif info['origin'] == 'per-subset':
                    require(key in self.scripts and sha256(self.scripts[key]).hexdigest() == key,
                            'unverified PER bytes')
                elif info['origin'] == 'host-diagnostic':
                    from .script_host import Diagnostic
                    require(isinstance(self.hosts.get(key), Diagnostic) and self.hosts[key].key == key,
                            'unmatched diagnostic program')
                else:
                    require(isinstance(self.hosts.get(key), Host) and digest(self.hosts[key].receipt) in self.trusted,
                            'no trusted teacher receipt')
            else:
                require('sha256' not in c, 'proxy with a fake package hash')
            if 'bottom' in c:
                require(c['kind'] != 'external' and c['bottom'] in self.hosts,
                        'unknown bottom controller')
        self.identity = digest(dict(entries=self.entries, engine=self.engine,
                               receipts={k: digest(v.receipt) for k, v in self.hosts.items()}))

    def policy_id(self, name):
        e = self.entries[name]
        return digest(dict(engine=self.engine, strategy=e['strategy'], controller=e['controller']))

    def independence(self, left, right):
        require(left and right, 'empty opponent partition')
        for f in (lambda n: self.entries[n]['family'], self.policy_id):
            require(set(map(f, left)).isdisjoint(map(f, right)), 'opponent holdout leakage')
        def keys(names):
            return {self.entries[n]['controller'][attr] for n in names for attr in ('sha256', 'bottom')
                    if attr in self.entries[n]['controller']}
        require(keys(left).isdisjoint(keys(right)), 'relabelled held-out artifact')

    def bind(self, names, config, *, seed, reverse=False, rules=None, book=None,
             sample=(), stream=0, scope='open', mode='match'):
        """Use one factory per seat. No live world is passed to a factory."""
        from sim.rules import Rules
        slots = {int(k): n for k, n in names.items()}
        require(len(slots) == len(names) and all(k > 0 for k in slots)
                and set(sample) <= set(slots), 'unknown sample seat')
        players, bindings = {}, {}
        game = deepcopy(config)
        if mode == 'match':
            require(set(slots) == set(range(1, 1+len(game.get('teams', [None, None])))),
                    'one identity per match slot')
            game['strategies'] = [self.entries[slots[k]]['strategy'] for k in sorted(slots)]
        for seat, name in slots.items():
            e = self.entries[name]
            c = players[seat] = deepcopy(e['controller'])
            if seat in sample:
                require(c['kind'] == 'network', 'only policies may sample')
                c.update(sample=True, stream=stream)
            if c['kind'] == 'network':
                key = c['sha256']
                bindings[key] = Binding(key, lambda key=key: self.models[key])
            if c['kind'] != 'external' and 'bottom' not in c:
                continue
            k = c['bottom'] if 'bottom' in c else c['sha256']
            if e['origin'] == 'per-subset':
                from sim.match import Match
                from sim.per import for_match, parse
                require(mode == 'match', 'PER seat layout requires a match')
                sim_rules = (Rules.load() if rules is None else
                             Rules.from_dict(rules) if isinstance(rules, dict) else rules)
                program = parse(self.scripts[k])

                def create(program=program, seat=seat, rules=sim_rules):
                    return for_match(program, Match(**game), seat, seed=seed, reverse=reverse,
                                     rules=rules, book=book, auto_gather=False, allow_partial=False)
            else:
                host = self.hosts[k]
                if e['origin'] == 'host-diagnostic':
                    require(host.key == k, 'changed diagnostic')
                    c['diagnostic'] = True
                else:
                    require(isinstance(host, Host), 'unverified bottom')
                    host.verify(k, self.engine, scope, self.trusted)
                # Only the trusted adapter initializes public layout and
                # versioned rules. The controlled agent subsequently sees View.
                require(mode == 'match', 'external adapter requires a match')

                def create(host=host, seat=seat):
                    agent = host.factory(seat=seat, settings=deepcopy(game), seed=seed,
                                         reverse=reverse, rules=deepcopy(rules), book=deepcopy(book))
                    require(callable(getattr(agent, 'loop_state', None)), 'missing host memory probe')
                    return agent
            bindings[seat, k] = Binding(k, create)
        return game, players, bindings
