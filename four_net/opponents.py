"""Only audited PER/XS hosts, never simulation rules under a teacher's name."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from training.loop import pool, script_host, teachers
from training.loop.protocol import digest, fingerprint, require, unseal
from tools import teacher_library

from .plan import read


def public_program(game, seat):
    """The only program available to a pathless diagnostic Factory."""
    from sim.match import Match
    from sim.per.host_scenario import load_for_match
    from sim.per.sources import MappingSource
    source = MappingSource({
        'ai/toy.per': b'(include "toy") (defrule (true) => (xs-script-call "Signal") (disable-self)) '
                      b'(defrule (goal 40 7) => (train villager) (disable-self))',
        'xs/toy.xs': b'void Signal() { xsSetGoal(40, 7); }',
    })
    return load_for_match(source, 'ai/toy.per', Match(**game), seat, per_root='ai', xs_root='xs')


class PublicProgramMismatch(ValueError):
    """Identifies the intended negative fixture failure in the child receipt."""


class PublicHost(script_host.Diagnostic):
    """Serialize the same Factory as a verified host, never a parsed guest program."""
    @property
    def factory(self):
        return self.script

    @property
    def receipt(self):
        return dict(schema='ab.loop.diagnostic.v1', program=self.factory.identity['seats']['2']['program'],
                    training_eligible=False)


def program(name, spec, path, game, seat, *, control=False):
    from sim.match import Match
    from sim.per.host import inspect
    from sim.per.host_scenario import load_for_match
    from sim.per.host_services import Services
    from sim.per.sources import MappingSource
    require(spec['difficulty'] == 'extreme' and seat in (1, 2), 'wrong script difficulty or seat')
    if name == 'official':
        files, entry = teachers.packages(game=path)['official']
        require(digest({k: sha256(v).hexdigest() for k, v in files.items()})
                == spec['package'], 'wrong official build')
    else:
        item = read(teacher_library.CATALOG)['entries'][spec['source']]
        require(digest(item) == spec['provenance'] and item['per_sha256'] == spec['package'],
                'unregistered library entry')
        entry = 'ai/'+item['stem']+'.per'
        files = {entry: teacher_library.read_entry(path, item)}
    standard = spec.get('scope') == 'standard-land-1v1'
    require(not control or standard, 'unregistered difficulty control')
    level = 'difficulty-hardest' if control else 'difficulty-extreme'
    maps = ('random-map', 'arabia-map', 'low-resources-start', 'dark-age-start') if standard else ('scenario-map',)
    script = load_for_match(MappingSource(files), entry, Match(**game), seat, per_root='ai', xs_root='xs',
                            defines=(level, 'conquest', *maps, 'tiny-map'))
    require({d for d in script.defines if d.startswith('difficulty-')} == {level}
            and f'up-player-{seat}' in script.defines and script.rules and fingerprint(script.digest),
            'wrong expanded script seat, rules or difficulty')
    gaps = inspect(script, service=Services)['gaps']
    require(not gaps, f'{name}: unsupported PER/XS sites ({sum(g["count"] for g in gaps)})')
    return script


def identity(p, name, path):
    info = dict(p['scripts'][name])
    del info['receipt']
    game = p['cases'][0]['game']
    seats = {}
    for seat in (1, 2):
        script = program(name, info, path, game, seat)
        seats[str(seat)] = dict(program=script.digest, defines=sorted(script.defines),
                                files=digest(dict(script.files)), rules=len(script.rules), xs=bool(script.includes))
        if info.get('scope') == 'standard-land-1v1':
            control = program(name, info, path, game, seat, control=True)
            require(control.digest != script.digest, 'indistinguishable difficulty programs')
            seats[str(seat)]['hardest_control'] = control.digest
    return dict(name=name, **info, seats=seats, engine=p['engine'], profile=p['profile'],
                case=digest(p['cases'][0]), auto_gather=False, allow_approximate=False,
                mode='sim-per-xs', original_game=False)


@dataclass(frozen=True)
class Factory:
    """Spawn-safe recipe. Reload and recheck the actual bytes inside each worker."""
    path: Path | None
    identity: dict

    def __call__(self, *, seat, settings, seed, reverse, rules, book):
        info = self.identity
        if self.path is None:
            require(info['name'] == 'public-fixture' and seat == 2, 'unknown diagnostic')
            script = public_program(settings, seat)
            if script.digest != info['seats'][str(seat)]['program']:
                raise PublicProgramMismatch('public fixture program changed')
        else:
            script = program(info['name'], info, self.path, settings, seat)
        require(script.digest == info['seats'][str(seat)]['program'], 'script changed after inspection')
        from sim.match import Match
        from sim.per.host_controller import for_match
        from sim.rules import Rules
        controller = for_match(script, Match(**settings), seat, seed=seed, reverse=reverse,
                               rules=Rules.from_dict(rules), book=book, allow_approximate=False, auto_gather=False)
        return script_host.SeatMachine(controller)


def approved(info, path, envelope, pin):
    require(fingerprint(pin), 'missing independent host approval')
    receipt = unseal(envelope, pin)
    key = digest(info)
    require(digest(receipt['identity']) == key and receipt['package'] == info['package']
            and receipt['runtime'] == info['engine'] and receipt['difficulty'] == 'extreme',
            'wrong host identity, package, runtime or difficulty')
    require(receipt['xs'] == ('passed' if any(v['xs'] for v in info['seats'].values()) else 'absent'),
            'wrong XS coverage')
    host = pool.Host(receipt, Factory(path, info))
    host.verify(key, info['engine'], info.get('scope', 'castle-push'), {pin})
    return host


def bind(p, paths):
    require(not p['missing_hosts'], 'missing independent host approval for '+','.join(p['missing_hosts']))
    hosts = {}
    for name, spec in p['scripts'].items():
        path = paths['game' if name == 'official' else 'library']
        info = identity(p, name, path)
        hosts[name] = approved(info, path, read(paths[name]), spec['receipt'])
    return hosts


def participants(study, models, hosts):
    entries, weights, bindings, trusted = {}, {}, {}, []
    for name, spec in models.items():
        key = digest(spec)
        weights[key] = spec
        entries[name] = pool.entry('learned', 'checkpoint', study.strategy, sha256=key, **study.authority)
    for name, host in hosts.items():
        key = host.receipt['binding']
        entries[name] = pool.entry(name, 'verified-script', sha256=key)
        bindings[key] = host
        trusted.append(digest(host.receipt))
    actors = pool.Pool(entries, models=weights, hosts=bindings, trusted=trusted)
    require(actors.engine == study.engine, 'different simulator')
    return actors
