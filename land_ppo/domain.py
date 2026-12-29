"""Bind the accepted actor and public opponents to the clean engine's own standard book."""
from dataclasses import dataclass

from four_net import evidence, standard_domain
from pi_match import contract
from pi_ppo_4628 import probe, registration as abi
from training.loop import engines, league, pool
from training.loop.protocol import digest, require

from . import plan


@dataclass(frozen=True)
class Study(standard_domain.Study):
    bindings: dict

    def pool(self, models):
        entries = {name: b['entry'] for name, b in self.bindings.items()}
        weights = {}
        for name, model in models.items():
            require(name in ('behavior', 'candidate') and model['reference'] == self.reference,
                    'foreign policy')
            key = digest(model)
            weights[key] = model
            entries[name] = pool.entry('learned', 'checkpoint', self.strategy, sha256=key, **self.authority)
        actors = pool.Pool(entries, models=weights)
        require(actors.engine == self.engine and all(actors.policy_id(n) == b['policy']
                for n, b in self.bindings.items()), 'wrong simulator or opponent policy')
        # Only actor logits and its own scalar baseline are computed.
        actors.models = {k: evidence.Policy(v) for k, v in actors.models.items()}
        return actors


def running():
    engines.admit(abi.PIN)
    probe.python_backend()
    require(pool.build_id() == abi.SOURCES, 'unregistered simulator or loop sources')


def bind(p, engine, result):
    from tools import loop_reference
    engines.checkout(engine, abi.PIN)
    loop_reference.use_engine(engine)
    running()
    from sim.match import openings
    from sim.rules import Rules
    rules, book = Rules.load().export(), openings()
    require(dict(rules=digest(rules), book=digest(book)) == p['profile']
            and list(book['stock']) == plan.GAME['stock'], 'unexpected standard profile')
    authority = {k: p['settings'][k] for k in ('scope', 'tactics', 'reserve', 'siege')}
    study = Study(p['study'], p['reference'], p['engine'], rules, book, authority, p['strategy'],
                  league.Limits(**p['limits']), p['bindings'])
    warm = standard_domain.initialize(result, p)
    key = digest(warm)
    require(key != contract.MODELS['warm'] and study.pool(dict(behavior=warm)).models[key].sha256 == key,
            'unexpected initial behavior')
    return study, warm, dict(p, warm=key, vocabulary=digest(warm['vocab']['actor']),
                             ordered_profile=contract.ordered_profile(rules, book))
