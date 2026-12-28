"""A public registration, independent of archive locations. No simulator or Torch."""
from pathlib import Path

from pi_audit import verified
from pi_match import contract as c
from pi_ppo_4628 import registration as newer
from training.loop import games, pool, rewards, siege, study
from training.loop.protocol import digest, fingerprint, require
from training.referee_data import schema

FLAGS = dict(formal_admission=False, deployment=False, training_eligible=False,
             champion_registration=False, new_updates=0, new_games=0)
SOURCES = {
    'v': ('ab.value-adapt.archive.v1/adapted', ('archive', 'report', 'model')),
    'q': ('ab.qprefix.result.v2/intervention', ('snapshot', 'audit', 'report', 'model')),
    'g': ('aoe2.referee.open-experiment.v1/history', ('report', 'model')),
}
ARMS = {'base': (), 'pi': ('pi',), 'pi+v': ('pi', 'v'), 'pi+q': ('pi', 'q'),
        'pi+v+q': ('pi', 'v', 'q')}
FAMILIES = 8


def registration(*, v=None, q=None, g=None, calibration=None):
    require(digest(c.registration()) == verified.PLAN
            and pool._tree(Path(pool.__file__).parent) == schema.V4.sources['loop']
            and siege.micro_id() == schema.V4.sources['siege'], 'changed reference or inference code')
    target = c.target()
    pins = dict(pi=dict(source='ab.continuity.adapt.v2/clone/adapted',
                        file=c.FILE, report=c.SEAL, model=c.MODELS['warm']))
    for name, values in (('v', v), ('q', q), ('g', g)):
        source, fields = SOURCES[name]
        if values is not None:
            pins[name] = dict(source=source, **dict(zip(fields, values, strict=True)))
    require((v is not None or g is not None) == (calibration is not None),
            'calibration prefix required only for V or G')
    accepted = dict(c.ACCEPTANCE)
    if calibration is not None:
        accepted['calibrate'] = calibration
    ids = list(accepted.values()) + [x for p in pins.values() for k, x in p.items() if k != 'source']
    require(all(map(fingerprint, ids)) and len(set(ids)) == len(ids), 'missing or repeated role digest')
    arms = {}
    for name, heads in ARMS.items():
        missing = sorted(set(heads)-pins.keys())
        arms[name] = dict(missing=missing, same_menu='BLOCKED' if missing else 'DIAGNOSTIC_ONLY',
                          intervention='BLOCKED' if missing or len(heads) > 1 else 'PLAN_ONLY',
                          reason='missing-head' if missing else
                          'no-registered-action-rule' if len(heads) > 1 else None)
    root = Path(__file__).resolve().parents[1]
    readers = ('joint_review', 'pi_audit', 'continuity', 'value_adapt', 'rolling', 'qprefix', 'referee_trends')
    return dict(schema='ab.joint-review.plan.v1', status='PLAN_ONLY', **FLAGS,
                code={name: pool._tree(root/name) for name in readers},
                simulator=schema.PIN_V4, engine=schema.V4.build,
                study=c.STUDY, producer=c.PRODUCER, reference=c.REFERENCE, profile=target['profile'],
                profile_order=c.ORDERED_PROFILE,
                interface=newer.interface(), reward=rewards.REWARD, settings=target['settings'],
                referee=dict(package=schema.V4.package, features=schema.FEATURE_SCHEMA,
                             use='post-hoc-only', status='DIAGNOSTIC_ONLY' if g else 'BLOCKED'),
                pins=pins, blocked_heads=sorted(SOURCES.keys()-pins.keys()),
                prefixes=accepted, split='dev', families=study.assignments(target)['dev'][:FAMILIES],
                evidence=dict(pi='multi-choice agreement with recorded rule', v='four-outcome error',
                              q='proof-bound sibling ranking', g='post-game natural outcome error',
                              win_rate_gain=None, existing_pi_comparison=verified.COMPARISON),
                arms=arms, followup=followup(target),
                excluded=dict(simulator=newer.PIN, engine=newer.ENGINE, reference=newer.REFERENCE,
                              reason='different-simulator-study-and-reference'))


def followup(target):
    """List possible future pairs. Never reserve, launch, or select games here."""
    salt = 'ab-joint-review-228-v1'
    seeds = games.allocate(2690000, {'dev': FAMILIES}, salt)['dev']
    require(max(seeds) < newer.QA_SEED and
            (c.exclusions() | {c.SEED, c.SMOKE_SEED}).isdisjoint(seeds), 'reserved follow-up opening')
    pairs = list(games.schedule(target['cases'], seeds, ['base', 'pi'], c.OPPONENTS,
                                salt=salt, split='dev', stage='joint-review-228'))
    return dict(status='NOT_AUTHORIZED', cases=target['cases'], base='balanced/delegate-0',
                policy='warm-clone/greedy', profile_order=c.ORDERED_PROFILE, opponents=list(c.OPPONENTS),
                seeds=seeds, salt=salt, mirrors=[False, True], arms=['base', 'pi'],
                jobs=len(pairs), schedule=digest(pairs), economy_s=600,
                bootstrap=dict(unit='opening-family', draws=2000, seed=17, level=.95),
                stop=['fixed-budget', 'identity-or-execution-failure', 'no-replacement'],
                timeout_limit=target['gate']['max_timeout'])
