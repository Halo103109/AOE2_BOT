"""Which exact simulator a study or course belongs to.

Public rules and openings can be equal in two simulator versions that play differently, so
their digests alone never select an engine. A plan names its engine in full. A plan without
an engine belongs to the simulators that existed before this field and runs on no later one.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from . import sim_evidence
from .pool import build_id
from .protocol import digest, fingerprint, require

LOADED = ('kernel', 'build', 'rules', 'openings')
# AOE2_sim before the 'engine' field: every siege course up to v3 was played on it.
ORIGINAL = dict(
    revision=sim_evidence.ENGINE_REVISION, tree=sim_evidence.ENGINE_TREE, kernel=sim_evidence.ENGINE_KERNEL,
    build='24a3e54461463c0270b7dd0ea56005f4a1b338f65af8d572f14621822e2b88df', rules=sim_evidence.PUBLIC_RULES,
    openings='4a198f43079fcc739ce845bba6fbdfda3980a386b6aa1d224290b5c7171bc317')
# Kernels that a plan without an engine may still use. Never add a later one, name it in the plan.
UNDECLARED = {
    'e3ef43c53d632d7234b66c8438a1827a27ec9351a2c044a704cfc54e24fd8a5e': '472b7a85, the sim submodule (0.6.8)',
    '23cd1c7c1baf7cf1ca8daf2bd7f211a871e95a5dad1314d5f31d4883506d9eae': '31865b97 (0.6.9)',
    ORIGINAL['kernel']: '85603a49',
}


def settings(raw):
    """revision and tree name the Git checkout, the other fields what Python really loaded."""
    require(isinstance(raw, dict) and set(raw) == {'revision', 'tree', *LOADED}
            and all(fingerprint(raw[k]) for k in LOADED)
            and all(isinstance(raw[k], str) and len(raw[k]) == 40 and set(raw[k]) <= set('0123456789abcdef')
                    for k in ('revision', 'tree')), 'invalid engine identity')
    return dict(raw)


def package():
    import sim.session
    return Path(sim.session.__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def kernel():
    """The same digest as tools.rl_training_eligibility.engine_fingerprint of AOE2_sim."""
    root = package()
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.suffix in ('.py', '.json'))
    return digest([[n, sha256((root/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest()]
                   for n in names if n.split('/')[0] not in ('tests', 'examples', '__pycache__')])


@lru_cache(maxsize=1)
def loaded():
    from sim.match import openings
    from sim.rules import Rules
    return dict(kernel=kernel(), build=build_id()['sim'], rules=Rules.load().fingerprint,
                openings=digest(openings()))


def running(pin):
    """The simulator in this process has to be the named one."""
    pin, found = settings(pin), loaded()
    wrong = [k for k in LOADED if found[k] != pin[k]]
    require(not wrong, f"needs AOE2_sim {pin['revision'][:8]}, the loaded simulator differs in {', '.join(wrong)}")
    return pin


@lru_cache(maxsize=4)
def _checkout(root, revision, tree):
    try:
        return sim_evidence._engine(root, revision, tree)
    except sim_evidence.Refused as e:
        raise ValueError(f'{root} is not a clean plain clone of AOE2_sim {revision[:8]}: {e.reason}') from None


def checkout(directory, pin):
    """Commit, tree and every file of the clone. Nothing of it is imported."""
    pin = settings(pin)
    return _checkout(Path(directory).resolve(), pin['revision'], pin['tree'])


def admit(raw):
    """Called by every study before it is built. raw is the plan's optional engine."""
    if raw is None:
        require(kernel() in UNDECLARED, 'a plan without an engine belongs to an earlier simulator. '
                'Run it there, or write a new plan that names this engine')
        return None
    pin = running(raw)
    checkout(package().parent, pin)
    return pin
