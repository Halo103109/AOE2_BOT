"""The boundary between one registered slot and an independently accepted WHOLE-01.

No default approval, host fork, background loop, retry or second Session writer.
The caller supplies the external review registry and records the launch budget.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from inspect import Parameter, signature
from pathlib import Path
from re import fullmatch

from training.loop.protocol import digest, fingerprint

from .bridge import Campaign
from .comparison import Manifest
from .menu import check
from .optimizer import model_ok
from .ordinary import Slot, identify, preview
from .small_batch import Entry, FirstBatch
from .treasury import DIRECT

SIM = "4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb"
ENGINE = "9b296621c2c0248b516ebb423a23cb5c678577c71c0f4871d45b5c16d63170af"
RULES = "f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4"
REJECTED = "17db99de3c380cbb05b95301c1a0b166763a8882"
OLD_HOST = "22ac3a6417f18a9bc825ac872d87fb62363ce05578ec7c2da05c9466d9e52bb4"


def _hash(file):
    return sha256(file.read_text(encoding="utf8").encode("utf8")).hexdigest()


def _package(root):
    return digest(sorted((p.relative_to(root).as_posix(), _hash(p)) for p in root.rglob("*.py")))


@dataclass(frozen=True)
class Installed:
    adapter: str
    host: str
    engine: str
    rules: str
    protocol: str
    blockers: tuple[str, ...]
    coordinator: str = ""


@dataclass(frozen=True)
class Review:
    """An independent registry resolves these facts. A local manifest cannot approve itself."""
    installed: Installed
    bot_commit: str
    host_commit: str
    evidence: str

    @property
    def build(self):
        return digest(("campaign-host-1", SIM, asdict(self)))


def _signature(ctor):
    try:
        init = signature(ctor.__init__)
        init.bind(None, {}, seed=0, modes={}, book=None, reverse=False)
        flag = init.parameters["reverse"]
        signature(ctor.step).bind(None, None, {}, ticks=None, faults=None)
        return flag.kind == Parameter.KEYWORD_ONLY and flag.default is False
    except (AttributeError, TypeError, ValueError, KeyError):
        return False


def inspect_host():
    """Read source identities and interface shape only. Does not instantiate a session."""
    from sim import Rules, startup
    from whole_game import VERSION, host

    root = Path(host.__file__).parent
    issues = []
    if _hash(root / "host.py") == OLD_HOST:
        issues.append("rejected-host-17db99d")
    if not _signature(host.WholeGame):
        issues.append("need-explicit-reverse-and-step")
    try:
        signature(host._settle).bind(None, None, None, (), ())
    except (AttributeError, TypeError, ValueError):
        issues.append("review-budget-hook")
    if VERSION != "ab.whole.v1":
        issues.append("review-protocol")
    coordinator = ""
    try:
        from land_ppo import resources, store as land_store
        from pi_ppo_4628 import bridge as paths
        from pi_parallel import runner, store
        from training.loop import archive, protocol
        from training.open_parallel import guard

        signature(resources.ResourceDispatch.__init__).bind(
            None, None, None, None, None, binding=None, worker=None, verify=None, publish=None)
        signature(resources.verified).bind(None, None, None, binding=None, verify=None)
        coordinator = digest([_hash(Path(m.__file__)) for m in
                              (resources, land_store, paths, runner, store, guard, archive, protocol)])
    except (AttributeError, TypeError, ImportError, ValueError):
        issues.append("need-resource-dispatch-and-verification")
    rules = Rules.load().fingerprint
    if (getattr(host, "SIM_REVISION", None) != SIM or getattr(host, "SIM_SOURCE", None) != ENGINE
            or startup.ENGINE != ENGINE or rules != RULES):
        issues.append("different-sim-or-rules")
    return Installed(_package(Path(__file__).parent), _package(root), startup.ENGINE, rules,
                     VERSION, tuple(issues), coordinator)


def _authorize(actual, lookup, expected):
    check(not actual.blockers, "blocked WHOLE-01 " + ", ".join(actual.blockers))
    check(callable(lookup), "missing independent host review")
    review = lookup(actual)
    check(type(review) is Review and review.installed == actual and fingerprint(review.evidence)
          and all(type(k) is str and fullmatch("[0-9a-f]{40}", k)
                  for k in (review.bot_commit, review.host_commit))
          and review.host_commit != REJECTED, "missing or stale host review")
    check(expected is None or expected == review.build, "changed approved build")
    return review


def authorize(lookup, *, expected=None):
    """Resolve a reviewed build before planning. Recheck on entry with the pinned build."""
    return _authorize(inspect_host(), lookup, expected)


def _request(batch, row, model, expected, manifest, manifest_digest):
    """No Session. Recompute this slot before using any launch allowance."""
    check(type(batch) is FirstBatch and expected == batch.digest and type(row) is Entry,
          "wrong plan or entry")
    model_ok(model)
    dev = manifest is not None
    if dev:
        check(type(manifest) is Manifest and manifest_digest == manifest.digest
              and manifest == batch.evaluation(manifest.after, expected=expected)
              and row in batch.dev and model.version in (manifest.before, manifest.after),
              "wrong development entry")
    else:
        check(manifest_digest is None and row in batch.train and model.version == batch.before,
              "wrong training entry")
    return _options(batch, row, dev)


def _options(batch, row, dev):
    choice = row.slot.fixture
    modes = {1: {key: "policy" for key in (*DIRECT, "lifecycle")}}
    c = batch.controls
    options = dict(seed=choice.stream, ttl=c.ttl, save_ticks=c.save_ticks,
                   exclusive=row.slot.exclusive, diversions=c.diversions,
                   greedy=dev, temperature=1. if dev else c.temperature)
    spec = preview(row.config, seed=row.seed, stream=choice.stream, seat=1, build=batch.build,
                   modes=modes, reverse=choice.reverse, survey=c.survey,
                   **{k: v for k, v in options.items() if k != "seed"})
    check(spec == row.slot, "changed preview or controls")
    return modes, options


def _construct(ctor, row, modes):
    """One explicit constructor call. Never retry a failed mirror in the forward direction."""
    reverse = row.slot.fixture.reverse
    game = ctor(row.config, seed=row.seed, modes=modes, book=None, reverse=reverse)
    s = game._session
    check(s._spec["reverse"] is reverse and s._spec["seed"] == row.seed
          and s.seats == s.manual == (1, 2) and not s.done and s.turn.index == 0
          and s.turn.tick == s.tick == game.beat.tick == 0 and game.beat.generation == 1,
          "unexpected direction or session")
    return game


def open_driver(batch, row, model, *, expected, lookup, manifest=None, manifest_digest=None):
    """After external attempt registration, open exactly one approved slot at tick zero."""
    from sim.session import Session
    from whole_game.host import WholeGame

    from .diagnostic import Diagnostic, check_plan

    if type(batch) is Diagnostic:
        check(lookup is manifest is manifest_digest is None, "diagnostic has no independent review or dev")
        check_plan(batch, row, model, expected=expected)
        modes, options = _options(batch, row, False)
    else:
        check(type(batch) is FirstBatch and fingerprint(batch.build), "need approved build")
        authorize(lookup, expected=batch.build)
        modes, options = _request(batch, row, model, expected, manifest, manifest_digest)
    game = _construct(WholeGame, row, modes)
    check(type(game) is WholeGame and type(game._session) is Session, "unexpected host")
    return _bind(game, batch, row, model, options)


def _bind(game, batch, row, model, options):
    """Bind the requested policy only after direction and initial counters agree."""
    controller = model.controller(game._governors[1].rules, match=game.beat.match_id,
                                  generation=1, seat=1, **options)
    driver = Campaign(game, {1: controller}, survey=batch.controls.survey)
    actual = identify(driver, build=batch.build)
    check(Slot(actual.conditions, actual.fixture, actual.exclusive) == row.slot
          and actual.model == model.version, "host changed registered inputs")
    return driver


if __name__ == "__main__":
    import json
    report = inspect_host()
    print(json.dumps(dict(installation=asdict(report), approved=False), sort_keys=True))
    raise SystemExit(2 if report.blockers else 0)
