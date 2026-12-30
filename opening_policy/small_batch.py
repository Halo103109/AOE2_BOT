"""Bounded first-batch template. This file does not open, dispatch or fit matches."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from training.loop.protocol import digest, fingerprint

from .comparison import Manifest, label
from .menu import check
from .ordinary import Slot, preview
from .treasury import DIRECT, FARM_MIXED, authority

# A plain default map is not re-rolled by changing only the supply seed.
# Each tuple is (ordinary Governor plan, forward spacing, reverse spacing).
TRAIN = (("rush", 26, 38), ("boom", 29, 37), ("rush", 43, 25),
         ("boom", 33, 47), ("rush", 45, 42), ("boom", 41, 32))
# screen-pilot-v3, open-study-v1/v2 and the previous standard land studies.
RESERVED_OPEN_SPACINGS = (27, 30, 36)
DEV = (("rush", 34), ("boom", 39))


def _config(opponent, spacing):
    # four_net/standard.json, varying only layout spacing and ordinary plans.
    # SIM match defaults would silently use cap=100 and limit_s=3000.
    return dict(teams=[1, 2], ages=[1, 1], terrain="open", stock=[200, 200, 100, 150],
                cap=200, hz=2, interval=3, limit_s=5400, spacing=spacing,
                strategies=["balanced", opponent])


def _geometry(spacing):
    """Canonical pre-mirror homes and dimensions from the frozen SIM. No Session or World."""
    from sim import match

    cfg = match.Match(**_config("balanced", spacing))
    grid, homes = match._layout(cfg, False)
    return grid.width, grid.height, tuple(sorted(homes.items()))


def _check_geometries(rows, exposed):
    # For this two-seat plain map the width is 2*(ceil(spacing/2)+16).
    # Equal width requires equal or adjacent input spacing. Keep original
    # family keys compatible and also check any physically identical alias.
    from sim import match

    check(not match.openings().get("landscape"), "need plain map without generated terrain")
    known = {family for family, _ in exposed}
    used = {_geometry(s) for s in RESERVED_OPEN_SPACINGS}
    for r in rows:
        s = r.spacing
        view = _geometry(s)
        check(view not in used, "repeated or reserved ordinary layout")
        used.add(view)
        for other in (s - 1, s + 1):
            if other >= 25 and digest(("map-1v1", "open", other, None)) in known:
                check(view != _geometry(other), "exposed ordinary layout alias")


@dataclass(frozen=True)
class Entry:
    opponent: str
    spacing: int
    seed: int
    slot: Slot

    @property
    def config(self):
        return _config(self.opponent, self.spacing)


@dataclass(frozen=True)
class Controls:
    ttl: int
    save_ticks: int
    diversions: bool
    survey: bool
    temperature: float


@dataclass(frozen=True)
class FirstBatch:
    build: str
    before: str
    train: tuple[Entry, ...]
    dev: tuple[Entry, ...]
    exposed: tuple[tuple[str, str], ...]
    resample_seed: int
    controls: Controls

    @property
    def digest(self):
        return digest(("ordinary-first-3", asdict(self)))

    def bind_training(self, index, driver, *, expected):
        check(expected == self.digest and type(index) is int and 0 <= index < len(self.train),
              "wrong train plan or slot")
        return self.train[index].slot.bind(driver, build=self.build, model=self.before,
                                           plan=self.digest)

    def evaluation(self, after, *, expected):
        """No development registration for an unchanged or unregistered model."""
        check(expected == self.digest and fingerprint(after) and after != self.before,
              "need a new candidate on the original plan")
        seen = self.exposed + tuple((r.slot.fixture.family, r.slot.fixture.opening)
                                    for r in self.train)
        return Manifest(self.dev[0].slot.conditions, self.before, after, "dev",
                        tuple(r.slot.fixture for r in self.dev), seen, self.resample_seed)


def first_batch(*, build, before, seed, stream, resample_seed, exposed, ttl, save_ticks,
                exclusive, diversions, survey, temperature=1.):
    """Produce twelve training slots and four mirrored development slots for B and C.

    The caller supplies verified identities, disjoint seed allocations and history.
    There is intentionally no default old-run registry or budget reset.
    """
    check(fingerprint(before) and all(type(x) is int and x >= 0
          for x in (seed, stream, resample_seed)), "invalid model or seed")
    check(type(exposed) is tuple and all(type(p) is tuple and len(p) == 2
          and all(map(label, p)) for p in exposed), "invalid exposure registry")
    check(set(authority(exclusive)) <= set(FARM_MIXED),
          "ordinary batch requires mixed construction and economy for farming")
    modes = {1: {k: "policy" for k in (*DIRECT, "lifecycle")}}

    def entry(i, name, spacing, reverse, greedy):
        slot = preview(_config(name, spacing), seed=seed+i, stream=stream+i, seat=1,
                       build=build, modes=modes, ttl=ttl, save_ticks=save_ticks,
                       reverse=reverse, exclusive=exclusive, diversions=diversions,
                       survey=survey, greedy=greedy, temperature=1. if greedy else temperature)
        return Entry(name, spacing, seed+i, slot)

    rows = [(name, left, False) for name, left, _ in TRAIN]
    rows += [(name, right, True) for name, _, right in TRAIN]
    train = tuple(entry(i, name, spacing, rev, False)
                  for i, (name, spacing, rev) in enumerate(rows))
    dev = tuple(entry(len(train)+i, name, spacing, rev, True)
                for i, (name, spacing) in enumerate(DEV) for rev in (False, True))
    families, openings = {x for x, _ in exposed}, {y for _, y in exposed}
    for row in (*train, *dev[::2]):
        f = row.slot.fixture
        check(f.family not in families and f.opening not in openings, "repeated or exposed opening")
        families.add(f.family)
        openings.add(f.opening)
    _check_geometries((*train, *dev[::2]), exposed)
    for a, b in zip(dev[::2], dev[1::2], strict=True):
        check(replace(a.slot.fixture, reverse=True) == b.slot.fixture, "mismatched mirrors")
    tc, dc = train[0].slot.conditions, dev[0].slot.conditions
    check(all(r.slot.conditions == tc for r in train) and all(r.slot.conditions == dc for r in dev)
          and replace(tc, inference=dc.inference) == dc, "inconsistent execution settings")
    controls = Controls(ttl, save_ticks, diversions, survey, float(temperature))
    return FirstBatch(build, before, train, dev, exposed, resample_seed, controls)
