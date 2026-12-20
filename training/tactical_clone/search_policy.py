"""Small integer-scored knight policy on top of one frozen prior, for multi-step search.

Config format (JSON-native, schema SCHEMA, every key required, no others):

    {"schema": SCHEMA, "prior": one of PRIORS, "actions": ["front", "raid", "withdraw"],
     "features": the plan's 11 public features in plan order,
     "buckets": [name for name, _ in BUCKETS],
     "deltas": one [front, raid, withdraw] row of ints in [-LIMIT, LIMIT] per bucket}

Score of an action = BASE if the prior picks it, else 0, plus the deltas of every
bucket the observation falls in. The highest score wins; ties go to the prior's
action, then TIE order (most conservative first). With all deltas zero the prior's
action always wins, so default(prior) reproduces the prior on every observation
that has riders. With no riders choose returns None. Inputs are only the frozen
features (validated by frozen_policy.features); buckets use only those public
values: no seats, maps, hidden crew, labels, holdout results or fitting.
"""
from __future__ import annotations

from .archive import encoded, stamp
from . import frozen_policy as fp
from .tactics import decide

SCHEMA = "tactical-clone.search-policy.v1"
PRIORS = ("clone", "manual", "shuffled", "blind", "withdraw")
BASE = 4  # one bucket can move two actions by up to 2 * LIMIT > BASE, so it may flip
LIMIT = 3
TIE = ("withdraw", "front", "raid")
NEAR = 16  # quarter tiles: four tiles
TC_DANGER = 40  # quarter tiles: ten tiles, beyond town-centre arrow reach
# Coarse public buckets, each a predicate of the validated feature dict. Seven
# buckets times three actions keep the adjustable dimension at 21.
BUCKETS = (
    ("outnumbered", lambda x: x["spears_per_rider"] >= 1),     # odds
    ("spears_close", lambda x: x["spear_range"] <= NEAR),      # distance
    ("pikes_seen", lambda x: x["pikes"] > 0),                  # fire risk
    ("tc_danger", lambda x: x["tc_range"] <= TC_DANGER),       # fire risk
    ("bleeding", lambda x: x["recent_loss"] > 0),              # losses
    ("wounded", lambda x: x["mean_hp"] <= 50),                 # losses
    ("workers_seen", lambda x: x["workers"] > 0),              # visible targets
)
NAMES = [name for name, _ in BUCKETS]
KEYS = {"schema", "prior", "actions", "features", "buckets", "deltas"}


def default(prior):
    """Neutral config: every delta zero, so choose returns exactly the prior's action."""
    if prior not in PRIORS:
        raise ValueError("unknown prior: " + repr(prior))
    plan = fp.study()
    return dict(schema=SCHEMA, prior=prior, actions=list(fp.ACTIONS),
                features=list(plan["features"]), buckets=list(NAMES),
                deltas=[[0, 0, 0] for _ in NAMES])


def check(config, plan):
    """Strictly validate a config against the sealed plan; return a normalized copy."""
    if not isinstance(config, dict) or set(config) != KEYS:
        raise ValueError("config needs exactly the keys " + ", ".join(sorted(KEYS)))
    if config["schema"] != SCHEMA:
        raise ValueError("unknown config schema")
    if type(config["prior"]) is not str or config["prior"] not in PRIORS:
        raise ValueError("unknown prior: " + repr(config["prior"]))
    if config["actions"] != list(fp.ACTIONS) or list(plan["actions"]) != list(fp.ACTIONS):
        raise ValueError("action order differs from front, raid, withdraw")
    if config["features"] != list(plan["features"]):
        raise ValueError("feature order differs from the plan")
    if config["buckets"] != NAMES:
        raise ValueError("bucket names or order differ")
    rows = config["deltas"]
    if not isinstance(rows, list) or len(rows) != len(NAMES):
        raise ValueError("deltas need one row per bucket")
    for row in rows:
        if not isinstance(row, list) or len(row) != len(fp.ACTIONS):
            raise ValueError("each delta row needs one entry per action")
        if any(type(d) is not int for d in row):
            raise ValueError("deltas must be plain integers (no bool, float, nan or inf)")
        if any(abs(d) > LIMIT for d in row):
            raise ValueError(f"deltas must lie in [-{LIMIT}, {LIMIT}]")
    return dict(config, actions=list(fp.ACTIONS), features=list(plan["features"]),
                buckets=list(NAMES), deltas=[list(r) for r in rows])


def parse(raw):
    """Read a JSON config, refusing NaN and Infinity constants."""
    return fp._json(raw)


def _sealed(plan):
    if not isinstance(plan, dict) or stamp(encoded(plan)) != fp.PINS["plan"]:
        raise ValueError("search policy needs the sealed plan")


def _tree(plan, bundle, name):
    if bundle is None:
        raise fp.Unavailable(f"{name} prior needs frozen_policy.load weights; none given")
    if not isinstance(bundle, fp.Frozen):
        raise ValueError("bundle must come from frozen_policy.load")
    if bundle.plan != plan:
        raise ValueError("bundle was loaded under another plan")
    model = bundle.models.get(name)
    key = "model" if name == "clone" else "shuffled"
    if not isinstance(model, dict) or stamp(encoded(model)) != bundle.digests.get(key):
        raise ValueError(f"{name} weights changed after verification")
    fp._tree(model, plan)
    return fp._json(encoded(model))  # private copy: later edits to the bundle cannot leak in


def build(plan, bundle, config):
    """Return choose(x) -> 'front' | 'raid' | 'withdraw' | None for one validated config."""
    _sealed(plan)
    if bundle is not None and not isinstance(bundle, fp.Frozen):
        raise ValueError("bundle must come from frozen_policy.load or be None")
    config = check(config, plan)
    name = config["prior"]
    model = _tree(plan, bundle, name) if name in fp.TREES else None
    actions = fp.ACTIONS
    # Only buckets with a non-zero row matter; drop the rest once, here.
    live = tuple((test, tuple(row)) for (_, test), row in zip(BUCKETS, config["deltas"])
                 if any(row))

    def prior(x):
        return fp._leaf(model, x)[0]["predict"] if model else decide(name, x)

    def choose(x):
        x = fp.features(x, plan)
        if not x["riders"]:
            return None
        first = prior(x)
        if not live:
            return first
        scores = [BASE if a == first else 0 for a in actions]
        for test, row in live:
            if test(x):
                scores = [s + d for s, d in zip(scores, row)]
        top = max(scores)
        best = {a for a, s in zip(actions, scores) if s == top}
        return first if first in best else next(a for a in TIE if a in best)

    choose.prior = name
    choose.official = bundle.official if model else None
    choose.config = config
    return choose
