"""Never split an opening, its mirrors, seats or descendants across partitions."""
from hashlib import sha256
from collections import Counter
from .protocol import require

# training.economy.league.SEEDS, an independent frozen test. No import of its results.
RESERVED_SEEDS = frozenset(range(807000, 807064))
PARTITIONS = ('train', 'dev', 'calibration', 'test')


def partition(family, salt):
    require(all(isinstance(x, str) and x.strip() and '\0' not in x for x in (family, salt)),
            'missing family or experiment salt')
    n = int.from_bytes(sha256((salt + '\0' + family).encode()).digest()[:8], 'big') % 100
    return PARTITIONS[0 if n < 70 else 1 if n < 80 else 2 if n < 90 else 3]


def check(rows, *, salt, reserved_seeds=()):
    blocked = RESERVED_SEEDS.union(reserved_seeds)
    matches, seeds, families = {}, {}, {}
    counts = Counter()
    for r in rows:
        family, seed, match = r['family'], r['seed'], r['match']
        require(type(seed) is int and seed >= 0 and seed not in blocked, 'reserved or invalid opening')
        require(isinstance(match, str) and match.strip(), 'missing match')
        require(r['source'] in ('sim', 'sim-branch', 'synthetic'), 'not simulator data')
        require(r['split'] == partition(family, salt), 'partition mismatch')
        require(matches.setdefault(match, (family, seed)) == (family, seed), 'reused match')
        require(seeds.setdefault(seed, family) == family, 'opening leaks across families')
        require(families.setdefault(family, seed) == seed, 'family must inherit its original seed')
        counts[r['split']] += 1
    require(counts, 'empty dataset')
    return dict(families=len(families), matches=len(matches), rows=dict(counts))
