"""Out-of-distribution sparse-army diagnostic panel for AB-Net."""
import random

GROUPS = ('feudal_skirm', 'feudal_sparse', 'castle_sparse', 'castle_mix')


def _split(rng, total, slots):
    cuts = sorted(rng.sample(range(total + slots - 1), slots - 1))
    bounds = (-1, *cuts, total + slots - 1)
    return [bounds[i + 1] - bounds[i] - 1 for i in range(slots)]


def _upgrades(rng):
    return tuple(8 if rng.getrandbits(1) else 0 for _ in range(3))


def _feudal_skirm(rng):
    e_skirm = rng.randint(1, 7)
    e_arch = rng.randint(0, min(2, e_skirm))
    e_spear = rng.randint(0, 3)
    return (
        0, rng.randint(0, 4), rng.randint(1, 12), rng.randint(0, 4),
        0, e_spear, e_arch, e_skirm,
        0, 0, 0, 0,
    )


def _feudal_sparse(rng):
    own = _split(rng, rng.randint(0, 7), 3)
    enemy = _split(rng, rng.randint(1, 4), 3)
    return (0, *own, 0, *enemy, 0, 0, 0, 0)


def _castle_sparse(rng):
    own = _split(rng, rng.randint(0, 8), 4)
    enemy = _split(rng, rng.randint(1, 5), 4)
    return (*own, *enemy, *_upgrades(rng), 8)


def _castle_mix(rng):
    enemy = _split(rng, rng.randint(2, 12), 4)
    if sum(v > 0 for v in enemy) < 2:
        return None
    own = _split(rng, rng.randint(0, 12), 4)
    return (*own, *enemy, *_upgrades(rng), 8)


_DRAWERS = (
    ('feudal_skirm', _feudal_skirm),
    ('feudal_sparse', _feudal_sparse),
    ('castle_sparse', _castle_sparse),
    ('castle_mix', _castle_mix),
)


def panel(excluded, n_per_group=128, seed=65537):
    """Return deterministic, deduplicated diagnostic rows outside ``excluded``."""
    if isinstance(n_per_group, bool) or not isinstance(n_per_group, int) or n_per_group < 0:
        raise ValueError(f'n_per_group must be a non-negative int, got {n_per_group!r}')
    seen = {tuple(map(int, row)) for row in excluded}
    rng = random.Random(seed)
    limit = max(n_per_group * 64, 1024)
    out = {}
    for name, draw in _DRAWERS:
        rows = []
        attempts = 0
        while len(rows) < n_per_group:
            if attempts >= limit:
                raise RuntimeError(
                    f'{name}: exhausted {limit} attempts ({len(rows)}/{n_per_group} collected)'
                )
            attempts += 1
            row = draw(rng)
            if row is None or row in seen:
                continue
            seen.add(row)
            rows.append(row)
        out[name] = rows
    return out
