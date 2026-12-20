"""Deterministic discrete evolutionary search and JSON checkpoints for LAB-02.

Decoupled from evaluation: callers score each population on one fixed signed integer
scale (higher is better) and pass scores to ``advance``. Randomness depends only on
``(seed, generation)`` via local SHA-256-seeded RNG streams, with no global RNG side
effects and verbatim JSON checkpoint resume.
"""
from __future__ import annotations

from hashlib import sha256
from random import Random

__all__ = ["start", "advance", "validate"]

_DIM, _LOW, _HIGH = 21, -3, 3
_MIN_SIZE, _MAX_SIZE = 8, 512
_NAMESPACE = "knight-search.evolution.v1"
_KEYS = frozenset(("seed", "size", "generation", "population", "best", "score"))
_EDITS = (1, 1, 2, 2, 3)
_STEPS = (-1, -1, 1, 1, -2, 2)


def _check_header(seed: object, size: object) -> None:
    if type(seed) is not int:
        raise ValueError("seed must be an int")
    if type(size) is not int or not (_MIN_SIZE <= size <= _MAX_SIZE):
        raise ValueError(f"size must be an int in [{_MIN_SIZE}, {_MAX_SIZE}]")


def _check_genome(genome: object, label: str) -> None:
    if type(genome) is not list or len(genome) != _DIM:
        raise ValueError(f"{label} must be a list of {_DIM} ints")
    if any(type(v) is not int or v < _LOW or v > _HIGH for v in genome):
        raise ValueError(f"{label} entries must be ints in [{_LOW}, {_HIGH}]")


def _rank_key(genome: list[int], score: int) -> tuple[int, int, list[int]]:
    return (-score, sum(abs(v) for v in genome), genome)


def _rng(seed: int, generation: int, stream: str) -> Random:
    return Random(sha256(f"{_NAMESPACE}|{seed}|{generation}|{stream}".encode("ascii")).digest())


def _random_genome(rng: Random) -> list[int]:
    return [rng.randint(_LOW, _HIGH) for _ in range(_DIM)]


def _sparse_genome(rng: Random) -> list[int]:
    genome = [0] * _DIM
    for idx in rng.sample(range(_DIM), rng.randint(1, 4)):
        genome[idx] = rng.choice((-2, -1, 1, 2))
    return genome


def _mutate(parent: list[int], rng: Random) -> list[int]:
    child = list(parent)
    for idx in rng.sample(range(_DIM), rng.choice(_EDITS)):
        v = child[idx]
        child[idx] = v + rng.choice([d for d in _STEPS if _LOW <= v + d <= _HIGH])
    return child


def _recombine(pa: list[int], pb: list[int], rng: Random) -> list[int]:
    child = [a if rng.getrandbits(1) else b for a, b in zip(pa, pb)]
    return _mutate(child, rng) if child == pa or child == pb or rng.getrandbits(1) else child


def _pick_parent(parents: list[list[int]], rng: Random) -> list[int]:
    return parents[min(rng.randrange(len(parents)), rng.randrange(len(parents)))]


def _draw_unique(propose, avoid: set[tuple[int, ...]], fallback: Random) -> list[int]:
    attempt = 0
    while True:
        cand = propose() if attempt < 32 else _random_genome(fallback)
        key = tuple(cand)
        if key not in avoid:
            avoid.add(key)
            return cand
        attempt += 1


def validate(state: dict) -> None:
    """Reject any malformed or inconsistent evolution state."""
    if type(state) is not dict or set(state) != _KEYS:
        raise ValueError("state must be a dict with exact evolution keys")
    seed, size, gen = state["seed"], state["size"], state["generation"]
    _check_header(seed, size)
    if type(gen) is not int or gen < 0:
        raise ValueError("generation must be a non-negative int")
    pop = state["population"]
    if type(pop) is not list or len(pop) != size:
        raise ValueError("population must be a list matching size")
    seen: set[tuple[int, ...]] = set()
    for genome in pop:
        _check_genome(genome, "population entry")
        key = tuple(genome)
        if key in seen:
            raise ValueError("population entries must be distinct")
        seen.add(key)
    best, score = state["best"], state["score"]
    if gen == 0:
        if best is not None or score is not None:
            raise ValueError("generation 0 must have best=None and score=None")
    else:
        if best is None or score is None or type(score) is not int:
            raise ValueError("generation > 0 must have best and integer score")
        _check_genome(best, "best")


def start(seed: int, size: int) -> dict:
    """Return a deterministic generation-0 JSON-native state with the zero-delta prior."""
    _check_header(seed, size)
    rng = _rng(seed, 0, "init")
    zero = [0] * _DIM
    population, seen = [zero], {tuple(zero)}
    sparse = (size - 1) // 2
    for idx in range(size - 1):
        propose = (lambda: _sparse_genome(rng)) if idx < sparse else (lambda: _random_genome(rng))
        population.append(_draw_unique(propose, seen, rng))
    return dict(seed=seed, size=size, generation=0, population=population, best=None, score=None)


def advance(state: dict, scores: list[int]) -> dict:
    """Advance one generation without mutating inputs, returning a new JSON-native state."""
    validate(state)
    size = state["size"]
    if type(scores) not in (list, tuple) or len(scores) != size or any(type(s) is not int for s in scores):
        raise ValueError("scores must be an int sequence matching population size")

    ranked = sorted(zip(state["population"], scores), key=lambda item: _rank_key(item[0], item[1]))
    best_genome, best_score = ranked[0]
    if state["best"] is not None and _rank_key(state["best"], state["score"]) < _rank_key(best_genome, best_score):
        best_genome, best_score = state["best"], state["score"]

    ordered = [best_genome, *(cand for cand, _ in ranked)]
    pool = [list(k) for k in dict.fromkeys(map(tuple, ordered))]
    n_elites, n_fresh = max(2, size // 8), max(1, size // 10)
    parents = pool[: max(n_elites, min(len(pool), max(4, size // 4)))]
    next_pop = [list(g) for g in pool[:n_elites]]
    avoid = {tuple(g) for g in next_pop} | {tuple(g) for g in state["population"]}

    seed, gen = state["seed"], state["generation"]
    off_rng, fresh_rng = _rng(seed, gen, "offspring"), _rng(seed, gen, "fresh")

    def make_offspring(slot: int) -> list[int]:
        if slot == 0:
            return _mutate(parents[0], off_rng)
        if slot % 2 == 0:
            return _mutate(_pick_parent(parents, off_rng), off_rng)
        pa, pb = _pick_parent(parents, off_rng), _pick_parent(parents, off_rng)
        if pb is pa:
            pb = off_rng.choice([p for p in parents if p is not pa])
        return _recombine(pa, pb, off_rng)

    for slot in range(size - n_elites - n_fresh):
        next_pop.append(_draw_unique(lambda s=slot: make_offspring(s), avoid, off_rng))
    for _ in range(n_fresh):
        next_pop.append(_draw_unique(lambda: _random_genome(fresh_rng), avoid, fresh_rng))

    return dict(
        seed=seed, size=size, generation=gen + 1,
        population=next_pop, best=list(best_genome), score=best_score,
    )
