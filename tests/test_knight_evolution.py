"""Offline unit tests for LAB-02 discrete evolutionary search and checkpoints."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

from training.knight_search import evolution as evo

ZERO = [0] * 21


def _l1_target(genome: list[int], target: list[int]) -> int:
    return -sum(abs(a - b) for a, b in zip(genome, target))


def _custom_population(prefix: list[list[int]], size: int = 8) -> list[list[int]]:
    pop = [list(g) for g in prefix]
    seen = {tuple(g) for g in pop}
    idx = 0
    while len(pop) < size:
        cand = [0] * 21
        cand[idx % 21] = (idx // 21) % 3 + 1
        cand[(idx + 7) % 21] = -((idx // 7) % 3 + 1)
        idx += 1
        if tuple(cand) not in seen:
            seen.add(tuple(cand))
            pop.append(cand)
    return pop


class TestEvolutionContract(unittest.TestCase):
    def test_public_api_and_namespace_package(self):
        self.assertEqual(evo.__all__, ["start", "advance", "validate"])
        for name in evo.__all__:
            self.assertTrue(callable(getattr(evo, name)))
        init_path = Path(evo.__file__).with_name("__init__.py")
        self.assertFalse(init_path.exists())

    def test_start_schema_bounds_and_zero_prior(self):
        for seed in (-7, 0, 1, 2026):
            for size in (8, 9, 16, 32, 64, 512):
                state = evo.start(seed, size)
                evo.validate(state)
                self.assertEqual(
                    set(state),
                    {"seed", "size", "generation", "population", "best", "score"},
                )
                self.assertEqual(state["seed"], seed)
                self.assertEqual(state["size"], size)
                self.assertEqual(state["generation"], 0)
                self.assertIsNone(state["best"])
                self.assertIsNone(state["score"])
                pop = state["population"]
                self.assertEqual(len(pop), size)
                self.assertIn(ZERO, pop)
                self.assertEqual(len({tuple(g) for g in pop}), size)
                for genome in pop:
                    self.assertIs(type(genome), list)
                    self.assertEqual(len(genome), 21)
                    self.assertTrue(all(type(v) is int and -3 <= v <= 3 for v in genome))
                self.assertEqual(json.loads(json.dumps(state)), state)

    def test_determinism_seed_generation_and_no_global_rng_side_effects(self):
        random.seed(123456)
        before = random.getstate()
        s1 = evo.start(42, 16)
        evo.validate(s1)
        scores = [-sum(abs(v) for v in g) for g in s1["population"]]
        n1 = evo.advance(s1, scores)
        self.assertEqual(random.getstate(), before)

        # Mutating global RNG must not affect start or advance.
        random.seed(999999)
        _ = [random.random() for _ in range(50)]
        after_scramble = random.getstate()
        s2 = evo.start(42, 16)
        n2 = evo.advance(s2, scores)
        self.assertEqual(random.getstate(), after_scramble)
        self.assertEqual(s1, s2)
        self.assertEqual(n1, n2)
        self.assertEqual(json.dumps(n1), json.dumps(n2))

        # Different seeds produce distinct initial populations and next states.
        s_other = evo.start(43, 16)
        self.assertNotEqual(s1["population"], s_other["population"])

        # Changing generation or seed with identical population & scores changes random draws.
        g_shift = deepcopy(n1)
        g_shift["generation"] = 5
        next_a = evo.advance(n1, scores)
        next_b = evo.advance(g_shift, scores)
        self.assertEqual(next_a["population"][:2], next_b["population"][:2])
        self.assertNotEqual(next_a["population"][2:], next_b["population"][2:])

        seed_shift = deepcopy(n1)
        seed_shift["seed"] = 99
        next_c = evo.advance(seed_shift, scores)
        self.assertEqual(next_a["population"][:2], next_c["population"][:2])
        self.assertNotEqual(next_a["population"][2:], next_c["population"][2:])

    def test_fresh_samples_independent_of_scores(self):
        state = evo.start(11, 32)
        scores_a = list(range(32))
        scores_b = list(reversed(range(32)))
        next_a = evo.advance(state, scores_a)
        next_b = evo.advance(state, scores_b)
        n_fresh = max(1, 32 // 10)
        self.assertEqual(next_a["population"][-n_fresh:], next_b["population"][-n_fresh:])
        self.assertNotEqual(next_a["population"][:-n_fresh], next_b["population"][:-n_fresh])

    def test_immutability_and_no_aliasing(self):
        state = evo.start(5, 12)
        snapshot = deepcopy(state)
        scores = [-i for i in range(12)]
        scores_copy = list(scores)

        nxt = evo.advance(state, scores)
        self.assertEqual(state, snapshot)
        self.assertEqual(scores, scores_copy)
        self.assertIsNot(nxt["best"], nxt["population"][0])

        nxt["population"][0][0] = 3 if nxt["population"][0][0] != 3 else -3
        nxt["best"][1] = 3 if nxt["best"][1] != 3 else -3
        self.assertEqual(state, snapshot)
        self.assertNotEqual(nxt["best"][0], nxt["population"][0][0])

        with self.assertRaises(ValueError):
            evo.advance(state, [1, 2])
        self.assertEqual(state, snapshot)


class TestRankingTiesAndScale(unittest.TestCase):
    def test_tie_break_score_then_l1_then_lex(self):
        # All-tied generation 0: zero-delta prior (L1 = 0) wins even with negative score.
        s0 = evo.start(3, 16)
        s1 = evo.advance(s0, [-50] * 16)
        self.assertEqual(s1["best"], ZERO)
        self.assertEqual(s1["score"], -50)

        # Equal score: smaller L1 beats larger L1 regardless of list position.
        hi_l1 = [1, 1] + [0] * 19
        lo_l1 = [0] * 20 + [1]
        pop = _custom_population([hi_l1, lo_l1], size=8)
        state = dict(seed=1, size=8, generation=0, population=pop, best=None, score=None)
        nxt = evo.advance(state, [7] * 8)
        self.assertEqual(nxt["best"], lo_l1)
        self.assertEqual(nxt["score"], 7)

        # Equal score and equal L1: lexicographically smaller wins.
        lex_a = [-1] + [0] * 20
        lex_b = [0] * 20 + [-1]
        lex_c = [0] * 20 + [1]
        lex_d = [1] + [0] * 20
        pop2 = _custom_population([lex_d, lex_c, lex_b, lex_a], size=8)
        state2 = dict(seed=1, size=8, generation=0, population=pop2, best=None, score=None)
        nxt2 = evo.advance(state2, [-9] * 8)
        self.assertEqual(nxt2["best"], lex_a)
        self.assertEqual(nxt2["score"], -9)

    def test_historical_best_cross_generation_rules(self):
        lex_a = [-1] + [0] * 20
        lex_b = [1] + [0] * 20
        big_l1 = [2, 1] + [0] * 19
        pop0 = _custom_population([big_l1], size=8)
        s0 = dict(seed=2, size=8, generation=0, population=pop0, best=None, score=None)
        s1 = evo.advance(s0, [-10] + [-100] * 7)
        self.assertEqual(s1["best"], big_l1)
        self.assertEqual(s1["score"], -10)

        # Worse generation (all lower negative scores): historical best is preserved.
        s2 = evo.advance(s1, [-20] * 8)
        self.assertEqual(s2["best"], big_l1)
        self.assertEqual(s2["score"], -10)
        self.assertEqual(s2["generation"], 2)

        # Same score (-10) with smaller L1 updates best.
        pop2 = _custom_population([lex_b], size=8)
        s2_custom = dict(s2, population=pop2)
        s3 = evo.advance(s2_custom, [-10] + [-50] * 7)
        self.assertEqual(s3["best"], lex_b)
        self.assertEqual(s3["score"], -10)

        # Same score (-10), same L1 (1), lexicographically smaller updates best.
        pop3 = _custom_population([lex_a], size=8)
        s3_custom = dict(s3, population=pop3)
        s4 = evo.advance(s3_custom, [-10] + [-50] * 7)
        self.assertEqual(s4["best"], lex_a)
        self.assertEqual(s4["score"], -10)

        # Zero score beats negative score and is not confused with None.
        s5 = evo.advance(s4, [0] + [-1] * 7)
        self.assertEqual(s5["score"], 0)
        self.assertIsNotNone(s5["best"])

    def test_input_permutation_invariance(self):
        s0 = evo.start(19, 16)
        target = [1, -2, 3, 0, -1, 2, -3] * 3
        scores = [_l1_target(g, target) for g in s0["population"]]
        order = list(reversed(range(16)))
        s0_perm = dict(s0, population=[list(s0["population"][i]) for i in order])
        scores_perm = [scores[i] for i in order]
        self.assertEqual(evo.advance(s0, scores), evo.advance(s0_perm, scores_perm))

    def test_fixed_scale_affine_invariance_and_no_batch_rescaling(self):
        target = [2, -1, 0, 3, -3, 1, -2] * 3
        raw = evo.start(7, 16)
        scaled = evo.start(7, 16)
        k, offset = 7, -1000
        for _ in range(8):
            raw_scores = [_l1_target(g, target) for g in raw["population"]]
            scaled_scores = [k * sc + offset for sc in raw_scores]
            raw = evo.advance(raw, raw_scores)
            scaled = evo.advance(scaled, scaled_scores)
            self.assertEqual(raw["population"], scaled["population"])
            self.assertEqual(raw["best"], scaled["best"])
            self.assertEqual(scaled["score"], k * raw["score"] + offset)

    def test_negative_result_retention_when_prior_is_optimal(self):
        # Any move away from zero-delta prior hurts; scores are strictly negative.
        state = evo.start(13, 16)
        for gen in range(1, 11):
            scores = [-5 - 10 * sum(abs(v) for v in g) for g in state["population"]]
            prev_pop = {tuple(g) for g in state["population"]}
            state = evo.advance(state, scores)
            evo.validate(state)
            self.assertEqual(state["generation"], gen)
            self.assertEqual(state["best"], ZERO)
            self.assertEqual(state["score"], -5)
            self.assertEqual(state["population"][0], ZERO)
            # Non-elites do not waste slots repeating previous generation candidates.
            n_elites = max(2, 16 // 8)
            for cand in state["population"][n_elites:]:
                self.assertNotIn(tuple(cand), prev_pop)


class TestVariationCheckpointsAndProgress(unittest.TestCase):
    def test_boundary_elites_and_recombination_produce_valid_unique_offspring(self):
        low_corner = [-3] * 21
        high_corner = [3] * 21
        pop = _custom_population([low_corner, high_corner], size=12)
        state = dict(seed=21, size=12, generation=0, population=pop, best=None, score=None)
        nxt = evo.advance(state, [100, 99] + [-10] * 10)
        evo.validate(nxt)
        self.assertEqual(nxt["population"][0], low_corner)
        self.assertEqual(nxt["population"][1], high_corner)
        self.assertEqual(len({tuple(g) for g in nxt["population"]}), 12)
        # Verify recombination mixes coordinates from both corners in at least one child.
        n_elites = max(2, 12 // 8)
        n_fresh = max(1, 12 // 10)
        offspring = nxt["population"][n_elites:-n_fresh]
        self.assertTrue(any((-3 in g and 3 in g) for g in offspring))

    def test_bounded_mutation_and_mirror_symmetry(self):
        # Slot 0 offspring is a bounded 1..3-coord mutation of the top elite with step in {1, 2}.
        for seed in (0, 3, 17, 42):
            for base in (ZERO, [-3] * 21, [3] * 21):
                pop = _custom_population([base], size=8)
                state = dict(seed=seed, size=8, generation=0, population=pop, best=None, score=None)
                nxt = evo.advance(state, [50] + [-10] * 7)
                evo.validate(nxt)
                mutant = nxt["population"][2]
                diffs = [abs(a - b) for a, b in zip(base, mutant) if a != b]
                self.assertTrue(1 <= len(diffs) <= 3)
                self.assertTrue(all(d in (1, 2) for d in diffs))

        # Mirror-opposite targets both improve across seeds, and mirror ties resolve lexicographically.
        t_pos = [3, -2, 1, 0, -3, 2, -1] * 3
        t_neg = [-v for v in t_pos]
        for target in (t_pos, t_neg):
            for seed in (2, 9, 25):
                state = evo.start(seed, 16)
                init_best = max(_l1_target(g, target) for g in state["population"])
                for _ in range(25):
                    state = evo.advance(state, [_l1_target(g, target) for g in state["population"]])
                self.assertGreater(state["score"], init_best)

        g_pos = [1, -2, 0] + [0] * 18
        g_neg = [-v for v in g_pos]
        pop_m = _custom_population([g_pos, g_neg], size=8)
        st_m = dict(seed=4, size=8, generation=0, population=pop_m, best=None, score=None)
        nxt_m = evo.advance(st_m, [-3, -3] + [-99] * 6)
        self.assertEqual(nxt_m["best"], g_neg)

    def test_historical_best_outside_population_and_worse_gen_checkpoint(self):
        s0 = evo.start(6, 8)
        s1 = evo.advance(s0, [100] + [0] * 7)
        # Valid gen>0 checkpoint whose historical best is absent from current population.
        alt_pop = _custom_population([[1] * 21, [-1] * 21], size=8)
        s1_alt = dict(s1, population=alt_pop)
        evo.validate(s1_alt)

        direct = evo.advance(s1_alt, [-25] * 8)
        resumed = evo.advance(json.loads(json.dumps(s1_alt)), [-25] * 8)
        evo.validate(direct)
        self.assertEqual(direct["best"], ZERO)
        self.assertEqual(direct["score"], 100)
        self.assertEqual(direct["population"][0], ZERO)
        self.assertEqual(json.dumps(resumed), json.dumps(direct))

    def test_json_checkpoint_resume_verbatim_equal(self):
        target = [-3, 2, -1, 0, 1, -2, 3] * 3
        for size in (8, 16, 64):
            direct = evo.start(101, size)
            stepped = json.loads(json.dumps(evo.start(101, size)))
            for gen in range(10):
                d_scores = [_l1_target(g, target) for g in direct["population"]]
                direct = evo.advance(direct, d_scores)

                s_scores = [_l1_target(g, target) for g in stepped["population"]]
                stepped = evo.advance(stepped, s_scores)
                blob = json.dumps(stepped)
                stepped = json.loads(blob)
                evo.validate(stepped)
                self.assertEqual(blob, json.dumps(direct))
                self.assertEqual(stepped, direct)
                if gen == 4:
                    # Also test mid-run branch from a single checkpoint reload.
                    mid = json.loads(json.dumps(direct))
                    self.assertEqual(mid, direct)

    def test_multiseed_synthetic_progress_and_plateau_handling(self):
        target = [3, -2, 1, 0, -3, 2, -1] * 3
        for seed in (0, 1, 7, 42, 99):
            state = evo.start(seed, 16)
            init_best = max(_l1_target(g, target) for g in state["population"])
            prev_score = None
            for _ in range(30):
                scores = [_l1_target(g, target) for g in state["population"]]
                state = evo.advance(state, scores)
                if prev_score is not None:
                    self.assertGreaterEqual(state["score"], prev_score)
                prev_score = state["score"]
            self.assertGreater(state["score"], init_best)

        # Massive ties on a sparse plateau still improve deterministically.
        def plateau_score(g: list[int]) -> int:
            return -100 + (20 if g[0] == 3 else 0) + (20 if g[10] == -3 else 0)

        p_state = evo.start(8, 16)
        for _ in range(20):
            p_state = evo.advance(p_state, [plateau_score(g) for g in p_state["population"]])
            evo.validate(p_state)
        self.assertGreaterEqual(p_state["score"], -80)

    def test_max_size_512_multigeneration_and_checkpoint(self):
        direct = evo.start(2026, 512)
        resumed = evo.start(2026, 512)
        for step in range(4):
            scores = [sum(g) - 2 * abs(g[0] - 3) for g in direct["population"]]
            direct = evo.advance(direct, scores)
            resumed = evo.advance(resumed, tuple(scores))
            if step == 1:
                resumed = json.loads(json.dumps(resumed))
                evo.validate(resumed)
        evo.validate(direct)
        self.assertEqual(json.dumps(resumed), json.dumps(direct))
        self.assertEqual(len({tuple(g) for g in direct["population"]}), 512)

    def test_hashseed_independence_and_large_signed_scores(self):
        code = (
            "import json; from training.knight_search import evolution as evo; "
            "s = evo.start(-123456789, 16); "
            "s = evo.advance(s, [-(10**18) + i * (10**15) for i in range(16)]); "
            "s = evo.advance(s, [(10**18) - i * (10**15) for i in range(16)]); "
            "print(json.dumps(s))"
        )
        root = str(Path(evo.__file__).resolve().parents[2])
        outputs = []
        for hseed in ("1", "987654321"):
            env = dict(os.environ, PYTHONHASHSEED=hseed)
            proc = subprocess.run(
                [sys.executable, "-S", "-B", "-c", code],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout.strip())
        self.assertEqual(outputs[0], outputs[1])
        parsed = json.loads(outputs[0])
        evo.validate(parsed)
        self.assertEqual(parsed["score"], 10**18)


class TestValidationRefusals(unittest.TestCase):
    def test_start_rejects_invalid_args(self):
        for bad_seed in (True, False, 1.0, "1", None, []):
            with self.assertRaises(ValueError):
                evo.start(bad_seed, 8)
        for bad_size in (7, 0, -8, 513, 1000, True, False, 8.0, "8", None):
            with self.assertRaises(ValueError):
                evo.start(0, bad_size)

    def test_validate_rejects_malformed_states(self):
        base0 = evo.start(0, 8)
        base1 = evo.advance(base0, list(range(8)))

        for bad in (None, [], "state", 42, ()):
            with self.assertRaises(ValueError):
                evo.validate(bad)

        for key in list(base0):
            missing = deepcopy(base0)
            del missing[key]
            with self.assertRaises(ValueError):
                evo.validate(missing)

        extra = deepcopy(base0)
        extra["extra"] = 1
        with self.assertRaises(ValueError):
            evo.validate(extra)

        mutations = [
            (base0, lambda s: s.__setitem__("seed", True)),
            (base0, lambda s: s.__setitem__("seed", 1.5)),
            (base0, lambda s: s.__setitem__("size", 7)),
            (base0, lambda s: s.__setitem__("size", 513)),
            (base0, lambda s: s.__setitem__("size", True)),
            (base0, lambda s: s.__setitem__("generation", -1)),
            (base0, lambda s: s.__setitem__("generation", False)),
            (base0, lambda s: s.__setitem__("population", tuple(s["population"]))),
            (base0, lambda s: s["population"].pop()),
            (base0, lambda s: s["population"].__setitem__(0, tuple(s["population"][0]))),
            (base0, lambda s: s["population"][0].pop()),
            (base0, lambda s: s["population"][0].append(0)),
            (base0, lambda s: s["population"][0].__setitem__(0, True)),
            (base0, lambda s: s["population"][0].__setitem__(0, 0.0)),
            (base0, lambda s: s["population"][0].__setitem__(0, 4)),
            (base0, lambda s: s["population"][0].__setitem__(0, -4)),
            (base0, lambda s: s["population"].__setitem__(1, list(s["population"][0]))),
            (base0, lambda s: s.__setitem__("best", list(ZERO))),
            (base0, lambda s: s.__setitem__("score", 0)),
            (base1, lambda s: s.__setitem__("best", None)),
            (base1, lambda s: s.__setitem__("score", None)),
            (base1, lambda s: s["best"].pop()),
            (base1, lambda s: s["best"].__setitem__(0, 4)),
            (base1, lambda s: s["best"].__setitem__(0, False)),
            (base1, lambda s: s.__setitem__("score", True)),
            (base1, lambda s: s.__setitem__("score", 1.0)),
            (base1, lambda s: s.__setitem__("score", "5")),
        ]
        for template, mutate in mutations:
            broken = deepcopy(template)
            mutate(broken)
            with self.assertRaises(ValueError):
                evo.validate(broken)

    def test_advance_rejects_invalid_scores(self):
        state = evo.start(0, 8)
        bad_scores = [
            None,
            "12345678",
            {i: i for i in range(8)},
            set(range(8)),
            (i for i in range(8)),
            [0] * 7,
            [0] * 9,
            [True] + [0] * 7,
            [0.0] + [0] * 7,
            [float("nan")] + [0] * 7,
            [float("inf")] + [0] * 7,
            ["1"] + [0] * 7,
            [None] + [0] * 7,
        ]
        for scores in bad_scores:
            with self.assertRaises(ValueError):
                evo.advance(state, scores)


if __name__ == "__main__":
    unittest.main()
