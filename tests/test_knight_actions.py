"""Unit tests for pure-integer knight search indexing and 3-step leaf aggregation.

All observations are synthetic legal feature dicts validated by search_policy.build
with rule priors (manual, blind, withdraw) and bundle=None. Never reads sealed
weights, real experiment data, training examples, or holdout layouts.
"""
from __future__ import annotations

from random import Random
import time
import unittest

from training.knight_search import actions as ka
from training.tactical_clone import frozen_policy as fp, search_policy as sp

PLAN = fp.study()
FAR = fp.FAR


def observation(riders=2, workers=0, spears=0, pikes=0, tc=FAR, hp=100.0, loss=0,
                worker_range=12, spear_range=30, worker_hp=25):
    return dict(
        riders=riders, workers=workers, spears=spears, pikes=pikes,
        spears_per_rider=round(spears / max(1, riders), 4),
        worker_range=worker_range if workers and riders else FAR,
        worker_hp=worker_hp if workers else 0,
        spear_range=spear_range if spears and riders else FAR,
        tc_range=tc if riders else FAR,
        mean_hp=hp if riders else 0,
        recent_loss=loss,
    )


def obs_for_mask(mask):
    """Build a legal observation hitting exactly the 7-bit bucket mask (0..127)."""
    outnumbered = bool(mask & 1)
    spears_close = bool(mask & 2)
    pikes_seen = bool(mask & 4)
    tc_danger = bool(mask & 8)
    bleeding = bool(mask & 16)
    wounded = bool(mask & 32)
    workers_seen = bool(mask & 64)
    has_spears = outnumbered or spears_close or pikes_seen
    riders = 2
    spears = 2 if outnumbered else (1 if has_spears else 0)
    pikes = 1 if pikes_seen else 0
    spear_range = 16 if spears_close else (17 if has_spears else FAR)
    return observation(
        riders=riders,
        workers=1 if workers_seen else 0,
        spears=spears,
        pikes=pikes,
        tc=40 if tc_danger else FAR,
        hp=50.0 if wounded else 50.5,
        loss=1 if bleeding else 0,
        worker_range=12,
        spear_range=spear_range,
        worker_hp=25,
    )


def random_observation(rng, riders=None):
    riders = rng.randint(1, 4) if riders is None else riders
    spears = rng.choice([0, 0, 1, riders, 2 * riders])
    return observation(
        riders=riders,
        workers=rng.randint(0, 2),
        spears=spears,
        pikes=rng.randint(0, spears),
        tc=rng.choice([FAR, 40, 41, rng.randint(0, 120)]),
        hp=rng.choice([100.0, 50.5, 50.0, 25.0, 4.0]),
        loss=rng.choice([0, 0, 1, rng.randint(2, 60)]),
        worker_range=rng.randint(0, 300),
        spear_range=rng.choice([4, 16, 17, rng.randint(0, 300)]),
        worker_hp=rng.choice([25, 5]),
    )


def config_from_genes(prior, genes):
    cfg = sp.default(prior)
    cfg["deltas"] = [list(genes[i:i + 3]) for i in range(0, 21, 3)]
    return cfg


def reference_table(genes):
    """Independent pure-integer restatement of table(genes) and tie rules."""
    out = []
    tie_idx = tuple(fp.ACTIONS.index(a) for a in sp.TIE)
    for prior_idx in range(3):
        for mask in range(128):
            totals = [sp.BASE if a == prior_idx else 0 for a in range(3)]
            for b in range(7):
                if (mask >> b) & 1:
                    for a in range(3):
                        totals[a] += genes[3 * b + a]
            top = max(totals)
            order = (prior_idx, *(a for a in tie_idx if a != prior_idx))
            out.append(next(a for a in order if totals[a] == top))
    out.append(0)
    return out


class ConstantsAndEncode(unittest.TestCase):
    def test_reuses_search_and_frozen_constants(self):
        self.assertEqual(ka.ACTIONS, fp.ACTIONS)
        self.assertEqual(ka.ACTIONS, ("front", "raid", "withdraw"))
        self.assertEqual(ka.BASE, sp.BASE)
        self.assertEqual(ka.BASE, 4)
        self.assertEqual(ka.LIMIT, sp.LIMIT)
        self.assertEqual(ka.LIMIT, 3)
        self.assertEqual(ka.BUCKETS, sp.BUCKETS)
        self.assertEqual(ka.TIE, sp.TIE)
        self.assertEqual((ka.SENTINEL, ka.TABLE_SIZE, ka.GENES, ka.NODES, ka.LEAVES),
                         (384, 385, 21, 13, 27))

    def test_encode_all_128_masks_and_rule_priors(self):
        for prior in fp.RULES:
            choose = sp.build(PLAN, None, sp.default(prior))
            for mask in range(128):
                x = obs_for_mask(mask)
                expected_action = choose(x)
                expected_code = 128 * fp.ACTIONS.index(expected_action) + mask
                self.assertEqual(ka.encode(x, choose), expected_code)
                rev = dict(reversed(list(x.items())))
                self.assertEqual(ka.encode(rev, choose), expected_code)

    def test_encode_single_bucket_bits_and_boundaries(self):
        blind = sp.build(PLAN, None, sp.default("blind"))
        withdraw = sp.build(PLAN, None, sp.default("withdraw"))
        self.assertEqual(ka.encode(obs_for_mask(0), blind), 0)
        self.assertEqual(ka.encode(obs_for_mask(0), withdraw), 256)
        for bit in range(7):
            x = obs_for_mask(1 << bit)
            self.assertEqual(ka.encode(x, blind), 1 << bit)
            self.assertEqual(ka.encode(x, withdraw), 256 + (1 << bit))
        self.assertEqual(ka.encode(obs_for_mask(127), blind), 127)
        self.assertEqual(ka.encode(obs_for_mask(127), withdraw), 383)
        # Manual chooses raid when workers are seen and no spears/tc threat.
        manual = sp.build(PLAN, None, sp.default("manual"))
        x_raid = obs_for_mask(1 << 6)  # workers_seen only
        self.assertEqual(manual(x_raid), "raid")
        self.assertEqual(ka.encode(x_raid, manual), 128 + 64)
        # Exact bucket boundary edges (tc_range 40 vs 41, spear_range 16 vs 17, hp 50 vs 50.1).
        self.assertEqual(ka.encode(observation(tc=40), blind), 1 << 3)
        self.assertEqual(ka.encode(observation(tc=41), blind), 0)
        self.assertEqual(ka.encode(observation(riders=2, spears=1, spear_range=16), blind), 1 << 1)
        self.assertEqual(ka.encode(observation(riders=2, spears=1, spear_range=17), blind), 0)
        self.assertEqual(ka.encode(observation(hp=50.0), blind), 1 << 5)
        self.assertEqual(ka.encode(observation(hp=50.1), blind), 0)

    def test_encode_sentinel_and_single_call(self):
        for prior in fp.RULES:
            base = sp.build(PLAN, None, sp.default(prior))
            calls = []

            def counted(x, fn=base, log=calls):
                log.append(x)
                return fn(x)

            self.assertEqual(ka.encode(None, counted), 384)
            self.assertEqual(len(calls), 0)

            no_riders = observation(riders=0, workers=1, spears=2, pikes=1)
            self.assertEqual(ka.encode(no_riders, counted), 384)
            self.assertEqual(len(calls), 1)

            live = obs_for_mask(0b1010101)
            code = ka.encode(live, counted)
            self.assertEqual(len(calls), 2)
            self.assertEqual(code, 128 * fp.ACTIONS.index(base(live)) + 0b1010101)


class TableAndPolicyEquivalence(unittest.TestCase):
    def test_zero_genes_preserve_prior_and_sentinel(self):
        lut = ka.table([0] * 21)
        self.assertEqual(len(lut), 385)
        self.assertEqual(lut[:128], [0] * 128)
        self.assertEqual(lut[128:256], [1] * 128)
        self.assertEqual(lut[256:384], [2] * 128)
        self.assertEqual(lut[384], 0)
        self.assertEqual(ka.table(tuple([0] * 21)), lut)
        # Returned lists must not alias.
        lut[0] = 2
        self.assertEqual(ka.table([0] * 21)[0], 0)

    def test_tie_breaking_all_patterns_and_search_policy_agreement(self):
        # Bucket 0 (outnumbered) and bucket 2 (pikes_seen) hit; mask = 1 | 4 = 5.
        # Construct ties where two or three actions share the top score.
        # 1) Prior = front (blind): BASE=4 on front.
        #    outnumbered=(-2,0,0), pikes_seen=(-2,0,0) -> front=0, raid=0, withdraw=0 (3-way tie -> prior front)
        #    add workers_seen=(0,1,1) -> front=0, raid=1, withdraw=1 (non-prior tie -> withdraw beats raid)
        #    add workers_seen=(0,2,1) -> raid=2 wins
        x_blind = obs_for_mask(0b1000101)  # outnumbered, pikes_seen, workers_seen
        blind0 = sp.build(PLAN, None, sp.default("blind"))
        code_blind = ka.encode(x_blind, blind0)
        self.assertEqual(code_blind, 0 * 128 + 0b1000101)

        tie_cases = [
            ((0, 0, 0), "front"),     # 3-way tie at 0 -> prior front
            ((0, 1, 1), "withdraw"),  # raid==withdraw==1 > front=0 -> withdraw beats raid
            ((0, 2, 1), "raid"),      # raid=2 > withdraw=1 > front=0
            ((1, 1, 0), "front"),     # prior==raid==1 > withdraw=0 -> prior front
            ((1, 0, 1), "front"),     # prior==withdraw==1 > raid=0 -> prior front
        ]
        for w_row, expect in tie_cases:
            genes = [-2, 0, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, *w_row]
            lut = ka.table(genes)
            cfg = config_from_genes("blind", genes)
            self.assertEqual(fp.ACTIONS[lut[code_blind]], expect)
            self.assertEqual(sp.build(PLAN, None, cfg)(x_blind), expect)

        # 2) Prior = raid (manual on workers_seen + bleeding + wounded, no spears/tc).
        #    mask = 16 | 32 | 64 = 112. Sink raid by -4 via bleeding & wounded.
        x_raid = obs_for_mask(0b1110000)
        manual0 = sp.build(PLAN, None, sp.default("manual"))
        self.assertEqual(manual0(x_raid), "raid")
        code_raid = ka.encode(x_raid, manual0)
        self.assertEqual(code_raid, 128 + 0b1110000)
        raid_cases = [
            ((0, 0, 0), "raid"),      # 3-way tie at 0 -> prior raid
            ((1, 0, 1), "withdraw"),  # front==withdraw==1 > raid=0 -> withdraw beats front
            ((2, 0, 1), "front"),     # front=2 wins
            ((1, 1, 0), "raid"),      # prior==front==1 > withdraw=0 -> prior raid
            ((0, 1, 1), "raid"),      # prior==withdraw==1 > front=0 -> prior raid
        ]
        for w_row, expect in raid_cases:
            genes = [0] * 12 + [0, -2, 0, 0, -2, 0, *w_row]
            lut = ka.table(genes)
            cfg = config_from_genes("manual", genes)
            self.assertEqual(fp.ACTIONS[lut[code_raid]], expect)
            self.assertEqual(sp.build(PLAN, None, cfg)(x_raid), expect)

        # 3) Prior = withdraw: sink withdraw by -4 via outnumbered & pikes_seen,
        #    tie front==raid > withdraw -> TIE order gives front over raid.
        withdraw0 = sp.build(PLAN, None, sp.default("withdraw"))
        code_w = ka.encode(x_blind, withdraw0)
        self.assertEqual(code_w, 256 + 0b1000101)
        w_cases = [
            ((0, 0, 0), "withdraw"),  # 3-way tie -> prior withdraw
            ((1, 1, 0), "front"),     # front==raid==1 > withdraw=0 -> front beats raid
            ((1, 2, 0), "raid"),      # raid=2 wins
            ((1, 0, 1), "withdraw"),  # prior==front==1 -> prior withdraw
            ((0, 1, 1), "withdraw"),  # prior==raid==1 -> prior withdraw
        ]
        for w_row, expect in w_cases:
            genes = [0, 0, -2, 0, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, *w_row]
            lut = ka.table(genes)
            cfg = config_from_genes("withdraw", genes)
            self.assertEqual(fp.ACTIONS[lut[code_w]], expect)
            self.assertEqual(sp.build(PLAN, None, cfg)(x_blind), expect)

    def test_table_matches_reference_and_search_policy_across_seeds(self):
        priors = {p: sp.build(PLAN, None, sp.default(p)) for p in fp.RULES}
        all_masks = [obs_for_mask(m) for m in range(128)]
        extremes = [
            [0] * 21,
            [3] * 21,
            [-3] * 21,
            [3, -3, 0] * 7,
            [-3, 3, 3] * 7,
            [-3, 0, 3] * 7,
        ]
        for genes in extremes:
            lut = ka.table(genes)
            self.assertEqual(lut, reference_table(genes))
            self.assertEqual(lut[384], 0)
            self.assertTrue(all(type(c) is int and 0 <= c <= 2 for c in lut))

        for seed in range(8):
            rng = Random(seed)
            genes = [rng.randint(-3, 3) for _ in range(21)]
            lut = ka.table(genes)
            self.assertEqual(lut, reference_table(genes))
            self.assertEqual(lut[384], 0)
            for name, zero_choose in priors.items():
                live_choose = sp.build(PLAN, None, config_from_genes(name, genes))
                for x in all_masks:
                    code = ka.encode(x, zero_choose)
                    self.assertEqual(fp.ACTIONS[lut[code]], live_choose(x))
                for _ in range(40):
                    x = random_observation(rng)
                    code = ka.encode(x, zero_choose)
                    self.assertEqual(fp.ACTIONS[lut[code]], live_choose(x))
                no_riders = observation(riders=0, spears=1)
                self.assertEqual(ka.encode(no_riders, zero_choose), 384)
                self.assertIsNone(live_choose(no_riders))


class LeafAndScores(unittest.TestCase):
    def test_leaf_all_27_paths_and_unvisited_independence(self):
        lut = ka.table([0] * 21)  # code 0->0, 128->1, 256->2, 384->0
        code_for = (0, 128, 256)
        for a0 in range(3):
            for a1 in range(3):
                for a2 in range(3):
                    # Fill unvisited slots with varied legal codes including sentinel.
                    nodes = [384 if k % 2 else 256 for k in range(13)]
                    n1 = 1 + a0
                    n2 = 3 * n1 + 1 + a1
                    nodes[0] = code_for[a0]
                    nodes[n1] = code_for[a1]
                    nodes[n2] = code_for[a2]
                    expect = 9 * a0 + 3 * a1 + a2
                    self.assertEqual(ka.leaf(nodes, lut), expect)
                    self.assertEqual(ka.leaf(tuple(nodes), tuple(lut)), expect)

    def test_leaf_sentinel_and_end_to_end_3_step_search_policy(self):
        genes = [2, -3, 3, -1, 2, 0, 0, -2, 3, -2, 1, 2, 3, -1, 0, -3, 3, 1, 1, 2, -2]
        lut = ka.table(genes)
        # All-sentinel tree reaches leaf 0.
        self.assertEqual(ka.leaf([384] * 13, lut), 0)
        # Mid-tree sentinel takes action 0.
        nodes = [0] * 13
        nodes[0] = 256  # action at code 256 (mask 0, prior withdraw -> 2)
        nodes[3] = 384  # sentinel -> 0 -> next node 3*3+1+0 = 10
        nodes[10] = 128  # mask 0, prior raid -> 1
        self.assertEqual(ka.leaf(nodes, lut), 9 * 2 + 3 * 0 + 1)

        # Build a 13-node observation tree with None/no-riders terminals and match sp.build.
        rng = Random(42)
        for prior in fp.RULES:
            zero_choose = sp.build(PLAN, None, sp.default(prior))
            live_choose = sp.build(PLAN, None, config_from_genes(prior, genes))
            obs_tree = [
                None if i in (2, 7) else (
                    observation(riders=0) if i == 11 else random_observation(rng)
                )
                for i in range(13)
            ]
            encoded_tree = [ka.encode(x, zero_choose) for x in obs_tree]
            idx = 0
            for _ in range(3):
                obs = obs_tree[idx]
                act = None if obs is None else live_choose(obs)
                step = 0 if act is None else fp.ACTIONS.index(act)
                idx = 3 * idx + 1 + step
            self.assertEqual(ka.leaf(encoded_tree, lut), idx - 13)

    def test_scores_signed_exact_duplicates_empty_and_permutation(self):
        # Empty cases / empty population combinations.
        self.assertEqual(ka.scores([], []), [])
        self.assertEqual(ka.scores([], [[0] * 21, [1] * 21]), [0, 0])
        one_case = ([384] * 13, [5] + [0] * 26)
        self.assertEqual(ka.scores([one_case], []), [])

        # Negative, zero-sum, and >64-bit exact integer utilities (no float drift).
        big = 10 ** 22 + 7
        cases = [
            ([384] * 13, [-big] + [0] * 26),
            ([384] * 13, [big - 123] + [0] * 26),
            ([0] * 13, [-10] * 27),
        ]
        pop = [[0] * 21, tuple([0] * 21), [-3] * 21]
        res = ka.scores(cases, pop)
        self.assertEqual(res, [-133, -133, -133])
        self.assertTrue(all(type(v) is int for v in res))

        # Multi-seed exact agreement with leaf + table, plus duplicate cache & permutations.
        for seed in range(6):
            rng = Random(100 + seed)
            n_cases = rng.randint(1, 25)
            rand_cases = [
                (
                    [rng.randint(0, 384) for _ in range(13)],
                    [rng.randint(-1000, 1000) for _ in range(27)],
                )
                for _ in range(n_cases)
            ]
            base_pop = [[rng.randint(-3, 3) for _ in range(21)] for _ in range(12)]
            # Include list and tuple duplicates to exercise caching.
            pop = base_pop + [tuple(base_pop[0]), list(base_pop[-1])]
            got = ka.scores(rand_cases, pop)
            expect = [
                sum(util[ka.leaf(nodes, ka.table(g))] for nodes, util in rand_cases)
                for g in pop
            ]
            self.assertEqual(got, expect)
            self.assertTrue(all(type(v) is int for v in got))
            # Permuting cases leaves sums identical; negating utilities negates sums.
            perm = list(rand_cases)
            rng.shuffle(perm)
            self.assertEqual(ka.scores(perm, pop), got)
            neg = [(nodes, [-u for u in util]) for nodes, util in rand_cases]
            self.assertEqual(ka.scores(neg, pop), [-v for v in got])

    def test_scores_end_to_end_against_search_policy_trees(self):
        rng = Random(2026)
        pop = [[rng.randint(-3, 3) for _ in range(21)] for _ in range(6)]
        for prior in fp.RULES:
            zero_choose = sp.build(PLAN, None, sp.default(prior))
            obs_cases = []
            encoded_cases = []
            for _ in range(8):
                obs_tree = [
                    None if i == 5 else (
                        observation(riders=0) if i == 9 else random_observation(rng)
                    )
                    for i in range(13)
                ]
                util = [rng.randint(-200, 200) for _ in range(27)]
                obs_cases.append((obs_tree, util))
                encoded_cases.append(([ka.encode(x, zero_choose) for x in obs_tree], util))
            got = ka.scores(encoded_cases, pop)
            expect = []
            for genes in pop:
                live = sp.build(PLAN, None, config_from_genes(prior, genes))
                total = 0
                for obs_tree, util in obs_cases:
                    idx = 0
                    for _ in range(3):
                        obs = obs_tree[idx]
                        act = None if obs is None else live(obs)
                        step = 0 if act is None else fp.ACTIONS.index(act)
                        idx = 3 * idx + 1 + step
                    total += util[idx - 13]
                expect.append(total)
            self.assertEqual(got, expect)

    def test_scores_throughput_is_fast(self):
        rng = Random(999)
        cases = [
            ([rng.randint(0, 384) for _ in range(13)],
             [rng.randint(-50, 50) for _ in range(27)])
            for _ in range(100)
        ]
        pop = [[rng.randint(-3, 3) for _ in range(21)] for _ in range(100)]
        t0 = time.perf_counter()
        res = ka.scores(cases, pop)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 100)
        self.assertLess(elapsed, 0.5)


class StrictValidation(unittest.TestCase):
    def test_encode_rejects_bad_choose_and_bad_observations(self):
        good = obs_for_mask(0)
        for bad_choose in (None, 0, "manual", [], {}):
            with self.assertRaises(ValueError):
                ka.encode(good, bad_choose)
            with self.assertRaises(ValueError):
                ka.encode(None, bad_choose)

        # Non-zero delta search_policy must be rejected (even for x=None).
        nonzero = sp.build(PLAN, None, config_from_genes("blind", [1] + [0] * 20))
        with self.assertRaises(ValueError):
            ka.encode(good, nonzero)
        with self.assertRaises(ValueError):
            ka.encode(None, nonzero)

        # Tampered config on a callable is rejected.
        for bad_cfg in ("cfg", {}, dict(deltas=[[0, 0, 0]] * 6),
                        dict(deltas=[[False, 0, 0]] + [[0, 0, 0]] * 6)):
            def fn(x):
                return "front"
            fn.config = bad_cfg
            with self.assertRaises(ValueError):
                ka.encode(good, fn)

        # Bad return value from choose.
        for bad_ret in ("FRONT", "attack", 0, True, [], {}):
            with self.assertRaises(ValueError):
                ka.encode(good, lambda x, r=bad_ret: r)

        # Bad observation types, missing keys, non-finite/negative/bool bucket values,
        # and full-vector inconsistencies caught by search_policy.build.
        blind = sp.build(PLAN, None, sp.default("blind"))
        bad_xs = [
            "obs", 123, [0], (),
            {k: v for k, v in good.items() if k != "workers"},
            dict(good, workers=True),
            dict(good, pikes=False),
            dict(good, mean_hp=float("nan")),
            dict(good, spears_per_rider=float("inf")),
            dict(good, recent_loss=-1),
            dict(good, tc_range=-0.5),
            dict(good, spear_range="16"),
            dict(good, workers=None),
            dict(good, seed=1),
            dict(good, pikes=3),
            dict(observation(riders=0), mean_hp=10.0),
        ]
        for bad_x in bad_xs:
            with self.subTest(bad_x=bad_x), self.assertRaises(ValueError):
                ka.encode(bad_x, blind)

    def test_table_rejects_bad_genes(self):
        bad_genes = [
            None, "0" * 21, {i: 0 for i in range(21)}, (0 for _ in range(21)),
            [], [0] * 20, [0] * 22,
            [True] + [0] * 20,
            [False] + [0] * 20,
            [0.0] + [0] * 20,
            [float("nan")] + [0] * 20,
            [float("inf")] + [0] * 20,
            ["0"] + [0] * 20,
            [None] + [0] * 20,
            [4] + [0] * 20,
            [-4] + [0] * 20,
            [0] * 20 + [10],
        ]
        for g in bad_genes:
            with self.subTest(genes=g), self.assertRaises(ValueError):
                ka.table(g)

    def test_leaf_rejects_bad_nodes_and_lut(self):
        good_nodes = [0] * 13
        good_lut = ka.table([0] * 21)
        for bad_nodes in (
            None, "0" * 13, (0 for _ in range(13)),
            [0] * 12, [0] * 14,
            [-1] + [0] * 12, [385] + [0] * 12,
            [True] + [0] * 12, [0.0] + [0] * 12, [None] + [0] * 12,
        ):
            with self.subTest(nodes=bad_nodes), self.assertRaises(ValueError):
                ka.leaf(bad_nodes, good_lut)

        bad_sentinel = list(good_lut)
        bad_sentinel[384] = 1
        bad_sentinel2 = list(good_lut)
        bad_sentinel2[384] = 2
        for bad_lut in (
            None, "0" * 385, (0 for _ in range(385)),
            [0] * 384, [0] * 386,
            [-1] + [0] * 384, [3] + [0] * 384,
            [True] + [0] * 384, [0.0] + [0] * 384, [None] + [0] * 384,
            bad_sentinel, bad_sentinel2,
        ):
            with self.subTest(lut_len=len(bad_lut) if isinstance(bad_lut, list) else type(bad_lut)), \
                 self.assertRaises(ValueError):
                ka.leaf(good_nodes, bad_lut)

    def test_scores_rejects_bad_cases_and_population(self):
        good_nodes = [0] * 13
        good_util = [0] * 27
        good_case = (good_nodes, good_util)
        good_genes = [0] * 21

        for bad_cases in (None, "cases", {}, (good_case for _ in range(1))):
            with self.assertRaises(ValueError):
                ka.scores(bad_cases, [good_genes])
        for bad_pop in (None, "pop", {}, (good_genes for _ in range(1))):
            with self.assertRaises(ValueError):
                ka.scores([good_case], bad_pop)

        bad_case_items = [
            None, good_nodes, (good_nodes,), (good_nodes, good_util, 0),
            ([0] * 12, good_util),
            ([385] + [0] * 12, good_util),
            ([True] + [0] * 12, good_util),
            (good_nodes, [0] * 26),
            (good_nodes, [0] * 28),
            (good_nodes, "0" * 27),
            (good_nodes, [True] + [0] * 26),
            (good_nodes, [0.0] + [0] * 26),
            (good_nodes, [None] + [0] * 26),
            (good_nodes, ["1"] + [0] * 26),
        ]
        for item in bad_case_items:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    ka.scores([item], [good_genes])
                with self.assertRaises(ValueError):
                    ka.scores([item], [])

        # Bad population must be rejected even when cases is empty.
        for bad_g in ([0] * 20, [4] + [0] * 20, [True] + [0] * 20, [0.0] + [0] * 20):
            with self.subTest(bad_g=bad_g):
                with self.assertRaises(ValueError):
                    ka.scores([good_case], [bad_g])
                with self.assertRaises(ValueError):
                    ka.scores([], [bad_g])


if __name__ == "__main__":
    unittest.main()
