"""Offline stdlib-only tests for tools.learned_actor."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import learned_actor as la

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_DIGESTS = {
    'general': '617453c9a2248060f06d188f5e710fc37a6fa16c9395343417d7fae1ee746673',
    'crowd': '6347943066731766adeee80af89b7e7eb472e311832cb5a9b0a1cd07a8b7a3f3',
    'lines': '0487543b2b0ca9ea6fc54e9f5a059b089b7a44c04d5eed94c937ae6b162dbeb4',
}

CORE_ACTIONS = ('knight', 'pikeman', 'crossbowman', 'elite_skirmisher', 'wait')
LINES_ACTIONS = (
    'knight',
    'pikeman',
    'crossbowman',
    'elite_skirmisher',
    'spearman',
    'archer',
    'skirmisher',
    'wait',
)


def _zero_observed(actor: la.Actor) -> dict[str, int]:
    fields = dict.fromkeys(f.partition('>=')[0] for f in actor.features[1:])
    return {field: 0 for field in fields}


def _make_policy_bytes(spec: dict) -> tuple[bytes, str]:
    raw = json.dumps(spec).encode('utf-8')
    return raw, sha256(raw).hexdigest()


class LearnedActorReferenceTests(unittest.TestCase):
    def test_load_all_three_modes_metadata_and_immutability(self):
        expected_shapes = {
            'general': (44, CORE_ACTIONS, (970, 470, -451, -250, -1250), (154, -349, -406, 1875, -939)),
            'crowd': (44, CORE_ACTIONS, (1335, -100, -601, -120, -1234), (299, -1992, -756, 2819, -1332)),
            'lines': (
                75,
                LINES_ACTIONS,
                (1045, 253, -240, -297, -240, -1258, -756, -1697),
                (257, 12, 277, -821, 187, -175, 176, -446),
            ),
        }
        for mode, (rows, actions, first_row, last_row) in expected_shapes.items():
            with self.subTest(mode=mode):
                actor = la.load_actor(mode)
                self.assertTrue(is_dataclass(actor))
                self.assertEqual(actor.mode, mode)
                self.assertIs(type(actor.mode), str)
                self.assertEqual(actor.sha256, EXPECTED_DIGESTS[mode])
                self.assertIs(type(actor.sha256), str)
                self.assertEqual(actor.scale, 1024)
                self.assertIs(type(actor.scale), int)
                self.assertIs(type(actor.features), tuple)
                self.assertEqual(len(actor.features), rows)
                self.assertEqual(actor.features[0], 'bias')
                self.assertTrue(all(type(f) is str for f in actor.features))
                self.assertIs(type(actor.actions), tuple)
                self.assertEqual(actor.actions, actions)
                self.assertTrue(all(type(a) is str for a in actor.actions))
                self.assertIs(type(actor.weights), tuple)
                self.assertEqual(len(actor.weights), rows)
                for row in actor.weights:
                    self.assertIs(type(row), tuple)
                    self.assertEqual(len(row), len(actions))
                    self.assertTrue(all(type(v) is int for v in row))
                self.assertEqual(actor.weights[0], first_row)
                self.assertEqual(actor.weights[-1], last_row)
                # Frozen and hashable.
                with self.assertRaises(FrozenInstanceError):
                    actor.scale = 512  # type: ignore[misc]
                self.assertEqual(hash(actor), hash(la.load_actor(mode)))

    def test_reference_scores_and_choices_for_all_modes(self):
        cases = {
            'general': {
                'zero': ((970, 470, -451, -250, -1250), 'knight'),
                'all': ((12686, 6144, -8263, -9, -5741), 'knight'),
                'mid_updates': {
                    'food': 160,
                    'wood': 120,
                    'gold': 130,
                    'own_knight': 3,
                    'seen_pikeman': 3,
                    'ready_crossbowman': 1,
                },
                'mid': ((2416, 5904, -1673, -3904, -3778), 'pikeman'),
                'restricted': ({'knight', 'crossbowman', 'wait'}, 'knight'),
            },
            'crowd': {
                'zero': ((1335, -100, -601, -120, -1234), 'knight'),
                'all': ((-11315, 4593, -3767, 3395, 10984), 'wait'),
                'mid_updates': {
                    'food': 160,
                    'wood': 120,
                    'gold': 130,
                    'own_knight': 3,
                    'seen_pikeman': 3,
                    'ready_crossbowman': 1,
                },
                'mid': ((614, 357, -1785, -2693, 84), 'knight'),
                'restricted': ({'pikeman', 'crossbowman', 'wait'}, 'pikeman'),
            },
            'lines': {
                'zero': ((1045, 253, -240, -297, -240, -1258, -756, -1697), 'knight'),
                'all': ((26193, 1969, -10069, 1879, 6911, -9021, 8176, -19087), 'knight'),
                'mid_updates': {
                    'food': 160,
                    'wood': 120,
                    'gold': 130,
                    'own_knight': 3,
                    'seen_pikeman': 3,
                    'ready_crossbowman': 1,
                    'own_spearman': 1,
                    'seen_archer': 3,
                    'complete_barracks': 1,
                    'complete_archery-range': 1,
                    'complete_stable': 1,
                    'available_knight': 1,
                    'available_crossbowman': 1,
                    'available_skirmisher': 1,
                },
                'mid': ((6239, 3250, 2361, -5344, 6812, -3323, 1308, -10916), 'spearman'),
                'restricted': ({'pikeman', 'crossbowman', 'wait'}, 'pikeman'),
            },
        }
        for mode, spec in cases.items():
            with self.subTest(mode=mode):
                actor = la.load_actor(mode)
                all_legal = set(actor.actions)

                zero = _zero_observed(actor)
                self.assertEqual(actor.scores(zero), spec['zero'][0])
                self.assertEqual(actor.choose(zero, all_legal), spec['zero'][1])
                self.assertEqual(actor.choose(zero, {'wait'}), 'wait')

                high = {k: 999 for k in zero}
                self.assertEqual(actor.scores(high), spec['all'][0])
                self.assertEqual(actor.choose(high, all_legal), spec['all'][1])

                mid = dict(zero, **spec['mid_updates'])
                self.assertEqual(actor.scores(mid), spec['mid'][0])
                self.assertEqual(actor.choose(mid, all_legal), spec['mid'][1])
                restricted_legal, restricted_choice = spec['restricted']
                self.assertEqual(actor.choose(mid, restricted_legal), restricted_choice)
                self.assertEqual(actor.choose(mid, frozenset(restricted_legal)), restricted_choice)

    def test_threshold_boundaries_exact_step(self):
        checks = (
            ('general', 'food', 60, 'food>=60'),
            ('crowd', 'gold', 130, 'gold>=130'),
            ('lines', 'complete_archery-range', 1, 'complete_archery-range>=1'),
            ('lines', 'seen_spearman', 3, 'seen_spearman>=3'),
        )
        for mode, field, threshold, feature in checks:
            with self.subTest(mode=mode, feature=feature):
                actor = la.load_actor(mode)
                row_index = actor.features.index(feature)
                below = _zero_observed(actor)
                below[field] = threshold - 1
                at = dict(below, **{field: threshold})
                delta = tuple(b - a for a, b in zip(actor.scores(below), actor.scores(at)))
                self.assertEqual(delta, actor.weights[row_index])


class LearnedActorBehaviorAndBoundaryTests(unittest.TestCase):
    def test_ties_to_even_quantization(self):
        half_steps = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
        expected = [-4, -2, -2, 0, 0, 2, 2, 4]
        spec = {
            'scale': 1024,
            'features': ['bias', 'food>=60'],
            'actions': ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'wait'],
            'weights': [
                [v / 1024 for v in half_steps],
                [0.0] * 8,
            ],
        }
        raw, digest = _make_policy_bytes(spec)
        actor = la._parse_policy('general', raw, digest)
        self.assertEqual(actor.weights[0], tuple(expected))

    def test_score_overflow_boundary(self):
        # 2**30 - 1 is accepted.
        max_ok = (1 << 30) - 1
        actor = la.Actor(
            mode='general',
            sha256='0' * 64,
            features=('bias', 'food>=60'),
            actions=('knight', 'wait'),
            weights=((max_ok - 10, -max_ok + 10), (10, -10)),
            scale=1024,
        )
        self.assertEqual(actor.scores({'food': 60}), (max_ok, -max_ok))
        self.assertEqual(actor.choose({'food': 60}, {'knight', 'wait'}), 'knight')

        # 2**30 is rejected in direct Actor construction and via JSON quantization.
        with self.assertRaises(ValueError):
            la.Actor(
                mode='general',
                sha256='0' * 64,
                features=('bias', 'food>=60'),
                actions=('knight', 'wait'),
                weights=((1 << 29, 0), (-(1 << 29), 0)),
                scale=1024,
            )

        overflow_spec = {
            'scale': 1024,
            'features': ['bias', 'food>=60'],
            'actions': ['knight', 'wait'],
            'weights': [[(1 << 29) / 1024, 0.0], [(1 << 29) / 1024, 0.0]],
        }
        raw, digest = _make_policy_bytes(overflow_spec)
        with self.assertRaises(ValueError):
            la._parse_policy('general', raw, digest)

    def test_tie_breaking_follows_action_order(self):
        actor = la.Actor(
            mode='general',
            sha256='0' * 64,
            features=('bias', 'food>=60'),
            actions=('knight', 'pikeman', 'crossbowman', 'wait'),
            weights=((-50, -50, -50, -50), (0, 10, 10, 10)),
            scale=1024,
        )
        # All equal at -50 -> first legal in action order wins.
        self.assertEqual(actor.choose({'food': 0}, {'knight', 'pikeman', 'wait'}), 'knight')
        self.assertEqual(actor.choose({'food': 0}, {'pikeman', 'crossbowman', 'wait'}), 'pikeman')
        self.assertEqual(actor.choose({'food': 0}, {'crossbowman', 'wait'}), 'crossbowman')
        # pikeman, crossbowman, wait tie at -40 (> knight -50).
        self.assertEqual(actor.choose({'food': 60}, {'knight', 'pikeman', 'crossbowman', 'wait'}), 'pikeman')
        self.assertEqual(actor.choose({'food': 60}, {'knight', 'crossbowman', 'wait'}), 'crossbowman')
        self.assertEqual(actor.choose({'food': 60}, {'knight', 'wait'}), 'wait')

    def test_crlf_checkout_normalization_and_tamper_rejection(self):
        for mode, (rel_path, digest) in la.POLICIES.items():
            with self.subTest(mode=mode):
                lf_bytes = (ROOT / rel_path).read_bytes().replace(b'\r\n', b'\n')
                self.assertNotIn(b'\r', lf_bytes)
                crlf_bytes = lf_bytes.replace(b'\n', b'\r\n')
                self.assertIn(b'\r\n', crlf_bytes)

                with patch.object(Path, 'read_bytes', return_value=crlf_bytes):
                    actor_crlf = la.load_actor(mode)
                actor_lf = la.load_actor(mode)
                self.assertEqual(actor_crlf, actor_lf)
                self.assertEqual(actor_crlf.sha256, digest)

                # Bare CR must NOT be silently normalized.
                bare_cr = lf_bytes.replace(b'\n', b'\r')
                with patch.object(Path, 'read_bytes', return_value=bare_cr):
                    with self.assertRaises(ValueError):
                        la.load_actor(mode)

                # Any content modification fails SHA256 verification.
                with patch.object(Path, 'read_bytes', return_value=lf_bytes + b' '):
                    with self.assertRaises(ValueError):
                        la.load_actor(mode)

    def test_invalid_modes_and_no_external_path_argument(self):
        for bad_mode in ('', 'unknown', 'GENERAL', 'general ', 'campaign-v3',
                         'experiments/campaign-v3/policy.json', None, 0, ['general'], {}):
            with self.subTest(mode=bad_mode):
                with self.assertRaises(ValueError):
                    la.load_actor(bad_mode)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            la.load_actor('general', ROOT / 'experiments/campaign-v3/policy.json')  # type: ignore[call-arg]

    def test_corrupted_policy_payloads_rejected(self):
        base = {
            'scale': 1024,
            'features': ['bias', 'food>=60'],
            'actions': ['knight', 'wait'],
            'weights': [[1.0, -1.0], [0.5, 0.0]],
        }
        # Non-bytes, bad UTF-8, invalid JSON, NaN/Infinity JSON constants.
        with self.assertRaises(ValueError):
            la._parse_policy('general', 'not-bytes', '0' * 64)  # type: ignore[arg-type]
        for raw in (b'\xff\xfe', b'{bad json', b'[]', b'{"scale": 1024, "features": ["bias"], '
                    b'"actions": ["wait"], "weights": [[NaN]]}',
                    b'{"scale": 1024, "features": ["bias"], '
                    b'"actions": ["wait"], "weights": [[Infinity]]}'):
            with self.assertRaises(ValueError):
                la._parse_policy('general', raw, sha256(raw).hexdigest())

        bad_specs = [
            {k: v for k, v in base.items() if k != 'scale'},
            {k: v for k, v in base.items() if k != 'weights'},
            dict(base, scale=512),
            dict(base, scale=1024.0),
            dict(base, scale=True),
            dict(base, features=['food>=60']),
            dict(base, features=['bias', 'food>=60', 'food>=60']),
            dict(base, features=['bias', 'food>60']),
            dict(base, features=['bias', 'food>=-1']),
            dict(base, features=['bias', 'food>=01']),
            dict(base, features=['bias', 'bias>=1']),
            dict(base, features=['bias', '>=1']),
            dict(base, features='bias'),
            dict(base, actions=['knight']),
            dict(base, actions=['wait', 'wait']),
            dict(base, actions=[]),
            dict(base, weights=[[1.0, -1.0]]),
            dict(base, weights=[[1.0], [0.5, 0.0]]),
            dict(base, weights=[[True, 0.0], [0.0, 0.0]]),
            dict(base, weights=[['1.0', 0.0], [0.0, 0.0]]),
            dict(base, weights=[[1e308, 0.0], [0.0, 0.0]]),
        ]
        for i, spec in enumerate(bad_specs):
            with self.subTest(case=i):
                raw, digest = _make_policy_bytes(spec)
                with self.assertRaises(ValueError):
                    la._parse_policy('general', raw, digest)

    def test_invalid_observed_rejected(self):
        actor = la.load_actor('general')
        valid = _zero_observed(actor)

        for bad in (None, [], set(), 42, 'food'):
            with self.assertRaises(ValueError):
                actor.scores(bad)  # type: ignore[arg-type]

        # Missing key.
        missing = dict(valid)
        missing.pop('food')
        with self.assertRaises(ValueError):
            actor.scores(missing)

        # Extra keys (including bias, predicate syntax, non-string).
        for extra_key in ('bias', 'food>=60', 'extra_field', 123):
            extra = dict(valid)
            extra[extra_key] = 0  # type: ignore[index]
            with self.assertRaises(ValueError):
                actor.scores(extra)

        # Invalid values: negative, bool, float, str, None.
        for bad_val in (-1, True, False, 0.0, 60.0, '0', None):
            bad_obs = dict(valid, food=bad_val)
            with self.assertRaises(ValueError):
                actor.scores(bad_obs)  # type: ignore[arg-type]
            # choose must still validate observed even when only 'wait' is legal.
            with self.assertRaises(ValueError):
                actor.choose(bad_obs, {'wait'})  # type: ignore[arg-type]

    def test_invalid_legal_rejected(self):
        actor = la.load_actor('general')
        valid = _zero_observed(actor)
        for bad_legal in (
            None,
            'wait',
            ['wait'],
            ('wait',),
            {'wait': True},
            set(),
            {'knight'},
            {'knight', 'archer', 'wait'},
            {'unknown', 'wait'},
            {1, 'wait'},
            {None, 'wait'},
        ):
            with self.subTest(legal=bad_legal):
                with self.assertRaises(ValueError):
                    actor.choose(valid, bad_legal)  # type: ignore[arg-type]

    def test_direct_actor_invariants(self):
        with self.assertRaises(ValueError):
            la.Actor('', '0' * 64, ('bias',), ('wait',), ((0,),), 1024)
        with self.assertRaises(ValueError):
            la.Actor('general', '0' * 64, ['bias'], ('wait',), ((0,),), 1024)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            la.Actor('general', '0' * 64, ('bias',), ('wait',), ((True,),), 1024)
        with self.assertRaises(ValueError):
            la.Actor('general', '0' * 64, ('bias',), ('wait',), ((0,),), 512)


if __name__ == '__main__':
    unittest.main()
