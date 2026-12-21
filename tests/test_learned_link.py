"""Self-contained checks. No local Strategy Builder assets or game required."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import learned_guard as guard, learned_link as link, learned_priority as policy
from tools import learned_projection as project, learned_probe as probe, learned_trace as trace
from tools import learned_vm as vm, native_inventory


class Link(unittest.TestCase):
    def test_frozen_artifact_and_space(self):
        lock = link.recovery()
        text, count, hooks = link.extension()
        self.assertEqual(sha256(text).hexdigest(), lock['extension_sha256'])
        self.assertEqual(link.breakdown(), lock['modules'])
        self.assertEqual(count, lock['inventory']['rules'])
        self.assertEqual(count, link.RULES + sum(link.breakdown().values()))
        self.assertEqual(lock['base_zip'], link.core.recipe()['zip_sha256'])
        self.assertEqual(lock['base_sha256'], json.loads(link.core.CHECKS.read_bytes())['per_sha256'])
        self.assertEqual(lock['zip_sha256'], json.loads(probe.CHECKS.read_bytes())['zip_sha256'])
        self.assertEqual(sorted(hooks), [1885, 2426, 2465])
        self.assertIn(b'up-modify-goal var4989 c:= 16', link._call())
        self.assertIn(b'up-jump-direct c: 8716', link._call())
        self.assertNotIn(b'ri-crossbow', text)
        self.assertNotIn(b'up-set-timer', text)
        self.assertNotIn(b'chat-', text)
        self.assertNotIn(b'up-train ', text)
        self.assertNotIn(b'up-research ', text)
        self.assertNotIn(b'up-build ', text)
        self.assertEqual(native_inventory.checked(text)['footprints']['direct_orders'], 0)
        self.assertLessEqual(max(map(len, text.splitlines())), 255)
        self.assertEqual(text.count(b'\n'), text.count(b'\r\n'))
        self.assertNotIn(b'(up-modify-sn 363 ', text)
        for key, item in lock['actors'].items():
            self.assertEqual(probe.actor(key).sha256, item['sha256'])

    def test_reject_unpinned_artifacts_and_changed_hooks(self):
        for fn in (link.check, link.assemble, link.verify_base, link.unlink):
            with self.assertRaises(ValueError):
                fn(b'not a release')
        with self.assertRaises(ValueError):
            link._once(link.ANCHOR * 2, link.ANCHOR, b'')
        with self.assertRaises(ValueError):
            guard.patch(link.ANCHOR, link.extension()[2])
        with self.assertRaises(ValueError):
            policy.rule(['(true)'], ['(do-nothing)'] * 16)

    def test_guard_votes_scoped_by_topic(self):
        cases = guard.source_actions()
        self.assertEqual(set(cases), {'knight_tc', 'knight_tower', 'galley_castle'})
        self.assertNotIn('galley', guard.observe(cases))
        self.assertNotIn('town-center', guard.observe({'knight_tower': 'withdraw'}))
        self.assertNotIn('watch-tower', guard.observe({'knight_tc': 'withdraw'}))
        self.assertNotIn('up-get-point-distance', guard.observe({'galley_castle': 'withdraw'}))
        original = project.load()['panels']
        for key in cases:
            self.assertEqual(project.decision(original, key), 'withdraw')
            for panel in project.PANELS:
                data = deepcopy(original)
                data[panel][key]['votes']['keep'] = 1
                self.assertIsNone(project.decision(data, key))
            data = deepcopy(original)
            data['train'][key]['groups'] = project.MIN_TRAIN_GROUPS - 1
            self.assertIsNone(project.decision(data, key))

    def test_data_reader_checks_bytes_first(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.json'
            path.write_bytes(b'[]')
            metadata = {'train': {'rows': 0, 'sha256': sha256(b'[]').hexdigest()}}
            self.assertEqual(project.read_panel(tmp, metadata, 'train'), [])
            path.write_bytes(b'[]\n')
            with self.assertRaises(ValueError):
                project.read_panel(tmp, metadata, 'train')

    def test_legacy_scores_and_queue_match_including_asymmetry(self):
        self.assertEqual(probe.examples(None), json.loads(probe.CHECKS.read_bytes())['examples'])
        for scene, rows in probe.scenes(18):
            probe.evaluate(None, scene, rows)

    def test_legal_winner_can_still_defer(self):
        scene = probe.Scene(seen=(0, 0, 6, 0, 0, 0, 0))
        for rows in (probe.queue([38, 4, 74]), probe.queue([93, 4, 7]),
                     probe.queue(negative=(15,)), probe.queue(negative=(12,)),
                     probe.queue([93, 7, 38])):
            entry = probe.evaluate(None, scene, rows)
            self.assertEqual(entry['pick'], 'knight')
            self.assertFalse(entry['changed'])
        for changed in (replace(scene, disabled=(True,) * 7), replace(scene, sites=(1, 1, 1)),
                        replace(scene, busy=(True,) * 3), replace(scene, stock=(0, 0, 0))):
            outcome = probe.evaluate(None, changed, probe.queue())
            self.assertEqual(outcome['pick'], 'wait')
            self.assertFalse(outcome['changed'])

    def test_veto_does_not_replace_or_retrain_model(self):
        scene = probe.Scene()
        for count in (0, 2, 3, 6):
            state = replace(scene, halberdiers=count)
            outcome = probe.evaluate(None, state, probe.queue())
            self.assertEqual(outcome['pick'], 'knight')
            self.assertEqual(outcome['veto'], count >= 3)
            self.assertEqual(outcome['changed'], count < 3)
        for state in (replace(scene, camels=3), replace(scene, donjon=3),
                      replace(scene, seen=(0, 1, 0, 0, 2, 0, 0))):
            self.assertTrue(probe.evaluate(None, state, probe.queue())['veto'])
        original = probe.queue([93, 7, 38])
        self.assertEqual(probe.evaluate(None, state, original)['after'], 38)

    def test_same_input_ablation_keeps_scores_and_distinguishes_line_totals(self):
        class Fragment:
            @staticmethod
            def run(entry, state, facts):
                return vm.run(policy.decision(), state, facts)

        for scene, orders in (
            (probe.Scene(donjon=2, camels=2, halberdiers=2), (True, True, True)),
            (probe.Scene(halberdiers=3), (True, False, False)),
            (probe.Scene(seen=(0, 1, 0, 0, 2, 0, 0)), (True, True, False)),
            (probe.Scene(camels=3), (True, True, False)),
            (probe.Scene(donjon=3), (True, True, False)),
        ):
            with self.subTest(scene=scene):
                rows = probe.queue()
                record = probe.evaluate(None, scene, rows)
                self.assertEqual(record['pick'], 'knight')
                self.assertEqual(probe.compare_veto(Fragment, scene, rows, record), orders)
        study = json.loads(probe.CHECKS.read_bytes())
        self.assertEqual(sum(x['changed'] for x in study['layouts'].values()),
                         study['order_changes']['live_lines'])

    def test_route_and_nonparticipating_modes_clear_stale_intent(self):
        facts, *_ = probe.game_facts(probe.Scene(others='a-x--n'))
        state = probe.memory(probe.queue())
        out = vm.run(policy.decision(), state, facts)
        self.assertEqual([out[i] for i in (policy.MODE, policy.PICK, policy.WANT, policy.SWAPPED)],
                         [0, 0, 0, -1])
        self.assertTrue(all(state[k] == out[k] for k in state if k < 1000))

    def test_guard_translation_refuses_new_native_actions(self):
        with self.assertRaises(ValueError):
            trace.translate(['up-modify-flag', 'boolvar807', 'c:-', '4'])
        with self.assertRaises(ValueError):
            trace.translate(['up-get-fact', '1', '0', '12024'])
