"""Offline static measurements. Test out-of-tree profiles without third-party assets."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.per_profile import PROFILES, WITNESS, control, game_profile, profile
from tools.per_vm import read_tree
from tools.teacher_audit import ENTRY, MANIFEST


class ProfileTests(unittest.TestCase):
    def test_typed_operands_and_zero_source_export(self):
        entry = profile(b'''; (build lumber-camp)
            (defconst example-id 562) (defconst chained example-id)
            (defconst conflict 584) (defconst conflict 562)
            (defconst rec next) (defconst next rec)
            (chat-to-all "private (train battering-ram)")
            (defrule (not(up-find-local c: 1258 c: 562)) =>
             (up-build 562 1 g: 584) (up-build 0 0 c: chained)
             (build conflict) (build rec) (train 422) (up-train 562 c: 913)
             (up-find-remote c: 84 c: 1) (up-modify-sn 36 c:= 1)
             (set-strategic-number sn-number-attack-groups 2)
             (up-jump-direct c: 3) (up-jump-direct g: 1))''')
        self.assertNotIn('private', json.dumps(entry))
        self.assertNotIn('example-id', json.dumps(entry))
        self.assertEqual(entry['direct_sources'], {'constant': 1, 'goal': 1})
        ops = entry['operands']
        self.assertEqual(ops['up-build'], {'dynamic': 1, 'lumber_camp': 1})
        self.assertEqual(ops['build'], {'other': 2})
        self.assertEqual(ops['up-train'], {'siege_class': 1})
        self.assertEqual(ops['train'], {'ram': 1})
        self.assertEqual(ops['up-find-local'], {'ram': 1})
        self.assertEqual(ops['up-find-remote'], {'market': 1})
        self.assertEqual(ops['sn_writes'], {'number-attack-groups': 2})

    def test_train_and_formation_overloads(self):
        ops = profile(b'''(up-target-point 42 2 -1 0)
            (up-target-point 22 action-move formation-box stance-no-attack)
            (up-target-point 0 action-train c: 2)
            (up-target-objects 0 action-default -1 -1)''')['operands']
        self.assertEqual(ops['up-target-point/action'], {'patrol': 1, 'move': 1, 'train': 1})
        self.assertEqual(ops['up-target-point/formation'], {'unchanged': 1, 'box': 1})
        self.assertEqual(ops['up-target-point/stance'], {'aggressive': 1, 'no-attack': 1})
        self.assertEqual(ops['up-target-objects/stance'], {'unchanged': 1})

    def test_game_fingerprint_distinguishes_xs_from_per(self):
        with TemporaryDirectory() as workspace:
            game = Path(workspace)
            common = game / 'resources/_common'
            (common / ENTRY).parent.mkdir(parents=True)
            (common / 'ai').mkdir()
            (common / 'xs').mkdir()
            (common / ENTRY).write_bytes(b'(load "a") (load "a") (include "x.xs")')
            (common / 'ai/a.per').write_bytes(b'(defrule)')
            xs = common / 'xs/x.xs'
            xs.write_bytes(b'(defrule)')
            before = game_profile(game)
            self.assertEqual(before['counts']['defrule'], 1)
            self.assertEqual(before['per_files'], 2)
            xs.write_bytes(b'different')
            after = game_profile(game)
            self.assertEqual(before['sha256'], after['sha256'])
            self.assertNotEqual(before['tree_sha256'], after['tree_sha256'])

    def test_profile_origins_and_historical_vocabulary(self):
        manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
        evidence = json.loads(PROFILES.read_text(encoding='utf8'))
        mirror = manifest['unverified_mirror_metadata_only']
        self.assertTrue(mirror['tree'].endswith('/' + evidence['mirror_commit']))
        self.assertFalse(mirror['saved_to_disk'])
        self.assertFalse(evidence['community_origin_verified'])
        self.assertEqual(set(mirror['git_blobs']), evidence['entries'].keys() -
                         {'Official all branches', 'AB-Control 0.5.6'})
        official = evidence['entries']['Official all branches']
        self.assertEqual(official['tree_sha256'], manifest['official']['tree_sha256'])
        for key, value in manifest['official']['forms'].items():
            self.assertEqual(official['counts'][key], value)
        current, historical = control(), evidence['entries']['AB-Control 0.5.6']
        for key in ('names_in_vm', 'vm_vocabulary_sha256'):
            current.pop(key)
            historical.pop(key)
        self.assertEqual(current, historical)

    def test_all_seven_shipped_candidates_share_these_limits(self):
        with ZipFile(WITNESS) as z:
            files = [path for path in z.namelist() if path.endswith('.per')]
            self.assertEqual(len(files), 7)
            for path in files:
                with self.subTest(path=path):
                    data = z.read(path)
                    entry = profile(data)
                    self.assertEqual(sha256(data).hexdigest(), entry['sha256'])
                    rules = read_tree(data.decode('ascii'))
                    for camp in ('lumber-camp', 'mining-camp'):
                        jobs = [r for r in rules if ('build', camp) in r[r.index('=>') + 1:]]
                        self.assertEqual(len(jobs), 1)
                        self.assertIn(('building-type-count-total', camp, '<', '1'),
                                      jobs[0][:jobs[0].index('=>')])
                    ops = entry['operands']
                    self.assertEqual(ops['train']['ram'], 1)
                    self.assertEqual(set(ops['up-find-local']), {'other'})
                    self.assertEqual(set(ops['up-target-point/action']), {'patrol'})
                    self.assertEqual(set(ops['up-target-point/stance']), {'aggressive'})
                    self.assertEqual(entry['counts']['up-target-objects'], 0)
                    self.assertEqual(entry['counts']['up-build'], 0)


if __name__ == '__main__':
    unittest.main()
