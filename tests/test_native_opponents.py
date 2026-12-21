"""Synthetic temporary trees and public repository files only. No game, package or network."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha1
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import native_opponents as no
from tools.teacher_audit import ENTRY, summary

REAL = no.REPO / no.DEFAULT_PACKAGE


def write(root, files):
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf8')


AI = 'resources/_common/ai/'
GOOD = {AI + 'Immortal.ai': '', AI + 'Immortal.per': '(load "Immortal\\eco") (include "lib.xs")\n'
        '(load-random 50 "Immortal\\a" "Immortal\\b") ; (load "commented")',
        AI + 'Immortal/eco.per': '(defrule (true) => (do-nothing))', AI + 'Immortal/a.per': '',
        AI + 'Immortal/b.per': '', AI + 'Immortal/notes.txt': 'x', 'resources/_common/xs/lib.xs': 'void f(){}'}


class NativeOpponentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        net = patch('tools.teacher_audit.urlopen', side_effect=AssertionError('network'))
        net.start()
        self.addCleanup(net.stop)

    def package(self, files=GOOD, name='pkg'):
        root = self.tmp / name
        write(root, files)
        return root

    def check(self, root, **kw):
        args = dict(version='1.2c', source='https://forums.aiscripters.com/viewtopic.php?f=8&t=4156')
        args.update(kw)
        if 'expected' not in args:
            files, _ = no.tree(root)
            args['expected'] = summary(files)
        return no.immortal(root, args.pop('version'), args.pop('source'), args.pop('expected'), **args)

    def codes(self, report):
        return {e['code'] for e in report['errors']}

    def candidate(self, extra=()):
        path = self.tmp / 'cand.zip'
        with ZipFile(path, 'w') as z:
            z.writestr(AI + 'AB-Control.ai', '')
            z.writestr(AI + 'AB-Control.per', '(defrule (true) => (do-nothing))')
            for name in extra:
                z.writestr(name, '')
        return path

    # registry and difficulty
    def test_registry_is_game_only_and_refuses_sim_stand_ins(self):
        self.assertEqual({v['backend'] for v in no.HOSTS.values()}, {'game'})
        self.assertEqual(no.host('Official Extreme')['difficulty'], 'Extreme')
        for name in ('immortal', 'IMMORTAL', 'official_extreme', 'AB-Control'):
            self.assertRaisesRegex(ValueError, 'only in the game', no.host, name, 'sim')
        self.assertRaises(ValueError, no.host, 'rehoboam')

    def test_hardest_never_stands_in_for_extreme(self):
        for text in ('Hardest', '极难', '10786', '11216'):
            self.assertRaisesRegex(ValueError, 'Hardest', no.difficulty, text)
        self.assertRaises(ValueError, no.difficulty, 'Hard')
        self.assertEqual({no.difficulty(t) for t in ('Extreme', '极限', '11365')}, {'Extreme'})

    # Immortal package
    def test_good_package_is_operator_pinned_not_author_verified(self):
        r = self.check(self.package())
        self.assertEqual((r['status'], r['errors'], r['author_verified']), ('operator-pinned', [], False))
        self.assertEqual((r['files'], r['reached'], r['unreferenced'], r['entry']), (7, 6, 1, 'Immortal'))

    def test_identity_is_never_read_from_names(self):
        root = self.package(name='Immortal 1.2c author original')
        r = self.check(root, version='', source='')
        self.assertTrue({'version-missing', 'source-missing'} <= self.codes(r))
        self.assertEqual((r['status'], r['version']), ('rejected', ''))

    def test_hash_source_and_mirror_rules(self):
        root = self.package()
        cases = {'hash-mismatch': dict(expected='0' * 64), 'mirror-as-package': dict(expected='9' * 40),
                 'hash': dict(expected='ABC'), 'hash-missing': dict(expected=''),
                 'source': dict(source='http://example.invalid/x'),
                 'mirror-source': dict(source='https://github.com/ApoloEM/aoe2-AIchecking/tree/main')}
        for code, kw in cases.items():
            with self.subTest(code):
                self.assertIn(code, self.codes(self.check(root, **kw)))
        self.assertIn('ambiguous-version', self.codes(self.check(root, version='1.2c or 0.10f')))
        r = self.check(root, version='9.9z')
        self.assertEqual(r['status'], 'operator-pinned')
        self.assertTrue(any('not among registry leads' in w for w in r['warnings']))

    def test_mirror_bytes_only_warn_and_stay_unverified(self):
        root = self.package()
        data = (root / AI / 'Immortal.per').read_bytes()
        blob = sha1(b'blob %d\0' % len(data) + data).hexdigest()
        manifest = no.manifest()
        manifest['unverified_mirror_metadata_only']['git_blobs'] = {'synthetic': blob}
        with patch.object(no, 'manifest', return_value=manifest):
            r = self.check(root)
        self.assertEqual((r['status'], r['author_verified']), ('operator-pinned', False))
        self.assertTrue(any('mirror blob' in w for w in r['warnings']))
        self.assertIn('mirror-as-package', self.codes(self.check(root, expected=blob)))

    def test_broken_dependencies(self):
        cases = {'missing-dependency': '(load "Immortal\\gone")', 'nonliteral': '(load gl-file)',
                 'outside-package': '(load "..\\..\\x")', 'unexpected-include': '(include "x.per")'}
        for code, text in cases.items():
            with self.subTest(code):
                root = self.package(dict(GOOD) | {AI + 'Immortal.per': text}, name=code)
                self.assertIn(code, self.codes(self.check(root)))
        root = self.package(dict(GOOD) | {AI + 'Immortal.per': '(load "C:\\abs")'}, name='drive')
        self.assertIn('outside-package', self.codes(self.check(root)))

    def test_entry_missing_or_ambiguous(self):
        files = {k: v for k, v in GOOD.items() if not k.endswith('.ai')}
        self.assertIn('no-entry', self.codes(self.check(self.package(files, 'none'))))
        two = self.package(dict(GOOD) | {AI + 'Other.ai': '', AI + 'Other.per': ''}, 'two')
        self.assertIn('ambiguous-entry', self.codes(self.check(two)))
        self.assertEqual(self.check(two, entry='immortal')['status'], 'operator-pinned')
        nested = {k.replace(AI, ''): v for k, v in GOOD.items() if k.startswith(AI)}
        flat = self.package(nested | {'xs/lib.xs': ''}, 'flat')
        self.assertEqual(self.check(flat)['status'], 'operator-pinned')

    def test_case_only_names_are_ambiguous_on_windows(self):
        root = self.package(dict(GOOD) | {AI + 'Immortal/ECO.per': ''}, 'case')
        if len(list((root / AI / 'Immortal').iterdir())) < 5:
            self.skipTest('case-insensitive file system')
        self.assertIn('ambiguous', self.codes(self.check(root)))

    def test_links_are_refused_not_followed(self):
        root = self.package()
        outside = self.tmp / 'outside.per'
        outside.write_text('secret', encoding='utf8')
        try:
            os.symlink(outside, root / AI / 'Immortal/link.per')
            os.symlink(self.tmp, root / AI / 'up', target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('links unavailable')
        r = self.check(root)
        self.assertIn('link', self.codes(r))
        self.assertEqual(r['files'], 7)
        self.assertIn('package', self.codes(self.check(root / AI / 'up', expected='0' * 64)))

    def test_root_link_and_isolation(self):
        root = self.package()
        self.assertIn('isolation', self.codes(self.check(root, game_root=self.tmp)))
        self.assertIn('isolation', self.codes(self.check(root, candidate=root / AI)))
        ab = self.package(dict(GOOD) | {AI + 'AB-Control.ai': '', AI + 'AB-Control.per': ''}, 'ab')
        self.assertIn('isolation', self.codes(self.check(ab, entry='Immortal')))
        inside = no.REPO / 'tools'
        self.assertIn('isolation', self.codes(self.check(inside, expected='0' * 64)))
        self.assertIn('package', self.codes(self.check(self.tmp / 'absent', expected='0' * 64)))

    # official tree
    def test_official_identity_states(self):
        game = self.tmp / 'game'
        write(game / 'resources/_common', {ENTRY: '(load "x")', 'ai/x.per': '(defrule)'})
        self.assertEqual(no.official_identity()['status'], 'not-checked')
        self.assertEqual(no.official_identity(game)['status'], 'build-unstated')
        self.assertEqual(no.official_identity(game, 1)['status'], 'build-unpinned')
        drift = no.official_identity(game, 188329)
        self.assertEqual(drift['status'], 'drift')
        self.assertIn('ai/x.per', drift['changed'])
        data = no.manifest()
        data['official']['files'] = no.official(game)['files']
        with patch.object(no, 'manifest', return_value=data):
            self.assertEqual(no.official_identity(game, 188329)['status'], 'verified')
        cand = str(self.candidate())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(no.main(['official', str(game), '--build', '188329']), 1)
            self.assertEqual(no.main(['card', '--package', cand, '--game-root', str(game),
                                      '--build', '188329']), 1)
            self.assertEqual(no.main(['card', '--package', cand, '--game-root', str(game)]), 0)

    # card
    def test_card_pairs_swap_sides_on_one_seed_and_leave_results_blank(self):
        c = no.card(self.candidate(), pairs=2, seeds=[5, 6, 7])
        self.assertEqual(len(c['matches']), 4 * 2 * 2)
        self.assertEqual(c['evidence'], dict(identity=dict(candidate='verified', opponent='not-checked'),
                                             measured_games=0, map_supported='unknown',
                                             civ_supported='unknown', base_03='undecided'))
        by = {m['match_id']: m for m in c['matches']}
        a, b = by['1v1/p1/A'], by['1v1/p1/B']
        self.assertEqual((a['map_seed'], b['map_seed'], by['1v1/p2/A']['map_seed']), ('5', '5', '6'))
        self.assertEqual(by['2v2/p2/B']['map_seed'], '')
        self.assertEqual([s['controller'] for s in a['slots']], [no.CANDIDATE, 'official-extreme'])
        self.assertEqual([s['controller'] for s in b['slots']], ['official-extreme', no.CANDIDATE])
        self.assertEqual([s['team'] for s in b['slots']], [2, 1])
        for m in c['matches']:
            self.assertEqual((m['result'], m['elapsed_s'], m['game_build']), ('', '', ''))
            self.assertEqual({s['civ'] for s in m['slots']}, {'Franks'})
            self.assertEqual({s['difficulty'] for s in m['slots']}, {'Extreme'})
        self.assertEqual(by['2v1/p1/A']['map_size'], 'small')

    def test_custom_teams_including_two_humans_against_one_ai(self):
        c = no.card(self.candidate(), formats=(), teams=['H+H:C', 'C+C+C+C:O+O+O+O'], civ='Byzantines')
        slots = c['matches'][0]['slots']
        self.assertEqual([(s['controller'], s['difficulty']) for s in slots],
                         [('human', ''), ('human', ''), (no.CANDIDATE, 'Extreme')])
        self.assertEqual(c['matches'][-1]['map_size'], 'large')
        for bad in ('C+O:O', 'C:C', 'C', 'O:O', 'C:X', 'C+C+C+C+C:O+O+O+O'):
            with self.subTest(bad):
                self.assertRaises(ValueError, no.card, self.candidate(), (), [bad])
        self.assertRaises(ValueError, no.card, self.candidate(), ('1v1',), ['c:o'])

    def test_card_rejections(self):
        cand = self.candidate()
        self.assertRaisesRegex(ValueError, 'Hardest', no.card, cand, level='Hardest')
        self.assertRaises(ValueError, no.card, cand, seeds=[3, 3])
        self.assertRaises(ValueError, no.card, cand, seeds=[0])
        self.assertRaises(ValueError, no.card, cand, formats=('1v1',), seeds=[1, 2])
        self.assertRaises(ValueError, no.card, cand, pairs=0)
        bad = self.candidate([AI + 'Immortal.ai'])
        self.assertRaisesRegex(ValueError, 'separate', no.card, bad)

    def test_repository_candidate_and_cli(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(no.main(['card', '--package', str(REAL), '--formats', '1v1', '--seeds', '42']), 0)
        c = json.loads(out.getvalue())
        self.assertEqual(c['candidate']['package_sha256'],
                         'ecaa67d21be8dd8a112e9639baa7461f925c08357bf8c5d24eb8d65532cffa16')
        self.assertEqual(len(c['matches']), 2)
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(no.main(['card', '--difficulty', 'Hardest']), 2)
            self.assertEqual(no.main(['card', '--formats', '3v3']), 2)
            self.assertEqual(no.main(['registry']), 0)
            self.assertEqual(no.main(['immortal', str(self.package()), '--version', '1.2c']), 1)


if __name__ == '__main__':
    unittest.main()
