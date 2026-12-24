"""Real public-replay compatibility test, with the new simulator in its own process."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from training.loop import sim_evidence as bridge

ENGINE = os.environ.get('AOE2_SIM_EVIDENCE_ROOT')
LEGACY = os.environ.get('AOE2_SIM_EVIDENCE_LEGACY_ROOT')
LEGACY_REVISION = '1a6055459985c6581eb00af166b3e605643bf37d'
LEGACY_TREE = '5499f54d327ea94b39e9a76aea0eed49ff579f32'
# The previous pin. It wrote version 2 histories with another kernel fingerprint.
R3 = os.environ.get('AOE2_SIM_EVIDENCE_R3_ROOT')
R3_REVISION = '33e75e8084586e9cab37a382c17103dd99fb2ec3'
R3_TREE = '11b46a57bd59dada1c5eb6f600d0ccaa9cc2fcce'
R3_KERNEL = 'd72dec4411354015562bd4bd03af41db8c8c96f787bdf1b48d99b5937100f535'

# This generator runs against the explicit external engine only. It does not
# import the old BOT sim or invoke any learner.
GENERATE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from sim import Order
from sim.session import Session
from tools import rl_training_eligibility as rl
from tests.test_rl_training_eligibility import yard, evidence_yard, decided_arm
root = Path(sys.argv[2])
host = {}
origins = rl.scene_origins()
def save(name, blob, family, seat, tick, trusted=origins):
    archive = root / (name + '.json')
    evidence = root / name
    archive.write_bytes(blob)
    rl.write(rl.export(blob, family=family, origins=trusted), evidence)
    host[name] = dict(archive=str(archive), evidence=str(evidence), family=family,
                      origins=trusted, seat=seat, tick=tick)
    return blob
for seed, foes in ((29, ('ram','scout')), (31, ('ram',))):
    for mirror in (False, True):
        for i, blob in enumerate(rl.scene_branches(foes, seed=seed, mirror=mirror)):
            name = f'raid{seed}-{int(mirror)}-{i}'
            save(name, blob, f'public-raid-{seed}', 2 if mirror else 1, 4)
            if seed == 29 and not mirror and i == 0:
                save('alias', blob, 'another-claimed-family', 1, 4)
game, barracks, worker = yard()
game.step({1: [Order(barracks, 'train', item='militia'),
               Order(worker, 'build', point=(14, 12), item='house')], 2: []})
game.step({1: [Order(barracks, 'cancel')], 2: []})
save('refund', game.dumps(), 'public-yard-5', 1, 0)
save('unattributed', game.dumps(), 'public-yard-5', 1, 0, trusted={'1': origins['1']})
save('diagnostic', game.dumps(), 'public-yard-5', 1, 0,
     trusted={'1': dict(origins['1'], input='referee', assists=['helper'],
                        approximations=['test'], diagnostic=True), '2': origins['2']})
game, barracks, _ = yard()
game.step({1: [Order(barracks, 'train', item='knight')], 2: []})
save('rejected', game.dumps(), 'public-yard-5', 1, 0)
for n, tiebreak in enumerate(('score', 'draw')):
    config = rl.scene(('knight', 'knight'), seed=40+n)
    config.update(limit_s=4, systems={'endgame': {
        'time': {'tiebreak': tiebreak}, 'score': {'weights': {'units': 1}}}})
    parent = Session.scenario(config, manual=(1, 2), interval=1)
    producer = next(u.id for u in parent.observe(1).own if u.kind == 'barracks')
    foe = parent.observe(2).own[0].id
    for i, item in enumerate(('militia', 'spearman', None)):
        game = parent.fork(manual=(1, 2))
        game.step({1: [Order(producer, 'train', item=item)] if item else [], 2: []}, ticks=1)
        while not game.done:
            resign = i == 2 and game.turn.tick + 1 == game._world.limit
            game.step({1: [], 2: [Order(foe, 'resign')] if resign else []}, ticks=1)
        save(f'clock-{n}-{i}', game.dumps(), f'public-clock-{40+n}', 1, 0)

# Genuine short, jointly replayed continuations and duplicate histories.
# All use the same public scenario, family and actual initial observations.
parent, trains, site, _ = evidence_yard()
family = 'public-evidence-yard-73'
for name, orders, loser in (
        ('continuation-paid', trains, 2), ('continuation-held', [], 2),
        ('continuation-confounded', [], 1), ('order-a', [trains[0], site], 2),
        ('order-b', [site, trains[0]], 2), ('lost-site', [site], 1)):
    game, _ = decided_arm(parent, orders, loser=loser)
    save(name, game.dumps(), family, 1, 0)
for name, interval, first_ticks, last_ticks, final_control in (
        ('history-a', 1, 4, 1, False),
        ('history-b', 2, 4, 5, False),
        ('history-c', 1, 4, 5, True),
        ('history-real-cadence', 2, None, 1, False)):
    game = Session.scenario(parent._spec['config'], manual=(1, 2), interval=interval)
    game.step({1: trains, 2: []}, ticks=first_ticks)
    game.step({1: [], 2: [Order(game.observe(2).own[0].id, 'resign')]}, ticks=last_ticks)
    if final_control:
        game.control()
    save(name, game.dumps(), family, 1, 0)
# Area damage and moving missiles: the damage events of this kernel name their source.
for name, battlefield in (('missile', {}), ('area', {'archer': {'radius': 1.5, 'falloff': 'flat'}})):
    game = Session.scenario({'schema': 'sim.scenario.v1', 'map': {'width': 24, 'height': 16}, 'seed': 61,
        'hz': 10, 'limit_s': 12, 'victory': 'conquest', 'slots': [{'id': 1, 'age': 3}, {'id': 2, 'age': 3}],
        'units': [{'label': 'a', 'owner': 1, 'kind': 'archer', 'pos': [5.5, 8.5]},
                  {'label': 'r', 'owner': 2, 'kind': 'ram', 'pos': [8, 8.5]},
                  {'label': 'k', 'owner': 2, 'kind': 'knight', 'pos': [8, 9.6]}],
        'systems': {'projectiles': {'weapons': {'archer': {'mode': 'line'}}, 'default': None},
                    'battlefield': {'weapons': battlefield}}}, manual=(1, 2), interval=1)
    view = game.observe(1)
    foe = next(u.id for u in view.visible if u.kind == 'ram')
    calm = game.fork()
    calm.step({1: [], 2: []}, ticks=30)
    save(name + '-quiet', calm.dumps(), 'public-range-61', 1, 0)
    game.step({1: [Order(view.own[0].id, 'attack', target=foe)], 2: []}, ticks=30)
    save(name, game.dumps(), 'public-range-61', 1, 0)
    host[name]['splash'] = [e.get('splash') for e in game.referee_events() if e['event'] == 'damage']
(root / 'host.json').write_text(json.dumps(host), encoding='utf8')
"""

# The same recorder on the previous engine, plus its own complete verification of each export.
VERIFY = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools import rl_training_eligibility as rl
out = {}
for name, item in json.load(sys.stdin).items():
    blob, options = Path(item['archive']).read_bytes(), dict(family=item['family'], origins=item['origins'])
    try:
        if len(sys.argv) > 2:
            rl.write(rl.export(blob, **options), Path(sys.argv[2]) / name)
            out[name] = 'EXPORTED'
        else:
            out[name] = 'MISMATCH' if rl.verify(rl.load(item['evidence']), blob, **options) else 'MATCH'
    except rl.ReplayError as exc:
        out[name] = str(exc)
print(json.dumps(dict(engine=rl.engine_fingerprint(), results=out)))
"""

# An upgraded ram that starts in an automatic rank needs a host factory and its own rules.
RANK = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from sim import Rules, armies
from sim.session import Session
from tools import rl_training_eligibility as rl
path, record = Path(sys.argv[2]), sys.argv[3] == 'record'
def rank(config, *, seed, rules, reverse):
    return armies.setup(config, seed=seed, rules=rules, reverse=reverse, trace=True)[0], {}
options = dict(family='public-rank-67', origins=rl.scene_origins(), factories={'public-rank': rank})
if record:
    raw = Rules.load().export()
    raw['types']['battering_ram'] = dict(raw['types']['ram'], radius=.9)
    raw['techs']['up'] = dict(producer='workshop', age=3, seconds=1, cost=[1, 0, 0, 0],
                              convert=['ram', 'battering_ram'])
    game = Session.create('public-rank', dict(seats=[
        dict(id=1, age=3, techs=['up'], roster={'ram': 4}), dict(id=2, age=3, roster={'ram': 1})]),
        seed=67, manual=(1, 2), interval=1, rules=raw, factories=options['factories'])
    assert game.tick == 0
    path.write_bytes(game.dumps())
    rl.write(rl.export(path.read_bytes(), **options), path.with_suffix(''))
try:
    print('MISMATCH' if rl.verify(rl.load(path.with_suffix('')), path.read_bytes(), **options) else 'MATCH')
except rl.ReplayError as exc:
    print(exc)
"""


def isolated(code, engine, *args, data=None):
    """Run public test code against one explicit engine, in its own process."""
    proc = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', code, str(engine), *map(str, args)],
                          cwd=engine, input=data, capture_output=True, text=True, timeout=300)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return proc.stdout


def seal(path, payload):
    # Simulator's insertion-order-preserving canonical JSON, NOT BOT's
    # sort-key identity. Test deliberately reseals edited artifacts.
    def digest(value):
        return sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                                allow_nan=False).encode('utf8')).hexdigest()
    path.write_text(json.dumps(dict(payload=payload, sha256=digest(payload)),
                               ensure_ascii=False), encoding='utf8')
    return digest(payload)


class EngineIntegrityTests(unittest.TestCase):
    """Non-destructive checks of inspection policy; no replacement objects."""

    def test_inspection_environment_does_not_inherit_configuration(self):
        env = bridge._inspection_environment({
            'PATH': os.defpath, 'GIT_PAGER': 'presentation-only',
            'GIT_TERMINAL_PROMPT': 'interaction-only', 'HOME': 'not-used',
            'XDG_CONFIG_HOME': 'not-used', 'OTHER_SETTING': 'not-used'})
        self.assertEqual(env['PATH'], os.defpath)
        self.assertEqual(env['GIT_NO_REPLACE_OBJECTS'], '1')
        self.assertEqual(env['GIT_CONFIG_NOSYSTEM'], '1')
        self.assertEqual(env['GIT_CONFIG_GLOBAL'], os.devnull)
        self.assertEqual(env['GIT_CONFIG_SYSTEM'], os.devnull)
        self.assertEqual(env['GIT_NO_LAZY_FETCH'], '1')
        self.assertEqual(env['GIT_TERMINAL_PROMPT'], '0')
        self.assertFalse({'GIT_PAGER', 'HOME', 'XDG_CONFIG_HOME', 'OTHER_SETTING'} & env.keys())

    def test_inherited_git_inspection_overrides_are_refused(self):
        # Mapping-only unit tests: none of these values is installed in the
        # actual environment or used in a Git invocation.
        for name in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE',
                     'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES',
                     'GIT_CONFIG', 'GIT_CONFIG_GLOBAL', 'GIT_CONFIG_COUNT',
                     'GIT_CONFIG_PARAMETERS', 'GIT_REPLACE_REF_BASE',
                     'GIT_NAMESPACE', 'GIT_CEILING_DIRECTORIES'):
            with self.subTest(name=name), self.assertRaises(bridge.Refused) as caught:
                bridge._inspection_environment({name: 'not-used'})
            self.assertEqual(caught.exception.status, 'BLOCKED')
            self.assertEqual(caught.exception.reason, 'verifier_git_environment_override')

    def test_repository_config_names_allow_plain_clone_and_refuse_overrides(self):
        normal = b'core.repositoryformatversion\0core.bare\0core.autocrlf\0remote.origin.url\0branch.main.merge\0'
        bridge._local_config_names(normal)
        for name in (b'include.path', b'includeif.example.path', b'core.worktree',
                     b'core.fsmonitor', b'core.repositoryformatversion',
                     b'extensions.worktreeconfig', b'filter.example.process'):
            with self.subTest(name=name), self.assertRaises(bridge.Refused) as caught:
                bridge._local_config_names(normal + name + b'\0')
            self.assertEqual(caught.exception.reason, 'verifier_git_config_override')

    def test_replacement_refs_and_external_metadata_policy_mock_only(self):
        inspection = Mock()
        inspection.call.return_value = b''
        bridge._no_replacements(inspection)
        inspection.call.assert_called_with('for-each-ref', '--format=%(refname)', 'refs/replace/')
        inspection.call.return_value = b'refs/replace/placeholder\n'
        with self.assertRaises(bridge.Refused) as caught:
            bridge._no_replacements(inspection)
        self.assertEqual(caught.exception.reason, 'verifier_git_replacements_present')
        # Names/types are mocked; no metadata directory or replacement ref
        # is created, modified or dereferenced by this test.
        for name in ('commondir', 'gitdir', 'config.worktree', 'info/grafts',
                     'objects/info/alternates', 'objects/info/http-alternates', 'refs/replace'):
            root = Path('ordinary-public-checkout')
            with self.subTest(name=name), patch.object(bridge, '_direct', return_value=True), \
                    patch.object(bridge, '_present', side_effect=lambda p: p == root / '.git' / name), \
                    self.assertRaises(bridge.Refused) as caught:
                bridge._git_layout(root)
            self.assertEqual(caught.exception.reason, 'verifier_git_metadata_override')

    def test_wrong_commit_object_and_wrong_revision_are_blocked(self):
        inspection = Mock()
        inspection.call.return_value = b'ordinary-unrelated-object'
        with self.assertRaises(bridge.Refused) as caught:
            bridge._pinned_tree(inspection)
        self.assertEqual(caught.exception.reason, 'verifier_commit_object_mismatch')
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            inspection.gitdir = root / '.git'
            def reply(*args):
                if args == ('rev-parse', '--show-toplevel'):
                    return str(root).encode()
                if args in (('rev-parse', '--absolute-git-dir'),
                            ('rev-parse', '--path-format=absolute', '--git-common-dir')):
                    return str(inspection.gitdir).encode()
                if args[0] == 'for-each-ref':
                    return b''
                if args == ('rev-parse', 'HEAD'):
                    return b'0' * 40
                self.fail(f'unexpected inspection call: {args[0]}')
            inspection.call.side_effect = reply
            with patch.object(bridge, '_GitInspection', return_value=inspection), \
                    self.assertRaises(bridge.Refused) as caught:
                bridge._engine(root)
            self.assertEqual((caught.exception.status, caught.exception.reason),
                             ('BLOCKED', 'verifier_revision_mismatch'))

    def test_worktree_all_paths_and_contents_including_nonpython(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            (root / '.git').mkdir()
            (root / 'data').mkdir()
            source = root / 'code.py'
            info = root / 'data' / 'example.txt'
            binary = root / 'data' / 'picture.bin'
            source.write_bytes(b'pass\n')
            info.write_bytes(b'public\r\n')  # ordinary CRLF checkout
            binary.write_bytes(b'\0hello\n')
            trees = {'': 'root', 'data': 'subtree'}
            files = {name: ('100644', bridge._object_id('blob', data)) for name, data in (
                ('code.py', b'pass\n'), ('data/example.txt', b'public\n'),
                ('data/picture.bin', b'\0hello\n'))}
            bridge._worktree(root, trees, files)
            info.write_bytes(b'changed\n')
            with self.assertRaises(bridge.Refused) as caught:
                bridge._worktree(root, trees, files)
            self.assertEqual(caught.exception.reason, 'verifier_worktree_content_mismatch')
            info.write_bytes(b'public\n')
            binary.write_bytes(b'\0hello\r\n')
            with self.assertRaises(bridge.Refused):
                bridge._worktree(root, trees, files)
            binary.write_bytes(b'\0hello\n')
            extra = root / 'extra.txt'
            extra.write_bytes(b'not part of this dedicated checkout')
            with self.assertRaises(bridge.Refused) as caught:
                bridge._worktree(root, trees, files)
            self.assertEqual(caught.exception.reason, 'verifier_worktree_path_mismatch')
            extra.unlink()
            source.unlink()
            with self.assertRaises(bridge.Refused) as caught:
                bridge._worktree(root, trees, files)
            self.assertEqual(caught.exception.reason, 'verifier_worktree_path_mismatch')


@unittest.skipUnless(ENGINE, 'external pinned public AOE2_sim checkout not specified')
class PublicReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.engine = Path(ENGINE).resolve()
        # Check revision before even generating public fixtures.
        bridge._engine(cls.engine)
        result = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', GENERATE,
                                 str(cls.engine), str(cls.root)], cwd=cls.engine,
                                capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(result.stderr)
        cls.host = json.loads((cls.root / 'host.json').read_text())

    def request(self, *names, fork=False, items=None):
        return dict(schema=bridge.REQUEST, salt='public-validation-salt', fork=fork,
                    items=deepcopy([self.host[n] for n in names] if items is None else items))

    def review(self, *names, fork=False, items=None, expected='MATCH'):
        result = bridge.review(self.engine, self.request(*names, fork=fork, items=items))
        self.assertEqual(result.report['status'], expected, result.report)
        self.assertIs(result.report['training_eligible'], False)
        self.assertIsNone(result.report['legal_menu'])
        self.assertIs(result.report['labels_generated'], False)
        self.assertIs(result.report['dataset_generated'], False)
        self.assertEqual(result.report['engine_revision'], bridge.ENGINE_REVISION)
        self.assertEqual(result.report['engine_tree'], bridge.ENGINE_TREE)
        self.assertEqual(result.report['required_played_history_version'], 2)
        if expected != 'MATCH':
            self.assertEqual(result.frames, ())
        else:
            self.assertIs(result.report['replay_verified'], True)
            self.assertEqual(len(result.frames), len(result.report['items']))
            self.assertTrue(all(len(f) == 38 for f in result.frames))
        return result

    @staticmethod
    def raid(seed, mirror):
        return [f'raid{seed}-{int(mirror)}-{i}' for i in range(3)]

    def test_real_decided_fork_and_mirrored_fork(self):
        all_frames = []
        for mirror in (False, True):
            result = self.review(*self.raid(29, mirror), fork=True)
            report, fork = result.report, result.report['fork']
            self.assertEqual((fork['seat'], fork['tick'], fork['refusals']),
                             (2 if mirror else 1, 4, []))
            self.assertTrue(all(b['terminal']['decided'] for b in fork['branches']))
            self.assertEqual([[p['cost'] for p in b['payments'] if p['status'] == 'paid']
                              for b in fork['branches']], [[[60, 0, 20, 0]], [[35, 25, 0, 0]], []])
            self.assertEqual(len({r['selected']['view_sha256'] for r in report['items']}), 1)
            self.assertEqual(len({r['identity']['match'] for r in report['items']}), 3)
            self.assertEqual(len(set(result.frames)), 1)
            # Real differing payments alone do not imply differing outcomes or
            # usable Q labels. In this scene all three actually have one winner.
            self.assertEqual(len({tuple(b['terminal']['winners']) for b in fork['branches']}), 1)
            all_frames.extend(result.frames)
        joined = self.review(*self.raid(29, False), *self.raid(29, True))
        self.assertEqual(joined.frames, tuple(all_frames))
        self.assertEqual(joined.report['bot_grouping']['families'], 1)
        self.assertEqual(joined.report['bot_grouping']['matches'], 6)

    def test_two_other_real_equal_views_different_recordings_and_future(self):
        for mirror in (False, True):
            names = self.raid(31, mirror)
            result = self.review(*names)
            rows = result.report['items']
            self.assertEqual(len({r['identity']['match'] for r in rows}), 3)
            self.assertEqual(len({r['selected']['view_sha256'] for r in rows}), 1)
            self.assertEqual(len(set(result.frames)), 1)
            self.assertGreater(len({r['referee_audit']['terminal']['status'] for r in rows}), 1)
            self.assertIn('terminal_timeout', rows[0]['referee_audit']['seats'][str(2 if mirror else 1)]['value'])
            denied = self.review(*names, fork=True, expected='REFUSED')
            self.assertIs(denied.report['replay_verified'], True)
            self.assertIn('fork_undecided', denied.report['group_refusals'])

    def test_versioned_played_history_dedup_separate_from_raw_fork_ancestry(self):
        names = ('history-a', 'history-b', 'history-c')
        individual = [self.review(name) for name in names]
        rows = [r.report['items'][0] for r in individual]
        self.assertEqual({r['identity']['played_history_version'] for r in rows}, {2})
        self.assertEqual(len({r['identity']['match'] for r in rows}), 3)
        self.assertGreater(len({r['identity']['root'] for r in rows}), 1)
        self.assertEqual(len({r['identity']['final_state'] for r in rows}), 3)
        self.assertEqual(len({r['identity']['played_history'] for r in rows}), 1)
        self.assertEqual(len({r['selected']['view_sha256'] for r in rows}), 1)
        self.assertEqual(len({r.frames[0] for r in individual}), 1)
        self.assertEqual({r['referee_audit']['terminal']['tick'] for r in rows}, {5})
        joined = self.review(*names, expected='REFUSED').report
        self.assertTrue(joined['replay_verified'])
        self.assertEqual(joined['group_refusals'], ['match_duplicate'])
        self.assertEqual([r['replay'] for r in joined['items']], ['MATCH']*3)
        self.assertEqual([r['refusals'] for r in joined['links']], [['match_duplicate']]*3)
        fork = self.review(*names, fork=True, expected='REFUSED').report
        self.assertIn('match_duplicate', fork['group_refusals'])
        self.assertIn('fork_incomparable', fork['group_refusals'])
        # Actually using a different cadence is not a duplicate, even when
        # the target decision is the same initial seat View.
        distinct = self.review('history-a', 'history-real-cadence')
        rows = distinct.report['items']
        self.assertEqual([r['referee_audit']['terminal']['tick'] for r in rows], [5, 9])
        self.assertNotEqual(rows[0]['identity']['played_history'], rows[1]['identity']['played_history'])
        self.assertEqual(distinct.frames[0], distinct.frames[1])

    def test_same_facts_do_not_prove_controlled_continuation(self):
        # The first intervention and subsequent commands are independently
        # replayed facts. Only an unchanged continuation is a comparison.
        positive = self.review('continuation-paid', 'continuation-held', fork=True)
        self.assertEqual(positive.report['fork']['refusals'], [])
        self.assertEqual(len(set(positive.frames)), 1)
        self.assertEqual([[p['cost'] for p in b['payments'] if p['status'] == 'paid']
                          for b in positive.report['fork']['branches']], [[[60, 0, 20, 0]], []])
        actual = self.review('continuation-paid', 'continuation-confounded')
        self.assertEqual(len(set(actual.frames)), 1)
        self.assertEqual([i['referee_audit']['terminal']['winners'] for i in actual.report['items']],
                         [[1], [2]])
        self.assertEqual(len({i['identity']['match'] for i in actual.report['items']}), 2)
        denied = self.review('continuation-paid', 'continuation-confounded',
                             fork=True, expected='REFUSED').report
        self.assertTrue(denied['replay_verified'])
        self.assertEqual(denied['group_refusals'], ['fork_continuation_unverified'])
        self.assertEqual([r['replay'] for r in denied['items']], ['MATCH', 'MATCH'])

    def test_equal_actual_debit_multiset_and_removed_site(self):
        actual = self.review('order-a', 'order-b')
        rows = actual.report['items']
        self.assertNotEqual(rows[0]['identity']['played_history'], rows[1]['identity']['played_history'])
        self.assertEqual(len(set(actual.frames)), 1)
        denied = self.review('order-a', 'order-b', fork=True, expected='REFUSED').report
        self.assertTrue(denied['replay_verified'])
        self.assertEqual(denied['group_refusals'], ['fork_no_executed_difference'])
        self.assertEqual([[p['cost'] for p in b['payments']] for b in denied['fork']['branches']],
                         [[[60, 0, 20, 0], [0, 25, 0, 0]], [[0, 25, 0, 0], [60, 0, 20, 0]]])
        loss = self.review('lost-site').report['items'][0]['referee_audit']
        payment, = loss['selected']['payments']
        self.assertEqual((payment['cost'], payment['lost'], payment['completed'], payment['refund']),
                         ([0, 25, 0, 0], loss['terminal']['tick'], None, None))

    def test_payment_actual_debit_refund_rejection_and_truncation(self):
        row = self.review('refund').report['items'][0]
        audit = row['referee_audit']
        train, build = audit['selected']['payments']
        self.assertTrue(row['reconciliation'])
        self.assertEqual(train['cost'], [60, 0, 20, 0])
        self.assertEqual(train['refund'], {'tick': 4, 'amount': [60, 0, 20, 0]})
        self.assertEqual(build['cost'], [0, 25, 0, 0])
        self.assertIn('terminal_truncated', audit['seats']['1']['value'])
        rejected = self.review('rejected').report['items'][0]['referee_audit']['selected']
        self.assertEqual(rejected['payments'], [{'status': 'not_charged'}])
        self.assertEqual(rejected['receipts'][0]['reason'], 'locked')
        self.assertIn('order_rejected', rejected['refusals'])

    def test_declared_diagnostic_and_hidden_origins_keep_refusals(self):
        row = self.review('diagnostic').report['items'][0]['referee_audit']
        codes = {'hidden_information', 'assisted_dispatch', 'simulation_approximate',
                 'script_diagnostic'}
        self.assertTrue(codes.issubset(row['selected']['refusals']))
        self.assertTrue(all(codes.issubset(x['value']) for x in row['seats'].values()))

    def test_real_encoder_invocation_contains_only_the_selected_typed_view_and_rules(self):
        # Exercise precisely the same worker code with a spy wrapping (not
        # replacing) the original encoder. The spy lives with the new engine
        # in a separate process; the old sim import is never replaced here.
        runner = r"""
import sys, json
from pathlib import Path
from dataclasses import asdict
engine, bot = sys.argv[1:3]
sys.path[:0] = [engine, bot]
from sim.model import View
from tools import rl_training_eligibility as rl
from training.loop import sim_evidence, observation
original = observation.frame
seen = []
def probe(*args, **kwargs):
    assert len(args) == 2 and not kwargs
    view, rules = args
    # Public endgame scenes legitimately return the engine's SystemsView
    # subclass. Do not substitute a dict or reject a genuine seat View.
    assert isinstance(view, View) and type(view).__module__ == 'sim.model'
    assert rules.fingerprint == sim_evidence.PUBLIC_RULES
    plain = asdict(view)
    assert not {'match','root','family','seed','rows','terminal','payments',
                'played_history', 'played_history_version', 'final_state',
                'referee','winners','orders'} & plain.keys()
    seen.append([view.owner, view.tick, rl.digest(plain)])
    return original(*args, **kwargs)
observation.frame = probe
sim_evidence._worker(Path(engine))
print(json.dumps(seen), file=sys.stderr)
"""
        for names, seat, tick in ((self.raid(31, False), 1, 4), (self.raid(31, True), 2, 4),
                                  (('continuation-paid', 'continuation-confounded'), 1, 0)):
            request = self.request(*names)
            proc = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', runner,
                                   str(self.engine), str(bridge.PROJECT)], cwd=self.engine,
                                  input=json.dumps(request), capture_output=True,
                                  text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result, seen = json.loads(proc.stdout), json.loads(proc.stderr)
            self.assertEqual(result['report']['status'], 'MATCH', result['report'])
            self.assertEqual(len(seen), len(names))
            self.assertTrue(all(x[:2] == [seat, tick] for x in seen))
            self.assertEqual([x[2] for x in seen],
                             [x['selected']['view_sha256'] for x in result['report']['items']])
            self.assertEqual(len({tuple(x) for x in seen}), 1)
            self.assertEqual(len({tuple(x) for x in result['frames']}), 1)
            self.assertEqual(len({x['identity']['match'] for x in result['report']['items']}), len(names))
            self.assertGreater(len({(x['referee_audit']['terminal']['status'],
                                    tuple(x['referee_audit']['terminal']['winners']))
                                    for x in result['report']['items']}), 1)

    def test_clock_result_not_natural_even_win_or_draw_resignation_is_decided(self):
        for n in (0, 1):
            names = [f'clock-{n}-{i}' for i in range(3)]
            result = self.review(*names)
            audits = [r['referee_audit'] for r in result.report['items']]
            for a in audits[:2]:
                self.assertEqual(a['terminal']['status'], 'win' if n == 0 else 'draw')
                self.assertIs(a['terminal']['decided'], False)
                self.assertIn('terminal_timeout', a['seats']['1']['value'])
            self.assertEqual(audits[2]['terminal']['reason'], 'resign')
            self.assertIs(audits[2]['terminal']['decided'], True)
            self.assertEqual(audits[2]['seats']['1']['value'], [])
            self.assertEqual(len(set(result.frames)), 1)
            result = self.review(*names, fork=True, expected='REFUSED')
            self.assertIn('fork_undecided', result.report['group_refusals'])
            self.assertIn('fork_continuation_unverified', result.report['group_refusals'])

    def test_missing_host_identity_wrong_revision_seat_tick_and_origin(self):
        for omission, reason in [('family', 'trusted_family_missing'),
                                 ('origins', 'trusted_origins_missing')]:
            req = self.request('refund')
            del req['items'][0][omission]
            report = bridge.review(self.engine, req).report
            self.assertEqual((report['status'], report['reason']), ('BLOCKED', reason))
        result = bridge.review(bridge.PROJECT, self.request('refund'))
        # A wrong repository can now be rejected even earlier by the stricter
        # repository-layout/config preflight; it never executes the verifier.
        self.assertEqual(result.report['status'], 'BLOCKED')
        self.assertEqual(result.frames, ())
        for field, value, reason in [('seat', 3, 'wrong_seat'), ('tick', 1, 'wrong_decision_tick')]:
            item = dict(self.host['refund'], **{field: value})
            result = self.review(items=[item], expected='INVALID')
            self.assertEqual(result.report['reason'], reason)
            self.assertIs(result.report['replay_verified'], True)
        missing = self.review('unattributed', expected='BLOCKED')
        self.assertEqual(missing.report['reason'], 'trusted_origin_missing')
        self.assertIs(missing.report['replay_verified'], True)
        req = self.request('refund')
        req['items'][0]['origins']['1']['controller'] = '0' * 64
        self.review(items=req['items'], expected='MISMATCH')
        self.review(items=[dict(self.host['refund'], family='not-host-family')], expected='MISMATCH')

    def test_installed_git_inspection_uses_bound_paths_and_no_replacements(self):
        inspection = bridge._GitInspection(self.engine)
        with patch.object(bridge.subprocess, 'check_output', return_value=b'ok') as command:
            self.assertEqual(inspection.call('rev-parse', 'HEAD'), b'ok')
            args, kwargs = command.call_args
            argv = args[0]
            self.assertIn('--no-replace-objects', argv)
            self.assertIn('--git-dir=' + str(self.engine / '.git'), argv)
            self.assertIn('--work-tree=' + str(self.engine), argv)
            self.assertEqual(kwargs['cwd'], self.engine)
            self.assertEqual(kwargs['env']['GIT_CONFIG_GLOBAL'], os.devnull)
            self.assertEqual(kwargs['env']['GIT_NO_REPLACE_OBJECTS'], '1')
            self.assertNotIn('HOME', kwargs['env'])
            self.assertNotIn('GIT_DIR', kwargs['env'])
        # Actual public clone is independently inspected; this includes all
        # fixed tree objects, paths, content and index, without altering it.
        self.assertEqual(bridge._engine(self.engine), self.engine)

    def test_family_conflict_of_fully_verified_records_and_wrong_fork_selection(self):
        collision = self.review('raid29-0-0', 'alias', expected='REFUSED')
        self.assertIs(collision.report['replay_verified'], True)
        self.assertIn('opening_crosses_families', collision.report['group_refusals'])
        self.assertIn('match_duplicate', collision.report['group_refusals'])
        self.assertIn('bot_partition_refused', collision.report['group_refusals'])
        items = self.request(*self.raid(29, False))['items']
        items[0]['tick'] = 0
        result = self.review(items=items, fork=True, expected='REFUSED')
        self.assertIn('selection_not_fork', result.report['group_refusals'])

    def test_resealed_tampering_not_a_replay_match(self):
        item = self.host['refund']
        for name in ('hidden-view', 'other-seat', 'payment', 'winner', 'permission', 'played-history'):
            with self.subTest(name=name), TemporaryDirectory() as d:
                dest = Path(d) / 'export'
                shutil.copytree(item['evidence'], dest)
                paths = {k: dest / k for k in ('inputs-seat1.json', 'inputs-seat2.json', 'referee.json')}
                payloads = {k: json.loads(p.read_text())['payload'] for k, p in paths.items()}
                first = payloads['inputs-seat1.json']
                ref = payloads['referee.json']
                if name == 'hidden-view':
                    first['rows'][0]['view']['opponent_stock'] = [999, 999, 999, 999]
                elif name == 'other-seat':
                    first['rows'][0]['view'] = payloads['inputs-seat2.json']['rows'][0]['view']
                elif name == 'payment':
                    ref['turns'][0]['seats']['1']['payments'][0]['cost'][0] = 1
                elif name == 'winner':
                    ref['terminal'].update(status='win', winners=[1], decided=True, reason='conquest')
                elif name == 'permission':
                    ref['training_eligible'] = True
                else:
                    ref['played_history'] = '0' * 64
                ref['inputs']['1'] = seal(paths['inputs-seat1.json'], first)
                seal(paths['referee.json'], ref)
                result = self.review(items=[dict(item, evidence=str(dest))], expected='MISMATCH')
                self.assertEqual(result.report['reason'], 'evidence_replay_mismatch')
        with TemporaryDirectory() as d:
            edited = Path(d) / 'altered.json'
            body = json.loads(Path(item['archive']).read_text())['payload']
            body['frames'][0]['orders']['1'] = []
            seal(edited, body)
            result = self.review(items=[dict(item, archive=str(edited))], expected='INVALID')
            self.assertFalse(result.report['replay_verified'])

    def test_old_history_evidence_must_be_reexported_and_verified(self):
        item = self.host['history-a']
        for version in ('missing', 1, '2', True, None):
            with self.subTest(version=version), TemporaryDirectory() as d:
                dest = Path(d) / 'export'
                shutil.copytree(item['evidence'], dest)
                path = dest / 'referee.json'
                ref = json.loads(path.read_text())['payload']
                if version == 'missing':
                    ref.pop('played_history_version')  # an unversioned/old history
                    ref['played_history'] = ref['final_state']
                else:
                    ref['played_history_version'] = version
                seal(path, ref)
                result = self.review(items=[dict(item, evidence=str(dest))], expected='MISMATCH')
                self.assertEqual(result.report['reason'], 'evidence_reexport_required')
                self.assertFalse(result.report['replay_verified'])
        # Original archive; the real current export (not a synthesized v2 marker)
        # passes complete verification with the independent host declaration.
        current = self.review('history-a')
        self.assertEqual(current.report['items'][0]['identity']['played_history_version'], 2)

    @unittest.skipUnless(LEGACY, 'exact old public simulator checkout not provided')
    def test_actual_unversioned_export_and_reexport_of_the_same_archive(self):
        # This is a separate trusted PUBLIC fixture checkout, not a fallback
        # verifier used by the adapter. The bridge must refuse to execute it.
        old = Path(LEGACY).resolve()
        inspection = bridge._GitInspection(old)
        bridge._no_replacements(inspection)
        self.assertEqual(inspection.call('rev-parse', 'HEAD').decode().strip(), LEGACY_REVISION)
        self.assertEqual(inspection.call('rev-parse', 'HEAD^{tree}').decode().strip(), LEGACY_TREE)
        self.assertFalse(inspection.call('status', '--porcelain=v1', '-z',
                                        '--untracked-files=all', '--ignored=matching'))
        names = ('history-a', 'history-b')
        original = self.request(*names)['items']
        rejected = bridge.review(old, self.request(*names))
        self.assertEqual((rejected.report['status'], rejected.report['reason']),
                         ('BLOCKED', 'verifier_revision_mismatch'))
        self.assertEqual(rejected.frames, ())

        # The very same archived bytes are passed to both official tools in
        # separate isolated processes. Each writes and verifies its own actual
        # export; no synthesized legacy fields or edited v2 marker.
        runner = r"""
import sys,json
from pathlib import Path
engine, destination = map(Path, sys.argv[1:3])
sys.path.insert(0, str(engine))
from tools import rl_training_eligibility as rl
assert Path(rl.__file__).resolve() == engine/'tools/rl_training_eligibility.py'
rows = []
for i,item in enumerate(json.load(sys.stdin)):
    blob = Path(item['archive']).read_bytes()
    opts = dict(family=item['family'], origins=item['origins'])
    rl.write(rl.export(blob, **opts), destination/str(i))
    evidence = rl.load(destination/str(i))
    assert not rl.verify(evidence, blob, **opts)
    rows.append(evidence['referee'])
print(json.dumps(dict(links=rl.audit_set(rows), engine=rl.engine_fingerprint())))
"""
        with TemporaryDirectory() as d:
            root = Path(d)
            exports, results = [], []
            for name, engine in (('old', old), ('current', self.engine)):
                dest = root/name
                dest.mkdir()
                proc = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', runner,
                                       str(engine), str(dest)], cwd=engine,
                                      input=json.dumps(original), capture_output=True,
                                      text=True, timeout=60)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                results.append(json.loads(proc.stdout))
                exports.append([dict(item, evidence=str(dest/str(i))) for i,item in enumerate(original)])
            self.assertEqual([r['engine'] for r in results], [R3_KERNEL, bridge.ENGINE_KERNEL])
            self.assertEqual([link['refusals'] for link in results[0]['links']], [[], []])
            self.assertEqual([link['refusals'] for link in results[1]['links']],
                             [['match_duplicate'], ['match_duplicate']])
            for name, older, fresh in zip(names, *exports, strict=True):
                a, b = (Path(i['evidence']) for i in (older, fresh))
                old_ref, new_ref = (json.loads((p/'referee.json').read_text())['payload'] for p in (a,b))
                self.assertEqual(old_ref['schema'], new_ref['schema'])
                self.assertNotEqual(old_ref['engine'], new_ref['engine'])
                self.assertNotIn('played_history_version', old_ref)
                self.assertEqual(new_ref['played_history_version'], 2)
                for field in ('match', 'root', 'opening', 'final_state', 'inputs'):
                    self.assertEqual(old_ref[field], new_ref[field])
                for seat in new_ref['inputs']:
                    filename = f'inputs-seat{seat}.json'
                    self.assertEqual((a/filename).read_bytes(), (b/filename).read_bytes())
                invalid = self.review(items=[older], expected='MISMATCH')
                self.assertEqual(invalid.report['reason'], 'evidence_reexport_required')
                self.assertFalse(invalid.report['replay_verified'])
                actual = self.review(items=[fresh])
                self.assertEqual(actual.frames, self.review(name).frames)
            for fork in (False, True):
                invalid = self.review(items=exports[0], fork=fork, expected='MISMATCH')
                self.assertEqual(invalid.report['reason'], 'evidence_reexport_required')
                actual = self.review(items=exports[1], fork=fork, expected='REFUSED')
                self.assertTrue(actual.report['replay_verified'])
                self.assertIn('match_duplicate', actual.report['group_refusals'])
            missing = self.review(items=[dict(exports[1][0], archive=str(root/'missing.json'))],
                                  expected='BLOCKED')
            self.assertFalse(missing.report['replay_verified'])
            self.assertEqual(missing.report['reason'], 'archive_or_evidence_missing')

    def test_classified_damage_stays_on_the_referee_side(self):
        """The new event field is real, replays exactly and never becomes an input."""
        self.assertEqual(set(self.host['missile']['splash']), {False})
        self.assertEqual(set(self.host['area']['splash']), {False, True})
        for name in ('missile', 'area'):
            item = {k: v for k, v in self.host[name].items() if k != 'splash'}
            result = self.review(items=[item])
            self.assertNotIn('splash', (Path(item['evidence'])/'inputs-seat1.json').read_text())
            self.assertNotIn('splash', json.dumps(result.report))

    def test_paid_unit_is_followed_to_its_completion(self):
        report = self.review(*self.raid(29, False), fork=True).report
        first, second, held = (b['payments'] for b in report['fork']['branches'])
        self.assertEqual(held, [])
        for payment, in (first, second):
            self.assertGreater(payment['completed'], payment['tick'])
            self.assertEqual((payment['refund'], payment['lost']), (None, None))

    def test_cli_returns_only_referee_status_no_feature_or_training_artifact(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'trusted-host.json'
            path.write_text(json.dumps(self.request('refund')), encoding='utf8')
            args = [sys.executable, '-B', '-m', 'training.loop.sim_evidence',
                    '--engine', str(self.engine), '--request', str(path)]
            proc = subprocess.run(args, cwd=bridge.PROJECT, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report['status'], 'MATCH')
            self.assertNotIn('frames', report)
            self.assertFalse(report['training_eligible'])
            self.assertEqual(list(Path(d).iterdir()), [path])
            req = self.request('refund')
            del req['items'][0]['family']
            path.write_text(json.dumps(req), encoding='utf8')
            proc = subprocess.run(args, cwd=bridge.PROJECT, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 3)
            self.assertEqual(json.loads(proc.stdout)['reason'], 'trusted_family_missing')
            path.write_text(json.dumps(self.request('history-a', 'history-b')), encoding='utf8')
            proc = subprocess.run(args, cwd=bridge.PROJECT, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 3)
            report = json.loads(proc.stdout)
            self.assertTrue(report['replay_verified'])
            self.assertEqual(report['group_refusals'], ['match_duplicate'])
            self.assertNotIn('frames', report)


@unittest.skipUnless(ENGINE and R3, 'the pinned and the previous public AOE2_sim checkout are both needed')
class PreviousEngineTests(unittest.TestCase):
    """Archives really recorded and exported by the previous pin, read by the current one."""
    INCOMPATIBLE = {'missile', 'area'}

    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.engine, cls.previous = Path(ENGINE).resolve(), Path(R3).resolve()
        bridge._engine(cls.engine)
        with patch.multiple(bridge, ENGINE_REVISION=R3_REVISION, ENGINE_TREE=R3_TREE):
            bridge._engine(cls.previous)
        (cls.root/'old').mkdir()
        isolated(GENERATE, cls.previous, cls.root/'old')
        host = json.loads((cls.root/'old'/'host.json').read_text())
        for item in host.values():
            item.pop('splash', None)
        cls.host = host
        cls.bytes = cls.contents()

    @classmethod
    def contents(cls):
        return {p.relative_to(cls.root).as_posix(): p.read_bytes()
                for p in sorted((cls.root/'old').rglob('*')) if p.is_file()}

    def tearDown(self):
        self.assertEqual(self.contents(), self.bytes)  # no old record is ever rewritten

    def review(self, items, *, fork=False):
        return bridge.review(self.engine, dict(schema=bridge.REQUEST, salt='public-validation-salt',
                                               fork=fork, items=deepcopy(items)))

    def refused(self, items, status, reason, **options):
        result = self.review(items, **options)
        self.assertEqual((result.report['status'], result.report.get('reason')), (status, reason))
        self.assertFalse(result.report['replay_verified'])
        self.assertFalse(result.report['training_eligible'])
        self.assertEqual(result.frames, ())

    def test_each_engine_reads_its_own_export_and_compatible_archives_can_move(self):
        old = json.loads(isolated(VERIFY, self.previous, data=json.dumps(self.host)))
        self.assertEqual((old['engine'], set(old['results'].values())), (R3_KERNEL, {'MATCH'}))
        with TemporaryDirectory() as d:
            fresh = json.loads(isolated(VERIFY, self.engine, d, data=json.dumps(self.host)))
            self.assertEqual(fresh['engine'], bridge.ENGINE_KERNEL)
            refused = {k for k, v in fresh['results'].items() if v != 'EXPORTED'}
            self.assertEqual(refused, self.INCOMPATIBLE)
            self.assertEqual({p.name for p in Path(d).iterdir()}, set(self.host)-self.INCOMPATIBLE)
            moved = {k: dict(v, evidence=str(Path(d)/k)) for k, v in self.host.items() if k not in refused}
            for name, item in moved.items():
                a, b = (Path(i['evidence']) for i in (self.host[name], item))
                seats = sorted(p.name for p in a.glob('inputs-*'))
                self.assertEqual(len(seats), 2)
                for file in seats:  # both players saw the same game on both engines
                    self.assertEqual((a/file).read_bytes(), (b/file).read_bytes())
                before, after = (json.loads((p/'referee.json').read_text())['payload'] for p in (a, b))
                self.assertEqual({k for k in before.keys() | after.keys() if before.get(k) != after.get(k)},
                                 {'engine', 'played_history'})
            self.assertEqual(self.review([moved['refund'], moved['missile-quiet']]).report['status'], 'MATCH')
            raid = [f'raid29-1-{i}' for i in range(3)]
            result = self.review([moved[n] for n in raid], fork=True)
            self.assertEqual((result.report['status'], result.report['fork']['seat']), ('MATCH', 2))
            # One old export is enough to stop a group. The old archive itself was fine.
            self.refused([moved[raid[0]], self.host[raid[1]]], 'MISMATCH', 'evidence_reexport_required')
        for name in ('refund', 'history-a', 'area-quiet'):
            self.refused([self.host[name]], 'MISMATCH', 'evidence_reexport_required')
        self.refused([self.host[n] for n in raid], 'MISMATCH', 'evidence_reexport_required', fork=True)
        # The previous checkout is never accepted as a fallback verifier.
        denied = bridge.review(self.previous, dict(schema=bridge.REQUEST, salt='s', fork=False,
                                                   items=[self.host['refund']]))
        self.assertEqual(denied.report['reason'], 'verifier_revision_mismatch')

    def test_unclassified_damage_goes_back_to_its_original_engine(self):
        for name in sorted(self.INCOMPATIBLE):
            with self.subTest(name), TemporaryDirectory() as d:
                item = self.host[name]
                self.refused([item], 'MISMATCH', 'original_engine_required')
                # Renaming the kernel in the export does not make the archive replay.
                forged = Path(d)/'export'
                shutil.copytree(item['evidence'], forged)
                referee = json.loads((forged/'referee.json').read_text())['payload']
                seal(forged/'referee.json', dict(referee, engine=bridge.ENGINE_KERNEL))
                self.refused([dict(item, evidence=str(forged))], 'INVALID', 'invalid_archive_or_evidence')
        with TemporaryDirectory() as d:
            forged = Path(d)/'export'
            shutil.copytree(self.host['refund']['evidence'], forged)
            referee = json.loads((forged/'referee.json').read_text())['payload']
            seal(forged/'referee.json', dict(referee, engine=bridge.ENGINE_KERNEL))
            self.refused([dict(self.host['refund'], evidence=str(forged))], 'MISMATCH', 'evidence_replay_mismatch')

    def test_upgraded_automatic_rank_stays_with_its_original_engine(self):
        with TemporaryDirectory() as d:
            path = Path(d).resolve()/'rank.json'
            self.assertEqual(isolated(RANK, self.previous, path, 'record').strip(), 'MATCH')
            blob = path.read_bytes()
            self.assertIn('replay mismatch at initial', isolated(RANK, self.engine, path, 'verify'))
            # The adapter never even replays it: neither its rules nor its factory are public ones.
            item = dict(self.host['refund'], archive=str(path), evidence=str(path.with_suffix('')),
                        family='public-rank-67')
            self.refused([item], 'BLOCKED', 'public_reference_rules_required')
            self.assertEqual(path.read_bytes(), blob)


if __name__ == '__main__':
    unittest.main()
