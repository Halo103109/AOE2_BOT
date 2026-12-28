"""Linux-only public archive checks, including the real gated process launch. Never loads an engine."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

if sys.platform == 'linux':
    from continuity.source import Prefix
    from referee_trends import ROLES, dispatch, paired
    from tests import test_continuity as toy
    from tests.test_referee_trends import cache_result, invoke
    from tests.test_referee_trends_ready import short_tape
    from training.loop import archive
    from training.loop.protocol import digest, sealed
    from training.referee_data import batches, replay

    class ApprovedArchives(toy.ToyArchives):
        families = 8
        builder = staticmethod(short_tape)

        def setUp(self):
            self.enterContext(patch.object(toy, 'toy_game', self.builder))
            super().setUp()
            self.enterContext(redirect_stderr(io.StringIO()))
            self.enterContext(patch.object(replay, 'extract', side_effect=AssertionError('no simulator allowed')))
            self.enterContext(patch.object(dispatch.Host, 'slots', return_value=1))
            self.cache = batches.Cache(self.root/'measured', 'v4')
            self.args = ['measure', str(self.new), '--cache', str(self.cache.root)]
            for split, role in ROLES.items():
                prefix = Prefix(self.new, role, self.families)
                self.args.extend(['--'+split, digest(prefix.review())])
                if split == 'train':
                    self.first = prefix
            self.run_one = [*self.args, '--benchmark', '--engine', str(self.root/'no-engine')]

    class InconsistentArchives(ApprovedArchives):
        @staticmethod
        def builder(frozen, job):
            s, e, stored = short_tape(frozen, job)
            if frozen.version == 'v4' and job['opponent'] == 'range-pressure':
                # Seal an internally inconsistent trace. All normal prefix proofs, tape
                # hashes and summary counts agree, but an active seat owes one more row.
                e['decisions'] = [r for r in e['decisions'] if (r['tick'], r['seat']) != (1200, job['against'])]
                s['opponent']['decisions'] -= 1
                body = e['snapshot']['body']
                body['tape'][-1]['decisions'] = digest(e['decisions'][-1:])
                e['snapshot'] = sealed(body)
                for task in ('value', 'clone'):
                    if task in stored:
                        stored[task][0][1]['receipt'] = e['snapshot']['sha256']
                s.update(evidence=digest(e), recording=digest(stored))
            return s, e, stored

        def test_signed_missing_active_seat_never_dispatches(self):
            with patch.object(dispatch.Host, 'start', side_effect=AssertionError('no dispatch')):
                code, held = invoke(*self.run_one)
            self.assertEqual((code, held['status'], held['parents_replayed'], held['attempts']),
                             (3, 'BLOCKED', 0, []), held)
            self.assertRegex(held['reason'], r'invalid-seat-evidence/train/\d+: missing or unexpected decision seat')
            self.assertIsNone(held['evidence'])

    class BoundArchives(ApprovedArchives):
        def test_native_input_seals_descriptor_lock_and_real_gated_process(self):
            code, plan = invoke(*self.args)
            self.assertEqual((code, plan.get('missing')), (3, 96), plan)
            for split, coverage in plan['observation_coverage'].items():
                self.assertEqual(plan['missing_positions'][split], list(range(1, 33)))
                self.assertEqual((coverage['paired_decisions'], coverage['single_seat_decisions'],
                                  coverage['seat_rows']), (112, 16, 240))
                self.assertEqual(len(coverage['asymmetric_parents']), 16)
                self.assertFalse(coverage['global_frames'])
            self.assertFalse(self.cache.root.exists())
            record, summary, doc, _ = self.first.game(self.first.jobs[0])
            self.assertEqual(plan['first_missing']['snapshot'], record['snapshot'])
            # The dispatched script only checks its transport and refuses the invented game.
            stub = self.root/'software_only.py'
            stub.write_text(
                "import gzip, json, pathlib, sys\n"
                "assert sys.argv[1]=='export' and '--batch' in sys.argv\n"
                "p=pathlib.Path(sys.argv[sys.argv.index('--request')+1])\n"
                "r=json.loads(p.read_bytes())\n"
                "assert r['version']=='v4' and not r['fixture'] and 'seal' not in r\n"
                "item,=r['items']\n"
                "with gzip.open(p.parent/item['recording']) as f: s=json.load(f)\n"
                f"assert item['sha256']==s['sha256']=={record['snapshot']!r}\n"
                "assert 'branches' not in s['body'] and not any(f['forced'] for f in s['body']['tape'])\n"
                "print(json.dumps({'status':'BLOCKED','reason':'public transport checked'}))\n"
                "sys.exit(3)\n", encoding='utf8')
            with patch.object(dispatch, 'EXPORT', stub):
                code, failed = invoke(*self.run_one)
            self.assertEqual((code, failed.get('parents_replayed')), (3, 0), failed)
            self.assertEqual(failed['attempts'][0]['error'], 'public transport checked', failed)
            self.assertFalse(any((self.cache.root/'games').iterdir()))
            self.assertFalse(list(self.cache.root.rglob('snapshot.json.gz')))
            with patch.object(dispatch.Host, 'start', side_effect=AssertionError('no second dispatch')):
                options = SimpleNamespace(cache=self.cache.root, study=self.new, engine=self.root/'no-engine')
                with dispatch.Host(options, True):
                    self.assertEqual(invoke(*self.run_one)[0], 3)
                code, wrong = invoke(*self.run_one, '--calibration', digest('another approval'))
                self.assertEqual(code, 3)
                self.assertIn('acceptance digest', wrong['reason'])
                key = self.cache.identity(dict(family=record['family'], sha256=record['snapshot']),
                                          salt=self.first.frozen.salt, fixture=False)
                game = paired.parent(self.first.jobs[0], summary, doc, hz=2, period=15)
                path = self.cache.path(key)
                archive.write(path, dict(identity=key, result=cache_result(game, record, self.first.frozen)))
                code, reused = invoke(*self.run_one)
                self.assertEqual((code, reused['missing'], reused['attempts']), (3, 95, []))
                self.assertEqual(reused['observation_coverage'], plan['observation_coverage'])
                path.write_bytes(b'broken')
                self.assertEqual(invoke(*self.run_one)[0], 3)
                self.assertEqual(path.read_bytes(), b'broken')
                path.unlink()
                path.symlink_to(self.new/'protocol.json.gz')
                self.assertEqual(invoke(*self.run_one)[0], 3)

        def test_forbid_data_overlap_and_symbolic_link(self):
            with patch.object(dispatch.Host, 'start', side_effect=AssertionError('no dispatch')):
                for target in [self.new/'cache', self.new.parent/'other', self.root]:
                    code, r = invoke(*self.run_one, '--cache', str(target))
                    self.assertEqual(code, 3)
                    self.assertIn('overlaps', r['reason'])
                self.cache.root.symlink_to(self.new)
                self.assertEqual(invoke(*self.run_one)[0], 3)
