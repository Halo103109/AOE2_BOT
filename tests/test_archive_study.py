"""Archive fixtures use inert bytes. No checkpoints or notebooks are evaluated."""
from contextlib import redirect_stdout
from base64 import b64encode
from hashlib import sha256
from html import escape
from io import StringIO
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from tools import archive_study as archive


def stamp(data):
    return sha256(data).hexdigest()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/'sample.zip'
        self.dest = self.root/'restored'
        self.pilot = dict(revision='c'*40, id='raid-pilot', files={'training/source.py': stamp(b'pilot')})
        patcher = patch.object(archive, 'PILOT', self.pilot)
        patcher.start()
        self.addCleanup(patcher.stop)
        # Deliberately invalid models and code must survive as bytes only.
        self.files = {
            'history.bundle': b'fixture', 'environment.json': b'{"device":"private"}',
            'project/training/studies.json': archive.encoded([dict(
                id='evolution-v1', seeds=[11, 12], revision='1'*40,
                files={'training/fitness.py': stamp(b'opaque')})]),
            'project/experiments/colab-runs.json': archive.encoded({
                'evolution-v1': dict(revision='1'*40, archive_sha256=stamp(b'payload'))}),
            'frozen/raid-pilot/training/source.py': b'pilot',
            'frozen/evolution-v1/training/fitness.py': b'opaque',
            'project/build/colab/evolution-v1.zip': b'payload',
            'project/build/study-inputs/example/private.ipynb': b'raise Exception("not executable")',
            'project/build/study-inputs/example/private.pt': b'not a pickle',
        }

    def make(self, *, wrong_digest=False, symlink=False):
        files = {k: dict(bytes=len(v), sha256=stamp(v)) for k, v in self.files.items()}
        if wrong_digest:
            files['environment.json']['sha256'] = 'f'*64
        manifest = dict(format=archive.FORMAT, revision='a'*40, files=files)
        with ZipFile(self.path, 'w') as z:
            for name, data in self.files.items():
                z.writestr(name, data)
            z.writestr(archive.INDEX, archive.encoded(manifest))
            if symlink:
                info = ZipInfo('project/link')
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(info, 'target')
        return stamp(self.path.read_bytes())

    def test_verified_restore_is_exact_private_and_exclusive(self):
        expected = self.make()
        report = archive.inspect_archive(self.path, expected)
        self.assertNotIn('private', json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertEqual(report['studies'][0]['archive'], 'missing')
        self.assertEqual(report['studies'][1]['archive'], 'matched')
        self.assertEqual(report['local']['study_inputs'], 2)
        self.assertFalse(self.dest.exists())
        self.assertEqual(archive.inspect_archive(self.path, expected, self.dest), report)
        for name, original in self.files.items():
            self.assertEqual((self.dest/name).read_bytes(), original)
        self.assertRaises(FileExistsError, archive.inspect_archive, self.path, expected, self.dest)

    def test_reject_corrupt_archive_or_source_before_restore(self):
        expected = self.make()
        self.assertRaises(ValueError, archive.inspect_archive, self.path, '0'*64, self.dest)
        self.assertRaises(ValueError, archive.inspect_archive, self.path, self.make(wrong_digest=True), self.dest)
        self.assertRaises(ValueError, archive.inspect_archive, self.path, self.make(symlink=True), self.dest)
        self.files['frozen/evolution-v1/training/fitness.py'] = b'changed'
        self.assertRaises(ValueError, archive.inspect_archive, self.path, self.make(), self.dest)
        self.assertFalse(self.dest.exists())
        self.assertNotEqual(expected, stamp(self.path.read_bytes()))

    def test_wrong_run_bytes_reported_separately_from_integrity(self):
        self.files['project/build/colab/evolution-v1.zip'] = b'newer model'
        report = archive.inspect_archive(self.path, self.make())
        self.assertEqual(report['studies'][1]['archive'], 'mismatch')

    def test_local_teachers_and_rules_are_compared_without_disclosing_inputs(self):
        self.files.update({
            'project/experiments/teachers/sources.json': archive.encoded(dict(
                official=dict(files={'ai/Promisory/units.per': stamp(b'retail')}),
                builder=dict(alpha=dict(files={'fixture.ini': stamp(b'alpha')}),
                             snapshot=dict(files={'fixture.ini': stamp(b'newer')})))),
            'project/build/teacher.json': archive.encoded(dict(sha256=stamp(b'retail'), labels=['private'])),
            'project/build/teacher-source/strategy-builder-1.0/fixture.ini': b'alpha',
            'project/build/teacher-source/strategy-builder/fixture.ini': b'wrong',
            'project/experiments/sim-data/sources.json': archive.encoded(
                dict(parser=dict(wheel='fixture.whl', sha256=stamp(b'wheel')))),
            'project/experiments/sim-data/verification.json': archive.encoded(dict(rules_sha256=stamp(b'rules'))),
            'project/build/sim-data/rules.json': b'rules',
        })
        report = archive.inspect_archive(self.path, self.make())
        self.assertTrue(report['teachers']['labels_match_origin'])
        self.assertEqual(report['teachers']['alpha']['matched'], 1)
        self.assertEqual(report['teachers']['snapshot']['mismatched'], 1)
        self.assertTrue(report['rules']['rules_match'])
        self.assertFalse(report['rules']['parser_matches'])
        self.assertNotIn('fixture', json.dumps(report))
        self.assertNotIn('private', json.dumps(report))

    def test_cli_index_is_exclusive_and_matches_verified_summary(self):
        sample = archive.inspect_archive(self.path, self.make())
        with patch.object(archive, 'ROOT', self.root), patch.object(archive, 'snapshot', return_value=sample) as run:
            with redirect_stdout(StringIO()):
                archive.main(['create', 'new-snapshot', '--index'])
            saved = self.root/'experiments/archive/new-snapshot.json'
            self.assertEqual(json.loads(saved.read_text()), sample)
            with patch('sys.stderr', StringIO()), self.assertRaises(SystemExit):
                archive.main(['create', 'new-snapshot', '--index'])
            run.assert_called_once()

    def test_windows_paths_collisions_and_off_scope_assets(self):
        for name in ('../x', 'A/../../x', '/root', 'a//b', 'a/.git/config', 'a:b',
                     r'C:\tmp\x', r'\\server\folder', 'foo/CON.txt', 'x/NUL', 'a.', 'x ', 'x/\n'):
            self.assertRaises(ValueError, archive.safe_name, name)
        for names in (('a', 'A'), ('a', 'A/file'), ('a/file', 'A')):
            self.assertRaises(ValueError, archive.validate_names, names)
        for name in ('project/../escaped', 'project/BUILD/colab/Evolution-V1.zip', 'other/data'):
            self.files[name] = b'x'
            self.assertRaises(ValueError, archive.inspect_archive, self.path, self.make(), self.dest)
            del self.files[name]
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.root/'escaped').exists())

    def test_capacity_checked_before_extraction(self):
        expected = self.make()
        for name in ('MAX_TOTAL', 'MAX_FILE', 'MAX_META', 'MEMBERS'):
            with patch.object(archive, name, 1):
                self.assertRaises(ValueError, archive.inspect_archive, self.path, expected, self.dest)
        with patch.object(archive.shutil, 'disk_usage', return_value=SimpleNamespace(free=64)):
            self.assertRaises(ValueError, archive.inspect_archive, self.path, expected, self.dest)
        self.assertFalse(self.dest.exists())

    def test_local_selection_no_backup_recursion_or_images(self):
        selected = ('AoeBotLab/ABTeacher.per', 'colab/x.zip', 'teacher.json', 'study-inputs/evo/champions.npz',
                    'study-inputs/evo/archive.pkl', 'study-inputs/evo/epochs.ckpt',
                    'study-inputs/evo/script.ipynb', 'teacher-source/fixture.xlsx')
        ignored = ('study-inputs/evo/chart.png', 'study-inputs/evo/game.aoe2record',
                   'archive-local/x.zip', 'archive-restore/project/build/colab/old.zip',
                   'personal.txt', 'unrelated/data.json', 'colab/.git/data.json')
        for name in selected+ignored:
            path = self.root/'build'/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture', encoding='utf8')
        self.assertEqual(set(archive.local_files(self.root)), {self.root/'build'/p for p in selected})
        with patch.object(archive, 'linked', side_effect=lambda p: p.name == 'colab'):
            self.assertRaises(ValueError, list, archive.local_files(self.root))

    def test_land_trials_and_local_viewers_have_narrow_scopes(self):
        # Assemble inert bytes with the project's template. Do not import the renderer or run JS.
        folder = archive.ROOT/'sim/viewer'
        template = (folder/'page.html').read_text(encoding='utf8')
        style = (folder/'viewer.css').read_text(encoding='utf8')
        js = (folder/'viewer.js').read_text(encoding='utf8')
        script_hash = b64encode(sha256(js.encode()).digest()).decode()
        recording = '{"schema":"sim.viewer.v1","mode":"arena","frames":[{}]}'
        html = (template.replace('__STYLE__', style).replace('__HASH__', script_hash)
                .replace('__SCRIPT__', js).replace('__DATA__', recording))
        mobile = ('<!doctype html><body style="margin:0;background:#101a1a">'
                  '<iframe width="390" height="880" style="border:0" srcdoc="'+escape(html)+'"></iframe>')
        approved = {
            'land/pilot-a/micro.csv': 'a,b', 'land/pilot-a/siege.csv': 'c,d',
            'land/pilot-a/report.json': '{}', 'viewer/sample.html': html,
            'viewer-check/mobile.html': mobile, 'study-inputs/test/replay.html': html,
            'study-inputs/run/source/sim/viewer/page.html': template,
            'study-inputs/run/source/sim/viewer/viewer.css': style,
            'study-inputs/run/source/profile/labels.json': '{}',
        }
        blocked = {
            'land/pilot-a/browser.py': 'print(1)', 'land/pilot-a/replay.html': html,
            'viewer/other.html': '<p>external</p>', 'viewer/extra.js': js,
            'viewer/notes.json': '{}', 'viewer-check/site.css': style,
            'viewer-check/photo.png': 'image', 'viewer-check/damaged.html': html.replace(script_hash, 'x'),
            'viewer-check/third-party.html': html.replace(recording, '<iframe src="other"></iframe>'),
            'viewer-check/nested/test.html': html, 'viewer/session/chrome/Cache/trace.json': '{}',
            'viewer-temp/trace.html': html, 'viewer-backup/trace.html': html,
            'study-inputs/demo/browser-profile/cache.json': '{}',
            'study-inputs/demo/playwright_chromiumdev_profile-c3/trace.html': html,
            'study-inputs/demo/sim/viewer/page.html': '<html>foreign</html>',
            'study-inputs/demo/sim/viewer/viewer.css': style+'@import "foreign.css";',
            'study-inputs/demo/foreign.html': 'third-party', 'study-inputs/demo/viewer.css': style,
            'teacher-source/demo.html': html, 'colab/embedded.html': html,
        }
        for name, text in {**approved, **blocked}.items():
            path = self.root/'build'/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf8')
        self.assertEqual({p.relative_to(self.root/'build').as_posix() for p in archive.local_files(self.root)},
                         set(approved))
        with patch.object(archive, 'linked', side_effect=lambda p: p.name == 'viewer-check'):
            self.assertRaises(ValueError, list, archive.local_files(self.root))

    def test_viewer_and_land_summary_contains_counts_only(self):
        for name in ('viewer/private.html', 'viewer-check/test.html', 'land/private/a.csv',
                     'land/private/report.json', 'study-inputs/private/sim/viewer/page.html',
                     'study-inputs/private/sim/viewer/viewer.css'):
            self.files['project/build/'+name] = b'private'
        result = archive.inspect_archive(self.path, self.make())
        self.assertNotIn('private', json.dumps(result))
        for key, count in dict(viewer_html=2, land_csv=1, land_reports=1, study_html=1, study_css=1).items():
            self.assertEqual(result['local'][key], count)

    def test_runtime_and_cli_paths_do_not_overwrite(self):
        with patch.object(archive, 'environment', return_value={'python': '3.11'}):
            data = archive.capture_runtime(self.root, 'evolution-01')
            self.assertEqual(json.loads(data.read_text()), {'python': '3.11'})
            self.assertRaises(FileExistsError, archive.capture_runtime, self.root, 'evolution-01')
        self.path = archive.directory(self.root, 'build/archive-local')/'demo.zip'
        expected = self.make()
        self.assertRaises(FileExistsError, archive.snapshot, self.root, 'demo')
        with patch.object(archive, 'ROOT', self.root), redirect_stdout(StringIO()) as console:
            archive.main(['restore', 'demo', 'separate', '--sha256', expected])
        self.assertEqual(json.loads(console.getvalue())['archive_sha256'], expected)
        self.assertTrue((self.root/'build/archive-restore/separate/history.bundle').exists())
