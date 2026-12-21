from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from tools import training_report as tr


def _embedded_payload(html_path: Path) -> dict:
    html = html_path.read_text(encoding='utf8')
    match = re.search(r'<script id="records" type="application/json">(.*?)</script>', html, re.S)
    if match is None:
        raise AssertionError('missing embedded records script')
    return json.loads(match.group(1))


def _fake_project_data(root: Path, calls: list[tuple[str, str]]):
    counter = 0

    def next_folder(group: str, kind: str) -> Path:
        nonlocal counter
        counter += 1
        calls.append((group, kind))
        parent = root / group
        parent.mkdir(parents=True, exist_ok=True)
        return parent / f'{kind}-{counter:03d}'

    module = ModuleType('tools.project_data')
    module.next_folder = next_folder
    return module


def _altered_runs(base: dict, *, utc: str = '2026-12-21T00:00:00+00:00', archive_sha: str = 'a' * 64) -> dict:
    runs = deepcopy(base)
    first_key = next(iter(runs))
    runs[first_key]['archive_sha256'] = archive_sha
    runs[first_key]['progress'][0]['utc'] = utc
    return runs


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = tr.main(argv)
    return code, out.getvalue(), err.getvalue()


class TrainingReportLocalIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_runs = tr.read(tr.INDEX)
        cls.base_index_bytes = tr.INDEX.read_bytes()
        cls.base_page_bytes = tr.PAGE.read_bytes()
        # Git may check the baseline out with CRLF. Newly generated artifacts use LF.
        cls.expected_page_bytes = cls.base_page_bytes.replace(b"\r\n", b"\n")
        cls.stories = tr.vignettes()

    def tearDown(self):
        self.assertEqual(tr.INDEX.read_bytes(), self.base_index_bytes)
        self.assertEqual(tr.PAGE.read_bytes(), self.base_page_bytes)

    def test_check_published_files_end_to_end_without_project_data(self):
        with patch.dict(sys.modules, {'tools.project_data': None}):
            code, out, err = _run_cli(['--check'])
        self.assertEqual(code, 0, err)
        self.assertEqual(err, '')
        summary = json.loads(out)
        self.assertEqual(summary['mode'], 'check')
        self.assertEqual(Path(summary['page']), tr.PAGE)
        self.assertIsNone(summary['index'])
        self.assertEqual(summary['summary']['jobs'], 7)

    def test_default_run_creates_unique_next_folder_and_preserves_history(self):
        calls: list[tuple[str, str]] = []
        with TemporaryDirectory() as tmp:
            fake_mod = _fake_project_data(Path(tmp), calls)
            with (
                patch.dict(sys.modules, {'tools.project_data': fake_mod}),
                patch.object(tr, 'vignettes', return_value=self.stories),
            ):
                code1, out1, err1 = _run_cli([])
                code2, out2, err2 = _run_cli([])
            self.assertEqual(code1, 0, err1)
            self.assertEqual(code2, 0, err2)
            self.assertEqual(calls, [('training', 'dashboard'), ('training', 'dashboard')])
            res1, res2 = json.loads(out1), json.loads(out2)
            page1, page2 = Path(res1['page']), Path(res2['page'])
            self.assertNotEqual(page1.parent, page2.parent)
            self.assertEqual(page1.name, tr.PAGE.name)
            self.assertEqual(page2.name, tr.PAGE.name)
            self.assertEqual(page1.read_bytes(), self.expected_page_bytes)
            self.assertEqual(page2.read_bytes(), self.expected_page_bytes)
            self.assertFalse((page1.parent / tr.INDEX.name).exists())
            self.assertIsNone(res1['index'])
            self.assertEqual(res1['mode'], 'local')

    def test_explicit_cli_paths_skip_project_data_and_support_custom_index(self):
        altered = _altered_runs(self.base_runs)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / 'custom-dir'
            out_html = root / 'single' / 'custom.html'
            page_html = root / 'explicit' / 'dash.html'
            custom_index = root / 'custom-runs.json'
            custom_index.write_text(tr.format_index(altered), encoding='utf8', newline='\n')
            with (
                patch.dict(sys.modules, {'tools.project_data': None}),
                patch.object(tr, 'vignettes', return_value=self.stories),
            ):
                code_dir, out_dir_stdout, err_dir = _run_cli(['--output', str(out_dir)])
                code_file, _, err_file = _run_cli(['--output', str(out_html)])
                code_page, _, err_page = _run_cli(['--page', str(page_html), '--index', str(custom_index)])
                code_chk, _, err_chk = _run_cli(['--check', '--page', str(page_html), '--index', str(custom_index)])
            self.assertEqual(code_dir, 0, err_dir)
            self.assertEqual(code_file, 0, err_file)
            self.assertEqual(code_page, 0, err_page)
            self.assertEqual(code_chk, 0, err_chk)
            self.assertEqual(Path(json.loads(out_dir_stdout)['page']), out_dir / tr.PAGE.name)
            self.assertEqual((out_dir / tr.PAGE.name).read_bytes(), self.expected_page_bytes)
            self.assertEqual(out_html.read_bytes(), self.expected_page_bytes)
            embedded = _embedded_payload(page_html)
            self.assertEqual(embedded['summary']['finished'], '2026-12-21T00:00:00+00:00')

    def test_check_detects_missing_and_modified_files_without_writing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_dir = root / 'does-not-exist'
            stale_html = root / 'stale.html'
            stale_html.write_text('stale-content\n', encoding='utf8', newline='\n')
            with (
                patch.dict(sys.modules, {'tools.project_data': None}),
                patch.object(tr, 'vignettes', return_value=self.stories),
            ):
                code_missing, _, err_missing = _run_cli(['--check', '--output', str(missing_dir)])
                code_diff, _, err_diff = _run_cli(['--check', '--page', str(stale_html)])
            self.assertEqual(code_missing, 1)
            self.assertIn('missing dashboard page', err_missing)
            self.assertFalse(missing_dir.exists())
            self.assertEqual(code_diff, 1)
            self.assertIn('differs', err_diff)
            self.assertEqual(stale_html.read_text(encoding='utf8'), 'stale-content\n')

    def test_capture_uses_current_capture_for_dashboard_without_touching_history(self):
        altered = _altered_runs(self.base_runs, utc='2026-12-21T02:34:56+00:00', archive_sha='b' * 64)
        calls: list[tuple[str, str]] = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archives_dir = root / 'archives'
            archives_dir.mkdir()
            explicit_dir = root / 'captured-out'
            fake_mod = _fake_project_data(root / 'data', calls)
            with (
                patch.dict(sys.modules, {'tools.project_data': fake_mod}),
                patch.object(tr, 'capture', return_value=altered) as mock_capture,
                patch.object(tr, 'vignettes', return_value=self.stories),
            ):
                code_def, out_def, err_def = _run_cli(['--capture', str(archives_dir)])
                code_exp, out_exp, err_exp = _run_cli(
                    ['--capture', str(archives_dir), '--output', str(explicit_dir)]
                )
                code_chk_ok, _, err_chk_ok = _run_cli(
                    ['--capture', str(archives_dir), '--check', '--output', str(explicit_dir)]
                )
                code_chk_hist, _, err_chk_hist = _run_cli(['--capture', str(archives_dir), '--check'])
            self.assertEqual(code_def, 0, err_def)
            self.assertEqual(code_exp, 0, err_exp)
            self.assertEqual(code_chk_ok, 0, err_chk_ok)
            self.assertEqual(code_chk_hist, 1)
            self.assertIn('differs', err_chk_hist)
            self.assertEqual(calls, [('training', 'dashboard')])
            self.assertTrue(all(call.args == (archives_dir,) for call in mock_capture.call_args_list))

            def_res = json.loads(out_def)
            def_page = Path(def_res['page'])
            def_index = Path(def_res['index'])
            self.assertEqual(def_page.parent, def_index.parent)
            self.assertEqual(tr.read(def_index), altered)
            embedded = _embedded_payload(def_page)
            self.assertEqual(embedded['summary']['finished'], '2026-12-21T02:34:56+00:00')
            by_key = {row['key']: row for row in embedded['studies']}
            first_key = next(iter(altered))
            self.assertEqual(by_key[first_key]['archive_sha256'], 'b' * 64)
            self.assertEqual((explicit_dir / tr.PAGE.name).read_text(encoding='utf8'), def_page.read_text(encoding='utf8'))
            self.assertEqual(json.loads(out_exp)['index'], str(explicit_dir / tr.INDEX.name))

    def test_explicit_publish_flag_required_for_published_files(self):
        altered = _altered_runs(self.base_runs, utc='2026-12-21T03:00:00+00:00', archive_sha='c' * 64)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_docs = root / 'docs'
            fake_exp = root / 'experiments'
            fake_docs.mkdir()
            fake_exp.mkdir()
            fake_page = fake_docs / tr.PAGE.name
            fake_index = fake_exp / tr.INDEX.name
            fake_page.write_text('old-page\n', encoding='utf8', newline='\n')
            fake_index.write_bytes(self.base_index_bytes)
            with (
                patch.dict(sys.modules, {'tools.project_data': None}),
                patch.object(tr, 'PAGE', fake_page),
                patch.object(tr, 'INDEX', fake_index),
                patch.object(tr, 'vignettes', return_value=self.stories),
            ):
                code_refuse_page, _, err_page = _run_cli(['--page', str(fake_page)])
                code_refuse_dir, _, err_dir = _run_cli(['--output', str(fake_docs)])
                code_refuse_idx, _, err_idx = _run_cli(
                    ['--capture', str(root), '--page', str(root / 'ok.html'), '--index', str(fake_index)]
                )
                self.assertEqual(code_refuse_page, 1)
                self.assertIn('--publish', err_page)
                self.assertEqual(code_refuse_dir, 1)
                self.assertIn('--publish', err_dir)
                self.assertEqual(code_refuse_idx, 1)
                self.assertIn('--publish', err_idx)
                self.assertEqual(fake_page.read_text(encoding='utf8'), 'old-page\n')

                code_pub, out_pub, err_pub = _run_cli(['--publish'])
                self.assertEqual(code_pub, 0, err_pub)
                self.assertEqual(json.loads(out_pub)['mode'], 'publish')
                self.assertEqual(fake_page.read_bytes(), self.expected_page_bytes)
                self.assertEqual(fake_index.read_bytes(), self.base_index_bytes)

                with patch.object(tr, 'capture', return_value=altered):
                    code_pub_cap, out_pub_cap, err_pub_cap = _run_cli(['--publish', '--capture', str(root)])
                self.assertEqual(code_pub_cap, 0, err_pub_cap)
                pub_cap_res = json.loads(out_pub_cap)
                self.assertEqual(pub_cap_res['mode'], 'publish')
                self.assertEqual(Path(pub_cap_res['index']), fake_index)
                self.assertEqual(tr.read(fake_index), altered)
                self.assertEqual(_embedded_payload(fake_page)['summary']['finished'], '2026-12-21T03:00:00+00:00')

    def test_rejects_conflicting_flags_and_clobbering_default_dir(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            non_html = root / 'notes.txt'
            non_html.write_text('keep\n', encoding='utf8', newline='\n')
            existing_dir = root / 'existing'
            existing_dir.mkdir()
            existing_page = existing_dir / tr.PAGE.name
            existing_page.write_text('keep-page\n', encoding='utf8', newline='\n')

            bad_invocations = [
                ['--check', '--publish'],
                ['--publish', '--output', str(root / 'out')],
                ['--publish', '--page', str(root / 'out.html')],
                ['--publish', '--capture', str(root), '--index', str(root / 'runs.json')],
                ['--output', str(root / 'out'), '--page', str(root / 'out.html')],
                ['--output', str(non_html)],
                ['--page', str(existing_dir)],
                ['--index', str(existing_dir)],
                ['--capture', str(root), '--page', str(root / 'same.html'), '--index', str(root / 'same.html')],
            ]
            for argv in bad_invocations:
                code, _, err = _run_cli(argv)
                self.assertEqual(code, 1, f'expected failure for {argv}')
                self.assertTrue(err.startswith('error: '), f'unexpected stderr for {argv}: {err}')

            collision_mod = ModuleType('tools.project_data')
            collision_mod.next_folder = lambda group, kind: existing_dir
            with (
                patch.dict(sys.modules, {'tools.project_data': collision_mod}),
                patch.object(tr, 'vignettes', return_value=self.stories),
            ):
                code, _, err = _run_cli([])
            self.assertEqual(code, 1)
            self.assertIn('error:', err)
            self.assertEqual(existing_page.read_text(encoding='utf8'), 'keep-page\n')

    def test_failed_capture_validation_does_not_allocate_default_folder(self):
        broken = _altered_runs(self.base_runs)
        first_key = next(iter(broken))
        broken[first_key]['log_sha256'] = '0' * 64
        calls: list[tuple[str, str]] = []
        with TemporaryDirectory() as tmp:
            fake_mod = _fake_project_data(Path(tmp), calls)
            with (
                patch.dict(sys.modules, {'tools.project_data': fake_mod}),
                patch.object(tr, 'capture', return_value=broken),
            ):
                code, _, err = _run_cli(['--capture', tmp])
        self.assertEqual(code, 1)
        self.assertIn('log or revision mismatch', err)
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
