"""No installed game, external workbooks or network required."""
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools.teacher_audit import ENTRY, INPUTS, MANIFEST, inputs, official, settings, validate, values


class TeacherAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_index_separates_public_inputs_and_unverified_opponents(self):
        manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
        validate(manifest)
        self.assertEqual(len(manifest['official']['files']), 28)
        evidence = manifest['builder_observed']
        self.assertEqual((evidence['unit_axis_size'], evidence['counter_differences']), (16, 222))
        self.assertEqual(evidence['switches']['EnableSoilderMicro'], 1)
        self.assertEqual(evidence['playbooks']['ff-islands-galley']['terrain']['style-islands'], 'yes')
        self.assertTrue(all(Path(name).suffix in ('.ini', '.md', '.xlsx') for name in INPUTS))
        manifest['leads'][0]['sha256'] = '0'*64
        self.assertRaises(ValueError, validate, manifest)

    def test_load_cycle_deduplicated_and_changed_direct_include_detected(self):
        p = self.root / 'resources/_common'
        (p / ENTRY).parent.mkdir(parents=True)
        (p / 'ai').mkdir()
        (p / 'xs').mkdir()
        (p / ENTRY).write_text('(load "sample") (load "sample") ;(load "ignored")\n', encoding='utf8')
        (p / 'ai/sample.per').write_text('(load "sample") (include "sample.xs") (defrule)', encoding='utf8')
        xs = p / 'xs/sample.xs'
        xs.write_text('test', encoding='utf8')
        inventory = official(self.root)
        self.assertEqual(len(inventory['files']), 3)
        self.assertEqual(inventory['forms']['defrule'], 1)
        xs.write_text('updated', encoding='utf8')
        self.assertNotEqual(inventory['tree_sha256'], official(self.root)['tree_sha256'])
        for line in ('(load "../sample")', '(include "../../sample.xs")', '(load gl-path)'):
            (p / ENTRY).write_text(line, encoding='utf8')
            self.assertRaises(ValueError, official, self.root)

    @patch('tools.teacher_audit.urlopen')
    def test_restore_only_missing_files_and_never_replace(self, fetch):
        data = b'checked'
        source = dict(commit='1'*40, files={name: sha256(data).hexdigest() for name in INPUTS})
        fetch.side_effect = lambda *args, **kwargs: BytesIO(data)
        inputs(self.root, source, restore=True)
        self.assertEqual(fetch.call_count, len(INPUTS))
        fetch.reset_mock()
        inputs(self.root, source)
        inputs(self.root, source, restore=True)
        file = self.root / INPUTS[0]
        file.write_bytes(b'local change')
        self.assertRaises(ValueError, inputs, self.root, source, True)
        self.assertEqual(file.read_bytes(), b'local change')
        source['files']['bin/compiler.exe'] = '2'*64
        self.assertRaises(ValueError, inputs, self.root, source, True)
        fetch.assert_not_called()

    @patch('tools.teacher_audit.urlopen')
    def test_invalid_response_never_written(self, fetch):
        fetch.return_value = BytesIO(b'not the pinned bytes')
        source = dict(commit='1'*40, files={name: '2'*64 for name in INPUTS})
        self.assertRaises(ValueError, inputs, self.root, source, True)
        self.assertFalse(any(self.root.iterdir()))

    def test_ini_and_workbook_are_data(self):
        ini = self.root / 'setup.ini'
        ini.write_text('; option = ignored\nStrategyOverride = ""\n', encoding='utf8')
        self.assertEqual(settings(ini), {'StrategyOverride': ''})
        ini.write_text('key=1\nkey=0', encoding='utf8')
        self.assertRaises(ValueError, settings, ini)
        path = self.root / 'sheet.xlsx'
        for formula in ('', '<f>1+1</f>'):
            with ZipFile(path, 'w') as z:
                z.writestr('xl/workbook.xml',
                           '<wb xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                           '<sheets><sheet name="a" r:id="rId3"/></sheets></wb>')
                z.writestr('xl/_rels/workbook.xml.rels',
                           '<rels><rel Id="rId3" Target="worksheets/sheet1.xml"/></rels>')
                z.writestr('xl/sharedStrings.xml', '<sst><si><t>text</t></si></sst>')
                z.writestr('xl/worksheets/sheet1.xml',
                           '<ws><sheetData><row><c r="A1" t="s"><v>0</v></c>'
                           f'<c r="C1">{formula}<v>2</v></c></row></sheetData></ws>')
            if formula:
                self.assertRaises(ValueError, values, path)
            else:
                self.assertEqual(values(path), {'a': [{'A': 'text', 'C': '2'}]})
