"""Tiny hand-made multi-sheet XLSX in memory; no external workbooks, disk or network."""
from io import BytesIO
import math
import unittest
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.native_cells import CellError, patch_cells, read_cells
from tools.teacher_audit import values

DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG = 'http://schemas.openxmlformats.org/package/2006/relationships'
SHEET_OPEN = (
    f'<worksheet xmlns="{MAIN}" xmlns:r="{REL}" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'mc:Ignorable="x14ac xr" '
    'xmlns:x14ac="http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac" '
    'xmlns:xr="http://schemas.microsoft.com/office/spreadsheetml/2014/revision" '
    'xr:uid="{00000000-0001-0000-0000-000000000000}">'
    '<dimension ref="A1:H2"/><cols><col min="1" max="1" width="12"/></cols>')
SHEET_CLOSE = '<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/></worksheet>'
BUILD_ROWS = (
    '<row r="1" spans="1:8" x14ac:dyDescent="0.25">'
    '<c r="A1" s="1" t="s"><v>0</v></c>'
    '<c r="B1" s="2"><v>3</v></c>'
    "<c r='C1' t='s'><v>0</v></c>"
    '<c r="D1" t="inlineStr"><is><t>Scout</t></is></c>'
    '<c r="E1"><f>B1*2</f><v>6</v></c>'
    '<c r="F1" t="b"><v>1</v></c>'
    '<c r="G1" s="1"/>'
    '<c r="H1" t="n"><v>2.5</v></c>'
    '</row>'
    '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" t="e"><v>#DIV/0!</v></c></row>')
STRINGS = (
    f'<sst xmlns="{MAIN}" count="3" uniqueCount="2">'
    '<si><t>Villager</t></si>'
    '<si><r><rPr><b/></rPr><t>Rich </t></r><r><t>text</t></r><rPh sb="0" eb="1"><t>ignored</t></rPh></si>'
    '</sst>')


def sheet(rows):
    return DECL + SHEET_OPEN + f'<sheetData>{rows}</sheetData>' + SHEET_CLOSE


def workbook(build_rows=BUILD_ROWS, extra_sheet=None, members=None, drop=()):
    tabs = [('Build', 'rId1', 'worksheets/sheet1.xml'), ('Notes', 'rId2', 'worksheets/sheet2.xml')]
    if extra_sheet:
        tabs.append(extra_sheet)
    parts = {
        '[Content_Types].xml': DECL + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="xml" ContentType="application/xml"/></Types>',
        '_rels/.rels': DECL + f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" '
        f'Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        'xl/workbook.xml': DECL + f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>'
        + ''.join(f'<sheet name="{n}" sheetId="{i}" r:id="{r}"/>' for i, (n, r, _) in enumerate(tabs, 1))
        + '</sheets></workbook>',
        'xl/_rels/workbook.xml.rels': DECL + f'<Relationships xmlns="{PKG}">'
        + ''.join(f'<Relationship Id="{r}" Type="{REL}/worksheet" Target="{t}"/>' for _, r, t in tabs)
        + f'<Relationship Id="rId9" Type="{REL}/sharedStrings" Target="sharedStrings.xml"/></Relationships>',
        'xl/styles.xml': DECL + f'<styleSheet xmlns="{MAIN}"><numFmts count="0"/></styleSheet>',
        'xl/sharedStrings.xml': DECL + STRINGS,
        'xl/worksheets/sheet1.xml': sheet(build_rows),
        'xl/worksheets/sheet2.xml': sheet('<row r="1"><c r="A1"><v>7</v></c>'
                                          '<c r="B1" t="s"><v>0</v></c></row>'),
    }
    parts.update(members or {})
    for name in drop:
        del parts[name]
    out = BytesIO()
    with ZipFile(out, 'w') as book:
        book.comment = b'pinned-fixture'
        for name, text in parts.items():
            book.writestr(name, text, ZIP_STORED if name.startswith('[') else ZIP_DEFLATED)
    return out.getvalue()


# xlnt-style fixture: no inlineStr, no formula; index 0 is used by A1, C1 and Notes!B1.
SHARED_ROWS = (
    '<row r="1" spans="1:3"><c r="A1" s="1" t="s"><v>0</v></c><c r="B1" s="2"><v>3</v></c>'
    "<c r='C1' t='s'><v>0</v></c></row>"
    '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="D2" s="3" t="s"><v>2</v></c></row>')
SHARED_STRINGS = STRINGS.replace('count="3" uniqueCount="2"', 'count="6" uniqueCount="3"').replace(
    '</sst>', '<si><t>Scout</t></si></sst>')


def shared_book(**changes):
    return workbook(SHARED_ROWS, members={'xl/sharedStrings.xml': DECL + SHARED_STRINGS, **changes})


def members(data):
    with ZipFile(BytesIO(data)) as book:
        return {info.filename: (book.read(info.filename), info.compress_type, info.date_time)
                for info in book.infolist()}, [i.filename for i in book.infolist()], book.comment


class PatchCellsTests(unittest.TestCase):
    def setUp(self):
        self.book = workbook()

    def test_numbers_and_shared_strings_change_in_place_without_touching_shared_table(self):
        out = patch_cells(self.book, {
            ('Build', 'A1'): ('Villager', 'Militia & <Archer>'),
            ('Build', 'B1'): (3, 4),
            ('Build', 'H1'): (2.5, 0.125),
            ('Notes', 'A1'): (7.0, 9),
        })
        old, old_order, old_comment = members(self.book)
        new, new_order, new_comment = members(out)
        self.assertEqual((new_order, new_comment), (old_order, old_comment))
        for name in old:
            if name not in ('xl/worksheets/sheet1.xml', 'xl/worksheets/sheet2.xml'):
                self.assertEqual(new[name], old[name], name)
            self.assertEqual(new[name][1:], old[name][1:], name)

        build = read_cells(out, 'Build')
        self.assertEqual(build['A1'], ('inlineStr', None, 'Militia & <Archer>'))
        self.assertEqual(build['C1'], ('s', None, 'Villager'))  # same shared entry, untouched
        self.assertEqual(build['B1'], ('n', None, '4'))
        self.assertEqual(build['H1'], ('n', None, '0.125'))
        self.assertEqual(read_cells(out, 'Notes'), {'A1': ('n', None, '9'), 'B1': ('s', None, 'Villager')})

        xml = new['xl/worksheets/sheet1.xml'][0].decode()
        self.assertTrue(xml.startswith(DECL + SHEET_OPEN))
        self.assertTrue(xml.endswith('</sheetData>' + SHEET_CLOSE))
        self.assertIn('<c r="A1" s="1" t="inlineStr"><is><t xml:space="preserve">'
                      'Militia &amp; &lt;Archer&gt;</t></is></c>', xml)
        self.assertIn('<c r="B1" s="2"><v>4</v></c>', xml)
        self.assertIn('<c r="H1" t="n"><v>0.125</v></c>', xml)
        self.assertIn("<c r='C1' t='s'><v>0</v></c>", xml)

    def test_inline_and_rich_shared_strings_and_values_reader_compatibility(self):
        out = patch_cells(self.book, {('Build', 'D1'): ('Scout', 'Knight\r\n\tline'),
                                      ('Build', 'A2'): ('Rich text', '')})
        build = read_cells(out, 'Build')
        self.assertEqual(build['D1'], ('inlineStr', None, 'Knight\r\n\tline'))
        self.assertEqual(build['A2'], ('inlineStr', None, ''))
        plain = workbook(BUILD_ROWS.replace('<c r="E1"><f>B1*2</f><v>6</v></c>', ''))
        read = values(BytesIO(patch_cells(plain, {('Notes', 'A1'): (7, -1.5), ('Build', 'B1'): (3, 1e20)})))
        self.assertEqual(read['Notes'], [{'A': '-1.5', 'B': 'Villager'}])
        self.assertEqual((read['Build'][0]['A'], read['Build'][0]['B']), ('Villager', '1e+20'))
        self.assertEqual(patch_cells(self.book, {}), self.book)
        absolute = workbook(extra_sheet=('Abs', 'rId3', '/xl/worksheets/sheet2.xml'))
        self.assertEqual(read_cells(patch_cells(absolute, {('Abs', 'B1'): ('Villager', 'Z')}), 'Notes')['B1'],
                         ('inlineStr', None, 'Z'))

    def test_rejects_everything_outside_the_contract(self):
        bad = {
            'wrong expected': {('Build', 'B1'): (4, 5)},
            'wrong expected text': {('Build', 'A1'): ('villager', 'x')},
            'missing sheet': {('Army', 'A1'): (1, 2)},
            'missing cell': {('Build', 'Z9'): (1, 2)},
            'empty cell': {('Build', 'G1'): (0, 1)},
            'formula': {('Build', 'E1'): (6, 7)},
            'boolean cell': {('Build', 'F1'): (1, 0)},
            'error cell': {('Build', 'B2'): ('#DIV/0!', 'x')},
            'boolean value': {('Build', 'B1'): (3, True)},
            'nan': {('Build', 'B1'): (3, math.nan)},
            'inf expected': {('Build', 'B1'): (math.inf, 1)},
            'overflowing int': {('Build', 'B1'): (3, 10 ** 400)},
            'number to text': {('Build', 'B1'): (3, '3')},
            'text to number': {('Build', 'A1'): ('Villager', 1)},
            'text expected on number': {('Build', 'B1'): ('3', '4')},
            'lower-case ref': {('Build', 'b1'): (3, 4)},
            'bad pair': {('Build', 'B1'): [3, 4]},
            'illegal char': {('Build', 'A1'): ('Villager', 'a\x00b')},
            'none': {('Build', 'B1'): (3, None)},
        }
        for label, edits in bad.items():
            with self.subTest(label), self.assertRaises(CellError):
                patch_cells(self.book, edits)

    def test_rejects_ambiguous_or_unusual_workbooks(self):
        cases = {
            'duplicate cell': workbook(BUILD_ROWS.replace('<c r="H1"', '<c r="B1"', 1)),
            'non-finite stored': workbook(BUILD_ROWS.replace('<v>3</v>', '<v>NaN</v>')),
            'comment': workbook(BUILD_ROWS + '<!-- <c r="B1"><v>3</v></c> -->'),
            'duplicate sheet name': workbook(extra_sheet=('Build', 'rId3', 'worksheets/sheet2.xml')),
        }
        for label, data in cases.items():
            with self.subTest(label), self.assertRaises(CellError):
                patch_cells(data, {('Build', 'B1'): (3, 4)})
        with self.assertRaises(CellError):
            patch_cells(b'not a zip', {('Build', 'B1'): (3, 4)})
        dup = BytesIO()
        with ZipFile(dup, 'a') as book:
            for name, (data, *_) in members(self.book)[0].items():
                book.writestr(name, data)
            with self.assertWarns(UserWarning):
                book.writestr('xl/worksheets/sheet1.xml', sheet(BUILD_ROWS.replace('<v>3', '<v>8')))
        with self.assertRaises(CellError):
            patch_cells(dup.getvalue(), {('Build', 'B1'): (3, 4)})


class SharedModeTests(unittest.TestCase):
    def setUp(self):
        self.book = shared_book()

    def test_text_points_at_reused_or_appended_entries_and_keeps_t_s(self):
        out = patch_cells(self.book, {
            ('Build', 'A1'): ('Villager', 'Militia & <Archer>'),
            ('Notes', 'B1'): ('Villager', 'Militia & <Archer>'),  # reuses the entry appended above
            ('Build', 'A2'): ('Rich text', 'Scout'),  # reuses plain entry 2
            ('Build', 'D2'): ('Scout', 'Scout'),  # unchanged value: cell left as is
            ('Build', 'B1'): (3, 4),
        }, shared=True)
        old, order, _ = members(self.book)
        new, new_order, _ = members(out)
        self.assertEqual(new_order, order)
        self.assertEqual(new['xl/styles.xml'], old['xl/styles.xml'])
        table = new['xl/sharedStrings.xml'][0].decode()
        self.assertEqual(table, DECL + SHARED_STRINGS.replace('uniqueCount="3"', 'uniqueCount="4"').replace(
            '</sst>', '<si><t>Militia &amp; &lt;Archer&gt;</t></si></sst>'))
        self.assertIn('count="6"', table)

        xml = new['xl/worksheets/sheet1.xml'][0].decode()
        self.assertTrue(xml.startswith(DECL + SHEET_OPEN) and xml.endswith('</sheetData>' + SHEET_CLOSE))
        for cell in ('<c r="A1" s="1" t="s"><v>3</v></c>', "<c r='C1' t='s'><v>0</v></c>",
                     '<c r="A2" t="s"><v>2</v></c>', '<c r="D2" s="3" t="s"><v>2</v></c>',
                     '<c r="B1" s="2"><v>4</v></c>'):
            self.assertIn(cell, xml)
        self.assertIn('<c r="B1" t="s"><v>3</v></c>', new['xl/worksheets/sheet2.xml'][0].decode())
        self.assertFalse(any(b'inlineStr' in data for data, *_ in new.values()))

        build = read_cells(out, 'Build')
        self.assertEqual((build['A1'], build['C1'], build['A2']),
                         (('s', None, 'Militia & <Archer>'), ('s', None, 'Villager'), ('s', None, 'Scout')))
        read = values(BytesIO(out))
        self.assertEqual(read['Build'], [{'A': 'Militia & <Archer>', 'B': '4', 'C': 'Villager'},
                                         {'A': 'Scout', 'D': 'Scout'}])
        self.assertEqual(read['Notes'], [{'A': '7', 'B': 'Militia & <Archer>'}])

    def test_whitespace_preserved_and_noop_keeps_table(self):
        out = patch_cells(self.book, {('Build', 'C1'): ('Villager', ' padded ')}, shared=True)
        table = members(out)[0]['xl/sharedStrings.xml'][0].decode()
        self.assertIn('<si><t xml:space="preserve"> padded </t></si></sst>', table)
        self.assertEqual(read_cells(out, 'Build')['A1'], ('s', None, 'Villager'))
        self.assertEqual(read_cells(out, 'Build')['C1'], ('s', None, ' padded '))
        same = patch_cells(self.book, {('Build', 'A1'): ('Villager', 'Villager')}, shared=True)
        self.assertEqual(members(same)[0], members(self.book)[0])

    def test_shared_mode_rejections(self):
        cases = {
            'missing table': (workbook(SHARED_ROWS, drop=('xl/sharedStrings.xml',)), ('Build', 'B1'), (3, 4)),
            'inlineStr target': (workbook(), ('Build', 'D1'), ('Scout', 'Knight')),
            'inlineStr elsewhere': (workbook(), ('Build', 'A1'), ('Villager', 'Knight')),
            'uniqueCount mismatch': (shared_book(**{'xl/sharedStrings.xml': DECL + SHARED_STRINGS.replace(
                'uniqueCount="3"', 'uniqueCount="9"')}), ('Build', 'A1'), ('Villager', 'Knight')),
            'wrong expected': (self.book, ('Build', 'A1'), ('Scout', 'Knight')),
            'text to number': (self.book, ('Build', 'A1'), ('Villager', 1)),
        }
        for label, (data, key, pair) in cases.items():
            with self.subTest(label), self.assertRaises(CellError):
                patch_cells(data, {key: pair}, shared=True)
        with self.assertRaises(CellError):
            patch_cells(self.book, {('Build', 'B1'): (3, 4)}, shared='yes')
        with self.assertRaises(TypeError):
            patch_cells(self.book, {('Build', 'B1'): (3, 4)}, True)  # keyword only


if __name__ == '__main__':
    unittest.main()
