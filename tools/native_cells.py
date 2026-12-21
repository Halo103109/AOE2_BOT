"""Patch literal cells of a pinned, plain XLSX entirely in memory.

``patch_cells(workbook, {(sheet, "B3"): (expected_old, new)})`` returns new
workbook bytes.  Only existing numeric cells and existing string cells
(shared or inline) are changed, and only after the expected old value
matches; a number stays a number and text stays text.  Text is written as an
``inlineStr`` cell so the shared string table, and every other cell that
references the same entry, is left untouched.

The sheet XML is edited as bytes in place instead of being re-serialised, so
the XML declaration, namespace prefixes and ``mc:Ignorable`` stay exactly as
they were.  Every other ZIP member is copied with its original metadata.
With ``shared=True`` (for readers such as xlnt that reject ``inlineStr``) text
edits are limited to existing ``t="s"`` cells: the cell keeps ``t="s"`` and its
style and points at an existing plain ``<si><t>`` with the same text, or at a
new one appended to ``xl/sharedStrings.xml``.  Old entries stay in place,
``uniqueCount`` follows the new table size and ``count`` is left unchanged; the
output may contain no ``inlineStr`` cell at all.

Anything outside this narrow contract raises ``CellError`` and nothing is
returned: wrong expectations, missing sheets or cells, empty cells, formulas,
booleans, errors, duplicate cells and non-finite numbers.
"""

from io import BytesIO
import math
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

__all__ = ['CellError', 'patch_cells', 'read_cells']

REL_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
WORKSHEET = REL_NS + '/worksheet'
REF = re.compile(r'[A-Z]{1,3}[1-9][0-9]{0,6}')
CELL = re.compile(r'<c(?=[\s/>])([^>]*?)(/>|>(.*?)</c>)', re.S)
ATTR = re.compile(r'''([^\s=]+)\s*=\s*("[^"]*"|'[^']*')''')
DECL_ENCODING = re.compile(r'''^﻿?<\?xml[^>]*encoding\s*=\s*["']([^"']+)["']''')
SHEET_DATA = re.compile(r'<sheetData(?:\s[^>]*)?(?:/>|>(.*?)</sheetData>)', re.S)
SST = 'xl/sharedStrings.xml'
SST_OPEN = re.compile(r'<sst(?=[\s/>])([^>]*?)(/?)>')
UNIQUE = re.compile(r'''(\suniqueCount\s*=\s*)("[^"]*"|'[^']*')''')
ILLEGAL = re.compile('[^\t\n\r\x20-퟿-�\U00010000-\U0010ffff]')


class CellError(ValueError):
    """The workbook or an edit falls outside the supported plain-XLSX subset."""


def _text(node):
    """Visible text of <si>/<is>: plain <t> and rich-run <r><t>, never phonetic hints."""
    return ''.join(t.text or '' for t in node.findall('{*}t') + node.findall('{*}r/{*}t'))


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CellError(f'{what} must be an int or float, not {type(value).__name__}')
    try:
        finite = math.isfinite(value) and math.isfinite(float(value))
    except OverflowError:
        finite = False
    if not finite:
        raise CellError(f'{what} is not finite')
    return value


def _string(value, what):
    if not isinstance(value, str):
        raise CellError(f'{what} must be a str, not {type(value).__name__}')
    if ILLEGAL.search(value):
        raise CellError(f'{what} contains a character XML cannot carry')
    return value


def _decode(data, name):
    match = DECL_ENCODING.match(data[:200].decode('ascii', 'replace').replace('�', '?'))
    if match and match.group(1).lower().replace('_', '-') not in ('utf-8', 'utf8'):
        raise CellError(f'{name} is not UTF-8')
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError as error:
        raise CellError(f'{name} is not UTF-8') from error


def _attrs(raw, where):
    pairs = ATTR.findall(raw)
    if ATTR.sub('', raw).strip():
        raise CellError(f'unparsed attributes in {where}')
    names = [name for name, _ in pairs]
    if len(set(names)) != len(names):
        raise CellError(f'duplicate attribute in {where}')
    return dict(pairs)  # values keep their original quotes for faithful re-emission


class _Book:
    def __init__(self, workbook):
        if not isinstance(workbook, (bytes, bytearray, memoryview)):
            raise CellError('workbook must be bytes')
        try:
            self.zip = ZipFile(BytesIO(bytes(workbook)))
            self.infos = self.zip.infolist()
        except Exception as error:
            raise CellError('workbook is not a readable ZIP') from error
        names = [info.filename for info in self.infos]
        if len(set(names)) != len(names):
            raise CellError('duplicate ZIP member')
        if any(info.flag_bits & 1 for info in self.infos):
            raise CellError('encrypted ZIP member')
        self.members = set(names)
        self.sheets = self._sheet_paths()
        self.strings = None

    def read(self, name):
        if name not in self.members:
            raise CellError(f'missing part {name}')
        return self.zip.read(name)

    def xml(self, name):
        try:
            return ET.fromstring(self.read(name))
        except ET.ParseError as error:
            raise CellError(f'{name} is not well-formed XML') from error

    def _sheet_paths(self):
        rels = {rel.get('Id'): rel for rel in self.xml('xl/_rels/workbook.xml.rels')}
        sheets = {}
        for tab in self.xml('xl/workbook.xml').findall('{*}sheets/{*}sheet'):
            name = tab.get('name')
            rel = rels.get(tab.get(f'{{{REL_NS}}}id'))
            if name in sheets:
                raise CellError(f'duplicate sheet name {name!r}')
            if rel is None or rel.get('TargetMode') == 'External':
                raise CellError(f'sheet {name!r} has no internal relationship')
            target = rel.get('Target', '')
            path = target[1:] if target.startswith('/') else posixpath.join('xl', target)
            sheets[name] = (posixpath.normpath(path), rel.get('Type'))
        return sheets

    def sheet(self, name):
        if name not in self.sheets:
            raise CellError(f'missing sheet {name!r}')
        path, kind = self.sheets[name]
        if kind != WORKSHEET:
            raise CellError(f'sheet {name!r} is not a worksheet')
        return path

    def shared(self, index):
        if self.strings is None:
            self.strings = ([_text(si) for si in self.xml(SST).findall('{*}si')]
                            if SST in self.members else [])
        if not 0 <= index < len(self.strings):
            raise CellError(f'shared string index {index} out of range')
        return self.strings[index]


class _Table:
    """Append-only edit of xl/sharedStrings.xml for shared=True."""

    def __init__(self, book):
        if SST not in book.members:
            raise CellError(f'shared=True needs {SST}')
        self.xml = _decode(book.read(SST), SST)
        if '<!--' in self.xml or '<![CDATA[' in self.xml:
            raise CellError(f'{SST}: comments or CDATA are outside the plain subset')
        root = book.xml(SST)
        items = root.findall('{*}si')
        self.count = root.get('count')
        self.old = [_text(si) for si in items]
        self.added = []
        self.plain = {}
        for index, si in enumerate(items):
            if len(si) == 1 and si[0].tag.rsplit('}', 1)[-1] == 't' and not (si.text or '').strip():
                self.plain.setdefault(si[0].text or '', index)
        opens = list(SST_OPEN.finditer(self.xml))
        if len(opens) != 1:
            raise CellError(f'{SST}: expected exactly one <sst> start tag')
        self.open = opens[0]
        unique = _attrs(self.open.group(1), SST).get('uniqueCount')
        if unique is not None and unique[1:-1].strip() != str(len(items)):
            raise CellError(f'{SST}: uniqueCount does not match its entries')

    @property
    def strings(self):
        return self.old + self.added

    def index(self, text):
        """Reuse a plain entry holding exactly this text, else append one."""
        if text not in self.plain:
            self.plain[text] = len(self.old) + len(self.added)
            self.added.append(text)
        return self.plain[text]

    def render(self):
        xml, start = self.xml, self.open
        space = ' xml:space="preserve"'
        items = ''.join(f'<si><t{space if text != text.strip() else ""}>{_escape(text)}</t></si>'
                        for text in self.added)
        if start.group(2):  # <sst .../> becomes <sst ...>items</sst>
            xml = xml[:start.end() - 2] + '>' + items + '</sst>' + xml[start.end():]
        else:
            close = xml.rfind('</sst>')
            if close < start.end() or xml[close + 6:].strip():
                raise CellError(f'{SST}: </sst> must close the document')
            xml = xml[:close] + items + xml[close:]
        tag = xml[start.start():start.end()]
        size = len(self.strings)
        tag = UNIQUE.sub(lambda m: f'{m.group(1)}{m.group(2)[0]}{size}{m.group(2)[0]}', tag, count=1)
        return (xml[:start.start()] + tag + xml[start.end():]).encode('utf-8')

    def verify(self, data):
        try:
            root = ET.fromstring(data)
        except ET.ParseError as error:
            raise CellError(f'{SST} is not well-formed after patching') from error
        unique = root.get('uniqueCount')
        if ([_text(si) for si in root.findall('{*}si')] != self.strings or root.get('count') != self.count
                or unique is not None and unique != str(len(self.strings))):
            raise CellError(f'{SST} did not take the appended entries')


def read_cells(workbook, sheet):
    """Map every cell of one sheet to (type, formula, value) through ElementTree.

    Shared strings are resolved and inline strings joined; formulas, numbers and
    other types are reported raw.  Used to cross-check patches independently of
    the byte-level editor.
    """
    book = _Book(workbook)
    path = book.sheet(sheet)
    return _snapshot(book, path, book.read(path))


def _snapshot(book, path, data):
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise CellError(f'{path} is not well-formed XML') from error
    cells = {}
    rows = root.find('{*}sheetData')
    for cell in rows.findall('{*}row/{*}c') if rows is not None else ():
        ref, kind = cell.get('r'), cell.get('t', 'n')
        if ref is None or ref in cells:
            raise CellError(f'{path}: missing or duplicate cell reference {ref!r}')
        formula, value = cell.findtext('{*}f'), cell.findtext('{*}v')
        if kind == 'inlineStr':
            node = cell.find('{*}is')
            value = None if node is None else _text(node)
        elif kind == 's' and value is not None:
            if not value.strip().isdigit():
                raise CellError(f'{path}!{ref}: bad shared string index')
            value = book.shared(int(value))
        cells[ref] = (kind, formula, value)
    return cells


def _escape(text):
    return (text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('\r', '&#13;'))


def _locate(path, xml, refs, parsed):
    """Find each requested cell exactly once inside <sheetData>, agreeing with the parser."""
    if '<!--' in xml or '<![CDATA[' in xml:
        raise CellError(f'{path}: comments or CDATA are outside the plain subset')
    blocks = list(SHEET_DATA.finditer(xml))
    if len(blocks) != 1:
        raise CellError(f'{path}: expected exactly one <sheetData>')
    block = blocks[0]
    start = block.start(1) if block.group(1) is not None else block.end()
    found, seen = {}, []
    for match in CELL.finditer(block.group(1) or ''):
        attrs = _attrs(match.group(1), path)
        ref = attrs.get('r', '"')[1:-1] or None
        if ref is None:
            raise CellError(f'{path}: cell without a reference')
        seen.append(ref)
        if ref in refs:
            found[ref] = (start + match.start(), start + match.end(), attrs)
    if len(set(seen)) != len(seen):
        raise CellError(f'{path}: duplicate cell reference')
    if set(seen) != parsed.keys():
        raise CellError(f'{path}: cell scan disagrees with the XML parser')
    for ref in refs:
        if ref not in found:
            raise CellError(f'{path}: missing cell {ref}')
    return found


def _current(where, attrs, state):
    """Return ('number', float) or ('text', str) for a literal cell, else raise."""
    kind, formula, value = state
    if formula is not None:
        raise CellError(f'{where} holds a formula')
    if 'cm' in attrs or 'vm' in attrs:
        raise CellError(f'{where} carries cell or value metadata')
    if kind == 'b':
        raise CellError(f'{where} is a boolean')
    if kind not in ('n', 's', 'inlineStr'):
        raise CellError(f'{where} has unsupported type {kind!r}')
    if value is None:
        raise CellError(f'{where} is empty')
    if kind != 'n':
        return 'text', value
    try:
        number = float(value)
    except ValueError as error:
        raise CellError(f'{where} has a malformed number') from error
    if not math.isfinite(number):
        raise CellError(f'{where} holds a non-finite number')
    return 'number', number


def _render(attrs, new, index=None):
    if index is not None:  # shared=True: keep t="s", style and every other attribute
        every = ''.join(f' {name}={quoted}' for name, quoted in attrs.items())
        return f'<c{every}><v>{index}</v></c>'
    keep = ''.join(f' {name}={quoted}' for name, quoted in attrs.items() if name != 't')
    if isinstance(new, str):
        return f'<c{keep} t="inlineStr"><is><t xml:space="preserve">{_escape(new)}</t></is></c>'
    kind = f' t={attrs["t"]}' if 't' in attrs else ''
    return f'<c{keep}{kind}><v>{new!r}</v></c>'


def _plan(edits):
    if not isinstance(edits, dict):
        raise CellError('edits must be a dict')
    plan = {}
    for key, pair in edits.items():
        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, str) for k in key)):
            raise CellError(f'edit key must be (sheet, cell): {key!r}')
        sheet, ref = key
        if not REF.fullmatch(ref):
            raise CellError(f'cell reference must be upper-case A1 style: {ref!r}')
        if not (isinstance(pair, tuple) and len(pair) == 2):
            raise CellError(f'edit value must be (expected_old, new): {key!r}')
        old, new = pair
        if isinstance(old, str) or isinstance(new, str):
            pair = _string(old, f'expected {key}'), _string(new, f'new {key}')
        else:
            pair = _number(old, f'expected {key}'), _number(new, f'new {key}')
        plan.setdefault(sheet, {})[ref] = pair
    return plan


def patch_cells(workbook, edits, *, shared=False):
    """Return workbook bytes with each (sheet, cell): (expected_old, new) applied.

    shared=False writes text as inlineStr; shared=True keeps t="s" cells and
    references in xl/sharedStrings.xml and never emits inlineStr.
    """
    if not isinstance(shared, bool):
        raise CellError('shared must be True or False')
    book = _Book(workbook)
    plan = _plan(edits)
    table = _Table(book) if shared else None
    if not plan:
        return bytes(workbook)
    parts, checks = {}, []
    for sheet, cells in plan.items():
        path = book.sheet(sheet)
        raw = book.read(path)
        xml = _decode(raw, path)
        before = _snapshot(book, path, raw)
        found = _locate(path, xml, cells, before)
        for ref in sorted(found, key=lambda r: found[r][0], reverse=True):
            begin, end, attrs = found[ref]
            where = f'{sheet}!{ref}'
            kind, current = _current(where, attrs, before[ref])
            old, new = cells[ref]
            if (kind == 'text') != isinstance(old, str):
                raise CellError(f'{where} is {kind}, expected value is not')
            if current != old:
                raise CellError(f'{where} holds {current!r}, expected {old!r}')
            index = None
            if shared and kind == 'text':
                if before[ref][0] != 's':
                    raise CellError(f'{where}: shared=True edits only t="s" text cells')
                if new == current:
                    continue
                index = table.index(new)
            xml = xml[:begin] + _render(attrs, new, index) + xml[end:]
        parts[path] = xml.encode('utf-8')
        checks.append((path, before, cells))
    if shared and table.added:
        parts[SST] = table.render()
        table.verify(parts[SST])
        book.strings = table.strings
    for path, before, cells in checks:
        _verify(book, path, parts[path], before, cells, shared)
    if shared:
        for path, kind in book.sheets.values():
            if kind == WORKSHEET and _inline(parts.get(path) or book.read(path), path):
                raise CellError(f'{path}: shared=True output may not contain inlineStr')
    out = BytesIO()
    with ZipFile(out, 'w') as dest:
        dest.comment = book.zip.comment
        for info in book.infos:
            dest.writestr(info, parts.get(info.filename) or book.zip.read(info.filename))
    return out.getvalue()


def _inline(data, path):
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise CellError(f'{path} is not well-formed XML') from error
    return any(cell.get('t') == 'inlineStr' for cell in root.iter() if cell.tag.rsplit('}', 1)[-1] == 'c')


def _verify(book, path, data, before, cells, shared=False):
    """Re-parse the edited sheet: only the targeted cells may differ, holding the new values."""
    after = _snapshot(book, path, data)
    if after.keys() != before.keys():
        raise CellError(f'{path}: cell set changed while patching')
    for ref, state in after.items():
        if ref not in cells:
            if state != before[ref]:
                raise CellError(f'{path}!{ref} changed unexpectedly')
            continue
        new = cells[ref][1]
        kind, formula, value = state
        ok = (state == ('s' if shared else 'inlineStr', None, new) if isinstance(new, str)
              else kind == 'n' and formula is None and float(value) == new)
        if not ok:
            raise CellError(f'{path}!{ref} did not take the new value')
