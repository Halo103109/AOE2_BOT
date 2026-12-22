"""Use only a trivial local pair for the private library tests."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from tools import teacher_library as lib, per_xs_host


class TeacherLibraryTests(unittest.TestCase):
    def test_checked_pair_and_exact_archive(self):
        with TemporaryDirectory() as name:
            base = Path(name)
            folder = base/'Example'
            folder.mkdir()
            raw = b'(defrule (true) => (do-nothing))'
            (folder/'Demo.ai').write_bytes(b'')
            (folder/'Demo.per').write_bytes(raw)
            item = dict(folder=['Example'], stem='Demo', per_sha256=sha256(raw).hexdigest())
            self.assertEqual(lib.read_entry(base, item), raw)
            path = folder/'Demo.zip'
            for data in (raw, b'changed'):
                with zipfile.ZipFile(path, 'w') as z:
                    z.writestr('Demo.ai', b'')
                    z.writestr('Demo.per', data)
                item['zip_sha256'] = sha256(path.read_bytes()).hexdigest()
                if data == raw:
                    self.assertEqual(lib.read_entry(base, item), raw)
                else:
                    with self.assertRaisesRegex(ValueError, 'archive'):
                        lib.read_entry(base, item)
            for sub in ({'stem': '../escape'}, {'folder': ['..']}, {'per_sha256': '0'*64}):
                with self.assertRaises(ValueError):
                    lib.read_entry(base, {**item, **sub})

    def test_manifest_and_static_report_share_the_same_bytes(self):
        refs = json.loads(per_xs_host.RECEIPT.read_bytes())['samples']
        catalog = json.loads(lib.CATALOG.read_bytes())
        for label, item in catalog['entries'].items():
            self.assertEqual(item['per_sha256'], refs[label]['per_sha256'])
        r = refs['rehoboam180k']
        self.assertEqual((r['rules'], r['direct_sites'], r['xs_files']), (9289, 530, 0))
        union = set().union(*(refs[tag]['missing'] for tag in
                              ('core060', 'net075', 'official', 'mirror010f')))
        self.assertEqual((len(union), len(union | set(r['missing']))), (231, 235))
