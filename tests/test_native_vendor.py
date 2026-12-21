"""Synthetic bytes, temporary directories and a mocked network only. Nothing is downloaded or run."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import Request

from tools import native_vendor as nv
from tools.teacher_audit import MANIFEST

DATA = {'bin/AICompilerDE.exe': b'MZ compiler' + bytes(range(40)), 'bin/xlnt.dll': b'MZ xlnt' + b'\x00' * 9}


class Response:
    def __init__(self, data, url):
        self.data, self.url, self.limits = data, url, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def geturl(self):
        return self.url

    def read(self, limit):
        self.limits.append(limit)
        return self.data[:limit]


class NativeVendorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root, self.outside = base/'root', base/'outside'
        self.root.mkdir()
        self.outside.mkdir()
        self.manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
        fake = dict(self.manifest)
        fake['upstream_blobs_only'] = {**fake['upstream_blobs_only'], **{k: nv.blob_id(v) for k, v in DATA.items()}}
        path = base/'sources.json'
        path.write_text(json.dumps(fake), encoding='utf8')
        self.fake_manifest = fake
        self.calls = []
        for target in (patch.object(nv, 'MANIFEST', path),
                       patch.object(nv, 'FILES', {k: (sha256(v).hexdigest(), len(v)) for k, v in DATA.items()}),
                       patch.object(nv.opener, 'open', self.fake_open),
                       patch('subprocess.Popen', side_effect=AssertionError('no process')),
                       patch('os.system', side_effect=AssertionError('no process'))):
            target.start()
            self.addCleanup(target.stop)
        self.serve = dict(DATA)

    def fake_open(self, url, timeout):
        self.calls.append((url, timeout))
        name = url.split(f'/{nv.COMMIT}/', 1)[1]
        self.response = Response(self.serve[name], url)
        return self.response

    def put(self, data=DATA):
        for name, blob in data.items():
            (self.root/name).parent.mkdir(parents=True, exist_ok=True)
            (self.root/name).write_bytes(blob)

    def test_real_pins_match_manifest_and_alpha_commit(self):
        real ={'bin/AICompilerDE.exe': ('64f7925f49b08d6305b60223f8d2adb5bb72f89fd0e2e3f9c271f5ee7f317986', 3291136),
                'bin/xlnt.dll': ('68823c3b10cf021f9561ce26d6777030bba78a3eceb719ea237ea73af2cb6d6e', 1660928)}
        with patch.object(nv, 'FILES', real):
            pins = nv.pins(self.manifest)
        self.assertEqual(pins['bin/AICompilerDE.exe'][2], '6a3e5a800372abdf7ccf52c7170c9c438f4cb879')
        self.assertEqual(pins['bin/xlnt.dll'][1:], (1660928, '3c9db112612936bc73f1531559f56cc3c459389f'))
        self.assertEqual(self.manifest['builder']['alpha']['commit'], nv.COMMIT)
        self.assertEqual(nv.blob_id(b''), 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391')
        bad = json.loads(json.dumps(self.manifest))
        bad['builder']['alpha']['commit'] = 'f' * 40
        self.assertRaises(ValueError, nv.pins, bad)

    def test_default_reads_local_only(self):
        self.assertRaises(FileNotFoundError, nv.binaries, self.root)
        self.put()
        self.assertEqual(nv.binaries(self.root), DATA)
        self.assertEqual(self.calls, [])

    def test_every_check_must_pass(self):
        exe = DATA['bin/AICompilerDE.exe']
        for broken in (exe + b'x', exe[:-1], b'NZ' + exe[2:], exe[:-1] + b'?'):
            self.put({**DATA, 'bin/AICompilerDE.exe': broken})
            self.assertRaises(ValueError, nv.binaries, self.root, restore=True)
            self.assertEqual((self.root/'bin/AICompilerDE.exe').read_bytes(), broken)  # never overwritten
        self.put()
        self.fake_manifest['upstream_blobs_only']['bin/xlnt.dll'] = '0' * 40
        nv.MANIFEST.write_text(json.dumps(self.fake_manifest), encoding='utf8')
        self.assertRaises(ValueError, nv.binaries, self.root)
        self.assertEqual(self.calls, [])
        plain = b'PK not an executable'  # sha256, length and blob id all pinned, only MZ fails
        pin = (sha256(plain).hexdigest(), len(plain), nv.blob_id(plain))
        self.assertRaises(ValueError, nv.verify, plain, 'x', pin)
        self.assertEqual(nv.verify(b'MZ' + plain, 'x', (sha256(b'MZ' + plain).hexdigest(), len(plain) + 2,
                                                         nv.blob_id(b'MZ' + plain))), b'MZ' + plain)

    def test_restore_fetches_missing_once_with_limit(self):
        self.put({'bin/xlnt.dll': DATA['bin/xlnt.dll']})
        self.assertEqual(nv.binaries(self.root, restore=True), DATA)
        name = 'bin/AICompilerDE.exe'
        self.assertEqual(self.calls, [(f'https://raw.githubusercontent.com/TMB-2197/aoe2-ai-strategy-builder/'
                                       f'{nv.COMMIT}/{name}', nv.TIMEOUT)])
        self.assertEqual(self.response.limits, [len(DATA[name]) + 1])
        self.assertEqual(nv.binaries(self.root, restore=True), DATA)
        self.assertEqual(len(self.calls), 1)

    def test_restore_rejects_bad_download_without_writing(self):
        for served in (DATA['bin/xlnt.dll'] + b'extra', b'<html>', b'MZ' + bytes(14)):
            self.serve['bin/xlnt.dll'] = served
            self.assertRaises(ValueError, nv.binaries, self.root, restore=True)
            self.assertFalse((self.root/'bin/xlnt.dll').exists())

    def test_redirects_stay_on_pinned_host(self):
        handler, req = nv._SameHost(), Request('https://raw.githubusercontent.com/a')
        for url in ('https://evil.example/x', 'http://raw.githubusercontent.com/x',
                    'https://raw.githubusercontent.com.evil.example/x'):
            self.assertRaises(ValueError, handler.redirect_request, req, None, 302, 'Found', {}, url)
        same = handler.redirect_request(req, None, 302, 'Found', {}, 'https://raw.githubusercontent.com/b')
        self.assertEqual(same.full_url, 'https://raw.githubusercontent.com/b')
        with patch.object(nv.opener, 'open', return_value=Response(DATA['bin/xlnt.dll'], 'https://evil.example/x')):
            self.assertRaises(ValueError, nv.binaries, self.root, restore=True)
        self.assertFalse((self.root/'bin').exists())

    def test_symlinks_outside_root_are_refused(self):
        (self.root/'bin').symlink_to(self.outside, target_is_directory=True)
        self.assertRaises(ValueError, nv.binaries, self.root, restore=True)
        (self.root/'bin').unlink()
        (self.root/'bin').mkdir()
        (self.root/'bin/AICompilerDE.exe').symlink_to(self.outside/'planted.exe')
        self.assertRaises(ValueError, nv.binaries, self.root, restore=True)
        self.assertEqual(list(self.outside.iterdir()), [])
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
