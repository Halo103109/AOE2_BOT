"""Small synthetic archives only. No study, simulator, network or user file is touched."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

from training.loop import archive, transfer
from training.loop.protocol import digest, encode, sealed

VERSIONS = dict(bot='a'*40, sim='b'*40, torch='2.8.0+cu126')
PROTOCOL = dict(plan=dict(name='tiny'), openings=dict(train=[5, 7], test=[11]),
                engine=digest('engine'), profile=dict(rules=digest('rules')))
STUDY = 'tiny-'+digest(PROTOCOL)[:16]


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


class TransferTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp/'colab'/'rl-loop'
        self.home = self.root/STUDY
        self.bundle = self.tmp/'stage.tar'
        self.manifest = self.tmp/'stage.tar.manifest.json'
        self.new = self.tmp/'local'/'rl-loop'
        archive.write(self.home/'protocol.json.gz', PROTOCOL)
        archive.write(self.home/'heads'/'clone'/'epoch-000001.json.gz', dict(epoch=1))
        shard = dict(rows=[1, 2])
        archive.write(self.home/'reference'/'train'/'datasets'/'value'/f'{digest(shard)}.json.gz', shard)
        for seed in (5, 7, 11):
            archive.write(self.root/'openings'/f'{seed}.json.gz', dict(seed=seed))
        archive.write(self.root/'champions'/'ledger'/'00000000.json.gz', dict(sequence=0))

    def pack(self, **kwargs):
        return transfer.pack(self.root, STUDY, self.bundle, VERSIONS, **kwargs)

    def refuse_pack(self, message):
        with self.assertRaisesRegex((ValueError, OSError), message):
            self.pack()
        self.assertFalse(self.bundle.exists() or self.manifest.exists())

    def forge(self, members, files=None):
        """A self-consistent manifest around arbitrary tar members."""
        body = json.loads(self.manifest.read_bytes())['body']
        with tarfile.open(self.bundle, 'w') as tar:
            for info, content in members:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        raw = self.bundle.read_bytes()
        files = body['files'] if files is None else files
        body.update(files=files, count=len(files), bytes=sum(f['size'] for f in files),
                    bundle=dict(size=len(raw), sha256=transfer.sha256(raw).hexdigest()))
        self.manifest.write_bytes(encode(sealed(body)))

    def refuse_bundle(self, message, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            transfer.verify(self.bundle, **kwargs)
        with self.assertRaisesRegex(ValueError, message):
            transfer.restore(self.bundle, self.new, **kwargs)
        self.assertFalse(self.new.exists())
        self.assertFalse(self.new.parent.exists() and any(self.new.parent.iterdir()))

    def test_round_trip_is_exact_and_limited_to_one_study(self):
        expected = tree(self.root)
        (self.root/'.env').write_text('SECRET=1')
        archive.write(self.root/('other-'+'0'*16)/'protocol.json.gz', dict(other=True))
        report = self.pack(records=True)
        self.assertEqual((report['count'], report['study']), (len(expected), digest(PROTOCOL)))
        self.assertEqual(report['areas'], {STUDY: 3, 'openings': 3, 'champions': 1})
        self.assertEqual(report['versions'], VERSIONS)
        key = report['manifest_sha256']
        self.assertEqual(transfer.verify(self.bundle, records=True, expected=key, versions=VERSIONS), report)
        self.assertEqual(transfer.restore(self.bundle, self.new, records=True, expected=key), report)
        self.assertEqual(tree(self.new), expected)
        self.assertEqual([p.name for p in self.new.parent.iterdir()], ['rl-loop'])
        with tarfile.open(self.bundle) as tar:
            self.assertEqual({(m.uid, m.gid, m.uname, m.gname, m.mtime) for m in tar}, {(0, 0, '', '', 0)})
        again = self.tmp/'again.tar'
        transfer.pack(self.new, STUDY, again, VERSIONS)
        self.assertEqual(again.read_bytes(), self.bundle.read_bytes())

    def test_unrecognized_source_files_are_refused(self):
        # On Windows opening nul.json.gz writes to the NUL device and creates
        # no directory entry. Test the same portable path filter directly.
        for device in ('nul', 'con', 'prn', 'aux', 'com1', 'lpt2'):
            self.assertFalse(transfer._allowed(f'{STUDY}/{device}.json.gz', STUDY))
            self.assertFalse(transfer._allowed(f'{STUDY}/{device}/x.json.gz', STUDY))
        for name in (f'{STUDY}/.env', f'{STUDY}/heads/.partial-x', f'{STUDY}/notes.txt', f'{STUDY}/Upper.json.gz',
                     f'{STUDY}/a.b/x.json.gz', 'openings/key.json.gz',
                     'openings/007.json.gz', 'champions/secret.json.gz'):
            with self.subTest(name=name):
                path = self.root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'x')
                self.refuse_pack('unrecognized')
                path.unlink()
        self.pack()

    def test_source_links_are_refused(self):
        outside = self.tmp/'outside'
        archive.write(outside/'x.json.gz', dict(private=True))
        for name, target in ((f'{STUDY}/x.json.gz', outside/'x.json.gz'), (f'{STUDY}/linked', outside),
                             (f'{STUDY}/dangling.json.gz', outside/'none')):
            with self.subTest(name=name):
                (self.root/name).symlink_to(target)
                self.refuse_pack('ordinary')
                (self.root/name).unlink()
        os.rename(self.root/'champions', self.tmp/'champions')
        (self.root/'champions').symlink_to(self.tmp/'champions')
        self.refuse_pack('ordinary')
        (self.root/'champions').unlink()
        alias = self.tmp/'alias'/'rl-loop'
        alias.parent.mkdir()
        alias.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, 'ordinary'):
            transfer.pack(alias, STUDY, self.bundle, VERSIONS)

    def test_scope_and_versions_are_checked_before_writing(self):
        cases = [(self.root.parent, STUDY, self.bundle, VERSIONS), (self.root, '../'+STUDY, self.bundle, VERSIONS),
                 (self.root, 'openings', self.bundle, VERSIONS),
                 (self.root, STUDY, self.root/'stage.tar', VERSIONS),
                 (self.root, STUDY, self.bundle, dict(VERSIONS, bot='main')),
                 (self.root, STUDY, self.bundle, dict(bot='a'*40, sim='b'*40))]
        for args in cases:
            with self.subTest(args=args[:3]), self.assertRaises(ValueError):
                transfer.pack(*args)
            self.assertFalse(args[2].exists())

    def test_incomplete_or_mislabelled_study_is_refused(self):
        (self.root/'openings'/'11.json.gz').unlink()
        self.refuse_pack('opening reservations')
        archive.write(self.root/'openings'/'11.json.gz', dict(seed=11))
        (self.home/'protocol.json.gz').unlink()
        self.refuse_pack('never frozen')
        archive.write(self.home/'protocol.json.gz', dict(PROTOCOL, engine=digest('changed')))
        self.refuse_pack('match its protocol')

    def test_existing_outputs_are_kept(self):
        for path in (self.bundle, self.manifest):
            path.write_bytes(b'keep')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                self.pack()
            self.assertEqual(path.read_bytes(), b'keep')
            path.unlink()

    def test_active_stage_and_interruption_leave_no_bundle(self):
        original = tarfile.TarFile.addfile

        def writer(tar, info, source):
            original(tar, info, source)
            archive.write(self.home/'late.json.gz', dict(late=True))

        with patch.object(tarfile.TarFile, 'addfile', writer):
            self.refuse_pack('changed while packing')
        for target in ('training.loop.transfer.os.fsync', 'tarfile.TarFile.addfile'):
            with patch(target, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                self.pack()
            self.assertFalse(self.bundle.exists() or self.manifest.exists())
        self.pack()

    def test_damage_and_missing_manifest(self):
        report = self.pack()
        raw = self.bundle.read_bytes()
        for damaged in (raw[:-1], raw[:len(raw)//2], b'', raw[:600]+bytes([raw[600] ^ 1])+raw[601:], raw+b'x'):
            self.bundle.write_bytes(damaged)
            self.refuse_bundle('damaged')
        self.bundle.write_bytes(raw)
        self.refuse_bundle('digest', expected='0'*64)
        self.refuse_bundle('versions', versions=dict(torch='2.9.0'))
        text = self.manifest.read_bytes()
        self.manifest.write_bytes(text.replace(b'"count":7', b'"count":6'))
        self.refuse_bundle('digest')
        self.manifest.unlink()
        self.refuse_bundle('missing manifest')
        self.manifest.write_bytes(text)
        self.assertEqual(transfer.verify(self.bundle), report)

    def test_forged_lists_and_members(self):
        self.pack()
        files = json.loads(self.manifest.read_bytes())['body']['files']
        content = tree(self.root)

        def members(names):
            return [(tarfile.TarInfo(n), content[n]) for n in names]

        names = [f['path'] for f in files]
        self.forge(members(names))
        transfer.verify(self.bundle)
        for label, listed in dict(missing=names[:-1], extra=names+names[-1:], repeated=[names[0], *names],
                                  swapped=names[::-1]).items():
            with self.subTest(members=label):
                self.forge(members(listed))
                self.refuse_bundle('member')
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE, tarfile.FIFOTYPE):
            with self.subTest(kind=kind):
                rows = members(names)
                rows[1][0].type, rows[1][0].linkname = kind, '/etc/hosts'
                self.forge([(i, b'' if i is rows[1][0] else c) for i, c in rows])
                self.refuse_bundle('member')
        rows = members(names)
        rows[1] = rows[1][0], bytes(len(rows[1][1]))
        self.forge(rows)
        self.refuse_bundle('damaged member')
        for bad in ('../x.json.gz', '/x.json.gz', f'{STUDY}/../x.json.gz', f'{STUDY}/./x.json.gz',
                    f'{STUDY}//x.json.gz', f'{STUDY}\\x.json.gz', 'C:/x.json.gz', f'{STUDY}/X.json.gz',
                    f'{STUDY}/x.json.gz\n', f'{STUDY.upper()}/x.json.gz', f'{STUDY}/é.json.gz', 'other/x.json.gz'):
            with self.subTest(path=bad):
                self.forge([], sorted([*files, dict(files[0], path=bad)], key=lambda f: f['path']))
                self.refuse_bundle('unsafe')
        self.forge([], sorted([*files, files[0]], key=lambda f: f['path']))
        self.refuse_bundle('repeated')
        kept = [n for n in names if n != 'openings/11.json.gz']
        self.forge(members(kept), [f for f in files if f['path'] in kept])
        self.refuse_bundle('opening reservations')

    def test_records_are_opened_on_request(self):
        shard = next((self.home/'reference').rglob('*.json.gz'))
        original = shard.read_bytes()
        archive.write(self.tmp/'other.json.gz', dict(rows=[3]))
        # Not gzip, then a valid seal stored under another content address.
        for content in (b'not a record', (self.tmp/'other.json.gz').read_bytes()):
            shard.write_bytes(content)
            with self.assertRaisesRegex(ValueError, 'unreadable record'):
                self.pack(records=True)
            self.assertFalse(self.bundle.exists())
            self.pack()
            transfer.verify(self.bundle)
            self.refuse_bundle('unreadable record', records=True)
            self.bundle.unlink()
            self.manifest.unlink()
        shard.write_bytes(original)
        self.pack(records=True)

    def test_restore_never_touches_an_existing_destination(self):
        self.pack()
        self.new.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'new'):
            transfer.restore(self.bundle, self.new)
        self.new.rmdir()
        self.new.symlink_to(self.tmp/'nowhere')
        with self.assertRaisesRegex(ValueError, 'new'):
            transfer.restore(self.bundle, self.new)
        self.new.unlink()
        with self.assertRaisesRegex(ValueError, 'new'):
            transfer.restore(self.bundle, self.tmp/'elsewhere')
        rename = os.rename

        def late(source, target):
            Path(target).mkdir()
            (Path(target)/'result').write_text('keep')
            rename(source, target)

        with patch('training.loop.transfer.os.rename', late), self.assertRaises(OSError):
            transfer.restore(self.bundle, self.new)
        self.assertEqual(tree(self.new), dict(result=b'keep'))
        self.assertEqual([p.name for p in self.new.parent.iterdir()], ['rl-loop'])

    def test_interrupted_restore_exposes_nothing(self):
        self.pack()
        with patch('training.loop.transfer.os.rename', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                transfer.restore(self.bundle, self.new)
        self.assertEqual(list(self.new.parent.iterdir()), [])
        transfer.restore(self.bundle, self.new)
        self.assertEqual(tree(self.new), tree(self.root))

    def test_large_files_are_streamed(self):
        (self.home/'large.json.gz').write_bytes(bytes(24 << 20))
        tracemalloc.start()
        try:
            self.pack()
            transfer.restore(self.bundle, self.new)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 8 << 20)

    def test_command_line(self):
        def run(*args):
            out = io.StringIO()
            with redirect_stdout(out):
                transfer.main([str(a) for a in args])
            return json.loads(out.getvalue())

        flags = [v for k in VERSIONS for v in ('--'+k, VERSIONS[k])]
        report = run('pack', self.root, STUDY, self.bundle, *flags, '--meta', 'stage=reference')
        self.assertEqual(report['versions'], dict(VERSIONS, stage='reference'))
        pin = ('--manifest-sha256', report['manifest_sha256'])
        self.assertEqual(run('verify', self.bundle, '--records', *pin, *flags), report)
        self.assertEqual(run('restore', self.bundle, self.new, *pin), report)
        with self.assertRaisesRegex(SystemExit, 'refused'):
            run('restore', self.bundle, self.new)


if __name__ == '__main__':
    unittest.main()
