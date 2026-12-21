import hashlib, json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from tools import net_notebook as nb

RECEIPT = json.loads(nb.TRAIN.read_bytes())


def _write_run(root):
    run = root / 'run'
    run.mkdir()
    summary = dict(RECEIPT, history=[dict(step=i) for i in RECEIPT['validation_steps']])
    blobs = {'summary.json': (json.dumps(summary, sort_keys=True) + '\n').encode('utf8'),
             'model.json': b'{"synthetic":true}\n', 'checkpoint.pt': b'synthetic-ckpt-' * 40000}
    for name, blob in blobs.items():
        (run / name).write_bytes(blob)
    lock = root / 'train.json'
    lock.write_text(json.dumps({'files': {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}}), encoding='utf8')
    return run, lock, summary, blobs


class NetStatusTests(unittest.TestCase):
    def test_status_verification_and_states(self):
        with TemporaryDirectory() as tmp:
            run, lock, summary, blobs = _write_run(Path(tmp))
            with patch.object(nb, 'TRAIN', lock), patch.object(nb.hashlib, 'file_digest', wraps=hashlib.file_digest) as spy:
                for target in (run, run / 'summary.json'):
                    info = nb.status(target)
                    self.assertEqual((info['phase'], info['step'], info['selected'], info['selected_step']), ('completed', 2400, 73, 2400))
                self.assertEqual(spy.call_count, 6)
            tampered = (json.dumps(dict(summary, changes=summary['changes'] + 1), sort_keys=True) + '\n').encode('utf8')
            with patch.object(nb, 'TRAIN', lock):
                for name, payload in (('checkpoint.pt', b'placeholder'), ('model.json', b'placeholder'), ('summary.json', tampered)):
                    (run / name).write_bytes(payload)
                    info = nb.status(run)
                    self.assertEqual((info['phase'], info['step'], info['selected']), ('unverified', 2400, 73), name)
                    (run / name).write_bytes(blobs[name])
                for fn in (lambda: (run / 'checkpoint.pt').write_bytes(b''), lambda: (run / 'checkpoint.pt').unlink(),
                           lambda: ((run / 'checkpoint.pt').write_bytes(b'x'), (run / 'model.json').unlink())):
                    fn()
                    self.assertEqual(nb.status(run)['phase'], 'incomplete')
                (run / 'checkpoint.pt').unlink()
                (run / 'checkpoint.pt').mkdir()
                self.assertRaises(ValueError, nb.status, run)
                for overrides, expect in ((dict(history=[dict(step=200)]), dict(phase='incomplete', steps=[200])),
                                          (dict(id=['wrong'] + summary['id'][1:]), dict(phase='wrong_job'))):
                    (run / 'summary.json').write_text(json.dumps(dict(summary, **overrides)), encoding='utf8')
                    self.assertEqual(nb.status(run), expect)
                (run / 'summary.json').write_text(json.dumps(dict(summary, selected=17)), encoding='utf8')
                self.assertRaises(ValueError, nb.status, run)
                (run / 'summary.json').unlink()
                self.assertRaises(FileNotFoundError, nb.status, run)

    def test_rejects_symlinks(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            run, lock, _, blobs = _write_run(base)
            with patch.object(nb, 'TRAIN', lock):
                for name, blob in blobs.items():
                    target = base / f'ext-{name}'
                    target.write_bytes(blob)
                    (run / name).unlink()
                    try:
                        (run / name).symlink_to(target)
                    except (OSError, NotImplementedError) as exc:
                        self.skipTest(f'symlinks unavailable: {exc}')
                    self.assertRaises(ValueError, nb.status, run)
                    (run / name).unlink()
                    (run / name).write_bytes(blob)
                for link, dest, arg in ((base / 'run-link', run, base / 'run-link'), (run / 'checkpoint.pt', base / 'missing', run)):
                    link.unlink(missing_ok=True)
                    link.symlink_to(dest)
                    self.assertRaises(ValueError, nb.status, arg)
