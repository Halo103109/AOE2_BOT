from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import net_early_run as batch, project_data


class EarlyIndex(unittest.TestCase):
    def test_resume_pinned_result(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            index = root/'indices'
            value = {'values': [1, 2, 3]}
            path = project_data.publish('simulations', 'ab-early-train-0',
                                        lambda p: p.write_text(json.dumps(value)), directory=root)
            with (patch.object(batch.pairs, 'verify') as verify,
                  patch.object(batch.pairs, 'run', return_value=value) as run,
                  patch.object(batch.pairs, 'seal', return_value=path)):
                for _ in range(2):
                    found = batch.part_file(index, root, 'train', 0, None, None)
                    self.assertEqual(path, found)
                run.assert_called_once()
                self.assertEqual(verify.call_count, 2)
                self.assertEqual(batch.status(index, root)['train']['encounters'], 1024)
                f = index/'train-0.json'
                meta = json.loads(f.read_bytes())
                self.assertEqual(meta['sha256'], sha256(path.read_bytes()).hexdigest())
                self.assertFalse(Path(meta['path']).is_absolute())
                f.write_text(json.dumps(dict(meta, sha256='0'*64)), encoding='utf8')
                with self.assertRaises(ValueError):
                    batch.part_file(index, root, 'train', 0, None, None)
                run.assert_called_once()

    def test_foreign_index(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = project_data.publish('matches', 'abc', lambda p: p.write_text('{}'), directory=root)
            (root/'train-0.json').write_text(json.dumps(dict(path=str(path))), encoding='utf8')
            for split, part in (('train', 0), ('test', False), ('test', -1), ('../part', 1)):
                with self.assertRaises(ValueError):
                    batch.lookup(root, root, split, part)
