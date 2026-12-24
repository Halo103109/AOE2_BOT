"""The exporter's own packages, written from a hand-made World, read by the model side.

No simulator, fit or PyTorch. Real exports go through the same `handoff.run` on the training machine.
"""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from tests.test_referee_export import META, SALT, family, game
from training.loop.protocol import encode
from training.referee_data import package, registry, replay, schema
from training.referee_value import contract, handoff, study


class Handoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """What `referee_export accept` leaves behind, in small."""
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.export = cls.root/'export'
        cls.study = registry.create(cls.export/'registry')

        def scene(name, split, n, end):
            return game(name, family(split, n), split, end=end, source='synthetic')
        cls.pack('data', [game('a', family('train'), 'train', end='timeout'),
                          game('b', family('train'), 'train', end='timeout'),
                          game('c', family('dev'), 'dev', end='timeout')])
        cls.pack('fixture', [scene('d', 'train', 1, 'win'), scene('e', 'train', 2, 'draw'),
                             scene('f', 'train', 3, 'score')], purpose='fixture')
        cls.pack('sealed', [scene('g', 'test', 0, 'win')], purpose='fixture', seal=cls.study.id)

    @classmethod
    def pack(cls, name, games, **meta):
        stage = package.staging(cls.export/name)
        package.write(stage, games, **{**META, **meta})
        return package.publish(stage, cls.export/name)

    def test_the_whole_handoff(self):
        report = handoff.run(self.export, self.root/'report')
        self.assertTrue(report['ok'], [c for c in report['checks'] if not c['ok']])
        names = {c['check'] for c in report['checks']}
        self.assertEqual(len(names), len(report['checks']))
        for damage, *_ in handoff.DAMAGE:
            for stop in ('exporter', 'reader', 'study'):
                self.assertIn(f'{damage} stops the {stop}', names)
        self.assertIn('no-decided-match/train', report['holds'])
        with self.assertRaisesRegex(ValueError, 'already exists'):
            handoff.run(self.export, self.root/'report')

    def test_a_missing_check_is_noticed(self):
        """The report fails when a damaged package is accepted, so a pass means something."""
        broken = self.root/'broken'
        shutil.copytree(self.export, broken, ignore=shutil.ignore_patterns('registry'))
        registry.create(broken/'registry')      # not the one the sealed package names
        report = handoff.run(broken, self.root/'broken-report')
        self.assertEqual([c['check'] for c in report['checks'] if not c['ok']], ['sealed package names its registry'])

    def test_each_seat_arrives_with_every_registered_column(self):
        x = contract.load(self.export/'data')
        self.assertEqual(x.values.shape[1:], (2, len(schema.FEATURE_NAMES)))
        self.assertEqual(x.grid.shape[1:], (2, len(schema.GRID_CHANNELS), 12, 12))
        self.assertFalse((x.target >= 0).any())
        self.assertFalse(x.manifest.synthetic)

    def test_an_export_request_can_be_named_before_the_export(self):
        run = study.Study(self.export/'fixture', study.fixture_plan(), self.root/'out', synthetic=True,
                          registry=self.study.root)
        path = self.root/'request.json'

        def named(games, **changes):
            path.write_bytes(encode(dict(dict(schema=replay.REQUEST, salt=SALT, fixture=True, seal=self.study.id, items=[
                dict(recording='absent.json', sha256=r, family=f) for f, r in games]), **changes)))
            return run._declared(path)
        sealed = package.manifest(self.export/'sealed')
        self.assertEqual(named(registry.games(sealed)), run._declared(self.export/'sealed'))
        self.assertIsNone(run._declared(self.export/'sealed')[1])       # invented games fill no planned task
        for changes in (dict(seal='0'*64), dict(fixture=False)):
            with self.assertRaisesRegex(ValueError, 'another experiment'):
                named(registry.games(sealed), **changes)
        known = run.manifest.raw['matches'][0]['recording']
        with self.assertRaisesRegex(ValueError, 'repeats known openings'):
            named([[family('test'), known]])
        with self.assertRaisesRegex(ValueError, 'open_family'):
            named([[family('train'), '1'*64]])
        json.loads(path.read_bytes())


if __name__ == '__main__':
    unittest.main()
