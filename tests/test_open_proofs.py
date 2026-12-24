"""Which file proves which game in which role. Hand-written recordings, no simulator and no match."""
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import test_referee_collection as cases
from training.loop import archive, pool, siege
from training.loop.protocol import digest
from training.open_data import proofs
from training.referee_data import collection, schema


class ProofTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(collection, 'PUBLIC_RULES', digest(cases.RULES)))

    def study(self, profile, menu=2):
        """(home, frozen, order, [(job, summary, evidence)]) of the first two training games."""
        p = cases.plan()
        p.update(cases=p['cases'][:1])
        frozen = collection.Frozen(cases.joined(p, profile))
        home, rows = self.root/frozen.name, []
        for identity, job in [x for x in frozen.planned() if x[0]['split'] == 'train'][:2]:
            root = home/'reference/train'
            s = cases.record(root, frozen, identity, job, cases.snapshot(frozen, job, menu=menu))
            rows.append((job, s, archive.read(root/'games'/s['artifact']/'evidence.json.gz', s['evidence'])))
        return home, frozen.body, dict(code=profile.sources), rows

    @staticmethod
    def bare(job, summary, evidence, forks):
        """The nine facts as the code of PR79 and PR83 wrote them, spelled out here on purpose."""
        return dict(summary=digest(summary), match=summary['match'], snapshot=evidence['snapshot']['sha256'],
                    ending=summary['ending'], frames=len(evidence['snapshot']['body']['tape']),
                    decisions=len(evidence['decisions']), probes=len(evidence['branches']),
                    forks=2*len(evidence['branches']) if forks else 0, branches=forks)

    def judge(self, study, content, role=proofs.FORKS, game=0):
        """What the reader says about this content filed as the proof of one game."""
        home, frozen, order, rows = study
        job, summary, evidence = rows[game]
        path = home/'pilot'/proofs.FOLDERS[role]/f'{digest(job)}.json.gz'
        path.unlink(missing_ok=True)
        if isinstance(content, bytes):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        elif content is not None:
            archive.write(path, content)
        whole = proofs.problem(home, frozen, order, job, summary, role, lambda: evidence)
        quick = proofs.problem(home, frozen, order, job, summary, role)
        self.assertTrue(whole or not quick, 'the quick look refused a valid proof')
        return whole

    def test_the_earlier_proofs_stay_valid_in_their_own_role_only(self):
        study = self.study(schema.V2)
        parent, forks = (self.bare(*study[3][0], k) for k in (False, True))
        self.assertEqual((forks['probes'], forks['forks']), (1, 2))
        self.assertIsNone(self.judge(study, forks))
        self.assertIsNone(self.judge(study, parent, proofs.PARENT))
        # The reported case: the bytes of a parent proof in the folder of the fork proofs, and the reverse.
        self.assertEqual(self.judge(study, parent), 'differs in branches, forks')
        self.assertEqual(self.judge(study, forks, proofs.PARENT), 'differs in branches, forks')
        self.assertEqual(self.judge(study, None), 'missing')

    def test_every_other_file_is_no_proof(self):
        study = self.study(schema.V2)
        forks, other = (self.bare(*study[3][i], True) for i in (0, 1))
        self.assertIn('match', self.judge(study, other))             # one proof filed for two games
        self.assertIsNone(self.judge(study, other, game=1))
        for name in forks:
            self.assertEqual(self.judge(study, {k: v for k, v in forks.items() if k != name}), 'differs in '+name)
        changes = dict(summary='0'*64, match='0'*64, snapshot='0'*64, ending='timeout', frames=1, decisions=0,
                       probes=0, forks=1, branches=1)
        self.assertEqual(set(changes), set(forks))
        for name, value in changes.items():         # 1 is not True
            self.assertEqual(self.judge(study, dict(forks, **{name: value})), 'differs in '+name)
        self.assertEqual(self.judge(study, dict(forks, note='x')), 'differs in note')
        short = {k: forks[k] for k in ('summary', 'ending', 'forks')}       # as PR77 wrote it
        for content in (short, dict(summary=forks['summary']), {}):
            self.assertIn('branches', self.judge(study, content))
        self.assertEqual(self.judge(study, [forks]), 'differs in form')
        archive.write(self.root/'whole.json.gz', forks)
        raw = (self.root/'whole.json.gz').read_bytes()
        for content in (raw[:-20], b'', b'x', gzip.compress(b'{"body": {}')):
            self.assertRegex(self.judge(study, content), 'unreadable')

    def test_a_game_without_forks_has_a_fork_proof_that_says_so(self):
        for profile in (schema.V2, schema.V3):
            study = self.study(profile, menu=1)
            job, summary, evidence = study[3][0]
            self.assertEqual(evidence['branches'], [])
            honest, parent = (proofs.expected(*study[1:3], job, summary, r, evidence) for r in (proofs.FORKS, proofs.PARENT))
            self.assertEqual((honest['branches'], honest['probes'], honest['forks']), (True, 0, 0))
            self.assertIsNone(self.judge(study, honest))
            self.assertIn('branches', self.judge(study, parent))

    def test_a_new_proof_also_names_study_game_role_code_and_every_start(self):
        study = self.study(schema.V3)
        job, summary, evidence = study[3][0]
        good = proofs.expected(*study[1:3], job, summary, proofs.FORKS, evidence)
        self.assertEqual({k: good[k] for k in self.bare(*study[3][0], True)}, self.bare(*study[3][0], True))
        probe, = summary['probes']
        self.assertEqual(good['groups'], [[probe['start'], probe['tick'], 2, probe['attempts']]])
        self.assertIsNone(self.judge(study, good))
        changes = dict(schema='x', study='0'*64, job='0'*64, role=proofs.PARENT, code=schema.V2.sources, groups=[])
        for name, value in changes.items():
            self.assertEqual(self.judge(study, dict(good, **{name: value})), 'differs in '+name)
        # What the earlier code wrote is not enough for a study of this code.
        self.assertEqual(self.judge(study, self.bare(*study[3][0], True)), 'differs in '+', '.join(sorted(changes)))

    def test_producers_are_told_apart_without_a_simulator(self):
        self.assertEqual(proofs.EARLIER[schema.V2.sources['loop']]['siege'], schema.V2.sources['siege'])
        old, new = self.study(schema.V2), self.study(schema.V3)
        self.assertEqual(proofs.producer(*old[1:3]), '52e5426e4158b34be2e2a225127cae9f64ab4703')
        self.assertEqual(proofs.producer(*new[1:3]), 'current')
        self.assertEqual({k: schema.V3.sources[k] for k in ('loop', 'siege')},
                         dict(loop=pool._tree(Path(pool.__file__).parent), siege=siege.micro_id()))
        with self.assertRaisesRegex(ValueError, 'other code than the study'):
            proofs.producer(old[1], new[2])
        for part in ('sim', 'loop', 'siege'):
            code = dict(schema.V2.sources, **{part: '0'*64})
            strange = dict(old[1], engine=digest(code))
            self.assertIsNone(proofs.producer(strange, dict(code=code)))
            study = (old[0], strange, dict(code=code), old[3])
            self.assertEqual(self.judge(study, self.bare(*old[3][0], True)), 'unknown-producer')


if __name__ == '__main__':
    unittest.main()
