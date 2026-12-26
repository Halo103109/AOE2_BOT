"""One parent game for the seats, their Q forks and the referee: nothing else may pass for it.

Hand-written recordings, as in test_referee_collection. No world is stepped and no model is fitted.
"""
from copy import deepcopy
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.loop_cases import SIM, siege_profile
from tests.still_engine import still
from tests.test_referee_collection import Case, digest, finish, joined, plan, protocol, record, snapshot
from tools import referee_export as cli
from training.loop import archive, engines, pool, siege
from training.loop.experiment import Experiment
from training.loop.protocol import encode, load, sealed
from training.referee_data import batches, collection, joint, package, pilot, replay, schema, tasks
from training.referee_value import contract, readiness

ROOT = Path(__file__).resolve().parents[1]


class Forked(Case):
    """Every train and dev game has one Q start with two really different arms."""
    make = staticmethod(protocol)

    def study(self, base='rl-loop', skip=lambda identity: False, body=None):
        p = plan()
        p.update(cases=p['cases'][:1])
        body = body or self.make(p)
        frozen = collection.Frozen(body)
        home = super().study(base, lambda i: True, body)
        for split in schema.SPLITS:
            root = home/'reference'/split
            for name in ('results', 'schedule', 'counts'):
                (root/f'{name}.json.gz').unlink()
            finish(home, frozen, split, [record(root, frozen, p, j, snapshot(frozen, j, menu=2))
                                         for p, j in frozen.planned() if p['split'] == split])
        return home

    def row(self, folder, home=None):
        return next(r for r in collection.audit(home or self.home)['rows'] if r['key'] == folder.name)

    def rewrite(self, folder, change):
        """Change the documents of one game and make every digest fit again. The old files come back later."""
        kept = {p.name: p.read_bytes() for p in folder.iterdir()}
        names = ('summary', 'evidence', 'recording')
        summary, evidence, stored = (archive.read(folder/f'{n}.json.gz') for n in names)
        found = change(summary, evidence, stored)
        stored = found if isinstance(found, dict) and 'value' in found else stored      # or changed in place
        for name in kept:
            (folder/name).unlink()
        summary.update(evidence=archive.write(folder/'evidence.json.gz', evidence),
                       recording=archive.write(folder/'recording.json.gz', stored))
        archive.write(folder/'summary.json.gz', summary)
        row = self.row(folder)
        for name, data in kept.items():
            (folder/name).write_bytes(data)
        return row


class SeatTests(Forked):
    def refused(self, reason, change, folder=None):
        with self.subTest(reason):
            row = self.rewrite(folder or self.inside()[0], change)
            self.assertEqual(row['state'], 'invalid')
            self.assertRegex(row['reason'], reason)

    def test_real_forks_and_an_honest_absence_are_both_accepted(self):
        rows = {r['split']: r for r in collection.audit(self.home)['rows']}
        self.assertEqual({r['state'] for r in rows.values()}, {'recorded'})
        self.assertEqual(rows['train']['seats'], dict(planned=['value', 'clone', 'q'], decisions=18, natural=True, q=dict(
            probes=1, starts=1, forks=2, comparable=1, contrasts=1, states=dict(comparable=1))))
        self.assertIsNone(rows['calibration']['seats']['q'])
        folder = self.inside()[0]
        identity, job = next((p, j) for p, j in self.frozen.planned() if p['key'] == folder.name)
        shutil.rmtree(folder)
        record(folder.parents[1], self.frozen, identity, job)     # one legal action only
        row = self.row(folder)
        self.assertEqual((row['state'], row['seats']['q']['forks'], row['seats']['q']['states']),
                         ('recorded', 0, {'no-alternative': 1}))

    def test_a_recording_of_another_game_is_refused_whatever_its_digest(self):
        mirror, family = self.inside()[1:3]
        for other in (mirror, family, self.inside('dev')[0]):
            foreign = archive.read(other/'recording.json.gz')
            self.refused('trajectory of another game: .*match.*receipt', lambda s, e, r: foreign)
        # The other half of the pair: the parent is exchanged and the seat rows stay.
        foreign = archive.read(mirror/'evidence.json.gz')
        self.refused('snapshot of another opening: reverse', lambda s, e, r: e.update(foreign))
        only_q = archive.read(mirror/'recording.json.gz')['q']
        self.refused('Q forks of another game', lambda s, e, r: r.update(q=only_q))

        def whole_q(s, e, r):
            foreign = archive.read(mirror/'evidence.json.gz')
            r.update(q=foreign['branches'])
            e.update({k: foreign[k] for k in ('branches', 'probes')})
            s.update(probes=foreign['probes'])
        self.refused('Q fork of another parent: .*continuation.*parent', whole_q)

    def test_every_field_that_names_the_parent_is_compared(self):
        for task in ('value', 'clone'):
            for field, value in dict(match='0'*64, seat=2, family='opening-1', seed=1, split='dev', source='synthetic',
                                     target='loss', ending='resign', receipt='0'*64, continuation='0'*64,
                                     controller='0'*64, stop=240, count=8).items():
                self.refused(f'{task} trajectory of another game: {field}$',
                             lambda s, e, r: r[task][0][1].update({field: value}))
        for field, value in dict(id='0'*64, x=[1., 1., 1.], state={}, mask=[True]*3, tick=1, target='loss').items():
            self.refused('value row differs', lambda s, e, r: r['value'][0][0][3].update({field: value}))
        self.refused('clone row differs', lambda s, e, r: r['clone'][0][0][3].update(expert=1))
        self.refused('clone row differs', lambda s, e, r: r['clone'][0][0][3].update(teacher='0'*64))
        self.refused('value row differs', lambda s, e, r: r['value'][0][0][3].update(note='x'))
        self.refused('rows are missing or added', lambda s, e, r: r['value'][0][0].pop())
        self.refused('need one value trajectory', lambda s, e, r: r['value'].append(r['value'][0]))

        def both(s, e, r):      # decision and row agree with each other, but not with the sealed tape
            mine = [d for d in e['decisions'] if d['seat'] == 1]
            mine[3]['x'] = r['value'][0][0][3]['x'] = r['clone'][0][0][3]['x'] = [1., 1., 1.]
        self.refused('decisions differ from the recorded tape', both)
        self.refused('decisions differ from the recorded tape', lambda s, e, r: e['decisions'].pop())

    def test_missing_added_or_changed_q_never_passes(self):
        self.refused('other seat data than planned', lambda s, e, r: r.pop('q'))
        self.refused('Q forks of another game', lambda s, e, r: r.update(q=[]))

        def silent(s, e, r):
            r['q'], e['branches'] = [], []
        self.refused('differ in number', silent)

        def reported(status):
            def change(s, e, r):
                silent(s, e, r)
                e['probes'] = s['probes'] = [dict(requested=60, status=status)]
            return change
        self.refused('a reached Q probe is reported as missing', reported('not-reached'))
        self.refused('a reached Q probe is reported as missing', reported('same-boundary'))

        def forgotten(s, e, r):
            silent(s, e, r)
            e['probes'] = s['probes'] = []
        self.refused('planned Q probes are missing', forgotten)

        def won(s, e, r):
            for group in (e['branches'][0], r['q'][0]):
                group[1].update(target='win', score=1.)
        self.refused('Q fork contradicts its probe', won)
        self.refused('summary with other Q probes', lambda s, e, r: s['probes'][0].update(tick=6))

        def invented(s, e, r):
            r['q'] = []
        self.refused('other seat data than planned', invented, self.inside('calibration')[0])
        self.refused('Q evidence that was not planned', lambda s, e, r: s.update(probes=[1]) or e.update(probes=[1]),
                     self.inside('calibration')[0])

    def test_labels_need_the_recorded_cause(self):
        self.refused('recorded before terminal causes were kept', lambda s, e, r: s.pop('ending'))
        for cause in ('score', 'unheard'):      # points or an unknown cause decide nothing
            self.refused('label of the subject without its terminal cause', lambda s, e, r: s.update(ending=cause))
        self.refused('label of the opponent', lambda s, e, r: s['opponent'].update(target='win'))
        # Even a consistent record does not decide it: the referee's own replay names the cause.
        sha = archive.read(self.inside()[0]/'evidence.json.gz')['snapshot']['sha256']
        self.worker.ends[sha] = 'resign'
        with self.assertRaisesRegex(replay.Refused, 'incomplete_schedule: invalid-games/train'):
            self.collect()
        found = next(r for r in collection.audit(self.home, cache=batches.Cache(self.cache))['rows']
                     if r['recording'] == sha)
        self.assertRegex(found['reason'], 'another ending than the replay, by cause')

    def test_a_finished_replay_does_not_excuse_exchanged_rows(self):
        self.assertTrue(self.collect()['complete'])
        replayed = len(self.worker.replayed)
        copy = self.root/'copy'/self.home.name
        shutil.copytree(self.home, copy)
        keys = pilot.exchange_seats(copy)
        self.assertEqual({self.row(Path(k), copy)['state'] for k in keys}, {'invalid'})
        with self.assertRaisesRegex(replay.Refused, 'incomplete_schedule: invalid-games/train'):
            self.collect('again', home=copy)        # every replay is cached already
        with self.assertRaisesRegex(ValueError, 'sources do not support the ledger: train/.* of another game'):
            collection.confirm(self.root/'out', copy)
        self.assertEqual(len(self.worker.replayed), replayed)

    def test_an_older_ledger_is_only_a_diagnosis(self):
        self.collect()
        folder = self.root/'older'
        shutil.copytree(self.root/'out', folder)
        old = {k: v for k, v in load(folder/'ledger.json').items() if k != 'version'}
        old['rows'] = [dict({k: v for k, v in r.items() if k != 'seats'}, result=r['result'][:3]) for r in old['rows']]
        pilot._replace(folder/'ledger.json', sealed(collection._seal(dict(old, schema=collection.OLDER))))
        self.assertEqual(collection.confirm(folder)['holds'], sorted([collection.UNREAD, collection.UNBOUND]))
        with self.assertRaisesRegex(ValueError, 'seat recordings were never compared'):
            collection.confirm(folder, self.home)


class VersionTests(Forked):
    make = staticmethod(joined)

    def test_the_registered_producer_is_this_checkout(self):
        """Fails after any change to training/loop. Then register the new build as a new version on purpose."""
        self.assertEqual(schema.V3.sources['loop'], pool._tree(ROOT/'training/loop'))
        self.assertEqual(schema.V3.sources['siege'], siege.micro_id())
        self.assertEqual({k for k in schema.V2.sources if schema.V2.sources[k] != schema.V3.sources[k]}, {'loop'})
        for name in ('reference-pilot-v2', 'reference-pilot-v1', 'siege-hold-v2'):
            p = json.loads((ROOT/f'experiments/learning/{name}.json').read_bytes())
            self.assertEqual((p['engine'], schema.version_for(p['engine'])), (schema.PIN_V2, 'v3'))
            self.assertEqual([schema.version_for(p['engine'], b) for b in (schema.V2.build, schema.V3.build, digest('x'))],
                             ['v2', 'v3', 'v3'])
        self.assertEqual((schema.version_for(None), schema.version_for(engines.ORIGINAL)), ('v1', 'v1'))
        self.assertEqual(schema.V1.engine, {k: engines.ORIGINAL[k] for k in schema.V1.engine})
        with self.assertRaisesRegex(replay.Refused, 'engine_not_registered'):
            schema.version_for(dict(schema.PIN_V2, tree='0'*40))

    def test_a_joint_study_is_collected_under_its_own_version(self):
        report = self.collect()
        self.assertTrue(report['complete'], report['holds'])
        m = package.manifest(self.root/'out'/'package')
        self.assertEqual((m['schema'], m['engine']), ('aoe2.referee.v3', dict(schema.V3.engine, build=schema.V3.build)))
        self.assertEqual(m['feature_schema'], schema.V1.feature_schema)
        raw = json.loads((self.root/'out'/'request.json').read_bytes())
        self.assertEqual(raw['version'], 'v3')
        self.assertEqual(collection.confirm(self.root/'out', self.home)['holds'], [])
        # The model side reads it, and no identity equals one of v1.
        known = contract.manifest(self.root/'out'/'package').identity()
        old = self.study('old', body=protocol(dict(plan(), cases=plan()['cases'][:1])))
        self.collect('v1', home=old, cache=self.cache)
        other = contract.manifest(self.root/'v1'/'package').identity()
        self.assertEqual({k for k in known if known[k] != other[k]}, {'schema', 'engine'})
        with self.assertRaisesRegex(ValueError, 'packages from different experiments'):
            package.compatible([self.root/'out'/'package', self.root/'v1'/'package'])
        self.assertEqual(len(list((self.cache/'games').iterdir())), 24)      # nothing was shared
        with self.assertRaisesRegex(ValueError, 'cache of another version'):
            collection.audit(self.home, cache=batches.Cache(self.cache))
        for bad in ('v1', 'unknown', None):
            with self.assertRaisesRegex(replay.Refused, 'unknown_profile_version'):
                replay.request(dict(raw, version=bad), self.root)

    def test_new_engine_has_its_own_package_and_replay_cache(self):
        self.collect()
        p = dict(self.frozen.plan, engine=schema.PIN_V4)
        home = self.study('new', body=protocol(p, engine=schema.V4.build))
        self.collect('new-engine', home=home, cache=self.cache)
        m = package.manifest(self.root/'new-engine/package')
        self.assertEqual((m['schema'], m['engine']), ('aoe2.referee.v4', dict(schema.V4.engine, build=schema.V4.build)))
        self.assertEqual(collection.confirm(self.root/'new-engine', home)['holds'], [])
        with self.assertRaisesRegex(ValueError, 'packages from different experiments'):
            package.compatible([self.root/'out/package', self.root/'new-engine/package'])
        with self.assertRaisesRegex(ValueError, 'cache of another version'):
            collection.audit(home, cache=batches.Cache(self.cache, 'v3'))
        self.assertEqual(len(list((self.cache/'games').iterdir())), 24)

    def test_games_of_the_earlier_producer_keep_their_own_version(self):
        """Read under v2 as before. No package, cache or identity is shared with v3."""
        old = self.study('old', body=joined(profile=schema.V2))
        self.collect('v2', home=old, cache=self.root/'cache-v2')
        m = package.manifest(self.root/'v2'/'package')
        self.assertEqual((m['schema'], m['engine']['build']), ('aoe2.referee.v2', schema.V2.build))
        self.assertEqual(collection.confirm(self.root/'v2', old)['holds'], [])
        self.collect()
        with self.assertRaisesRegex(ValueError, 'packages from different experiments'):
            package.compatible([self.root/'out'/'package', self.root/'v2'/'package'])
        with self.assertRaisesRegex(ValueError, 'cache of another version'):
            collection.audit(old, cache=batches.Cache(self.cache, 'v3'))

    def test_another_producer_or_engine_is_refused_before_any_game(self):
        for changes, reason in ((dict(engine=digest('other loop')), 'study_of_an_unregistered_producer'),
                                (dict(plan=dict(plan(), engine=dict(schema.PIN_V2, kernel='0'*64), profile={})),
                                 'engine_not_registered')):
            with self.assertRaisesRegex(replay.Refused, reason):
                collection.Frozen(dict(joined(), **changes))
        self.collect()
        folder = self.root/'out'/'package'
        m = json.loads((folder/package.MANIFEST).read_bytes())
        build = digest('other loop')
        m['engine']['build'] = build
        for row in m['matches']:
            row['engine'] = build
        pilot._replace(folder/package.MANIFEST, dict(m, package=digest({k: v for k, v in m.items() if k != 'package'})))
        with self.assertRaisesRegex(ValueError, 'producer that is not registered'):
            package.manifest(folder)

    def test_a_sealed_schedule_carries_its_version(self):
        made = collection.plan_sealed(self.home, 2)
        given = {r['task']: dict(recording=f'/absent/{r["task"]}', sha256=digest(r['task']),
                                 identity=digest(r['expected'])) for r in made['jobs']}
        raw = collection.sealed_request(self.home, made, given, '0'*64)
        self.assertEqual((raw['version'], made['engine']), ('v3', schema.V3.build))
        with self.assertRaisesRegex(replay.Refused, 'sealed_task_mismatch'):
            replay.request(dict(raw, schedule=dict(made, engine='0'*64)), self.root)


class QualityTests(Forked):
    make = staticmethod(joined)

    def test_one_partial_study_is_described_for_both_sides_and_fits_nothing(self):
        for split in ('dev', 'calibration'):
            shutil.rmtree(self.home/'reference'/split)
        root = self.home/'reference/train'
        for name in ('results', 'counts'):
            (root/f'{name}.json.gz').unlink()
        shutil.rmtree(self.inside()[3])
        before = self.tree(self.home.parent)
        alone = joint.report(self.home)
        self.assertEqual(alone['partitions']['train']['referee']['verified'], 0)
        self.assertIn('collection/no-collection', alone['fits']['referee']['reasons'])
        self.collect('part', partial=True)
        got = joint.report(self.home, self.root/'part')
        train = got['partitions']['train']
        self.assertEqual((got['status'], got['version'], train['planned'], train['states']),
                         ('INCOMPLETE', 'v3', 4, dict(missing=1, recorded=3)))
        self.assertEqual([train['parents'][k] for k in ('natural', 'natural_families', 'causes')],
                         [3, 2, {'win/conquest': 3}])
        self.assertEqual((train['q']['forks'], train['q']['comparable'], train['q']['families']), (6, 3, 2))
        self.assertEqual((train['referee'], train['shared_natural_families']),
                         (dict(verified=3, families=2, decided=3, draw=0, unresolved=0), 2))
        self.assertEqual(set(got['fits']), {'clone', 'value', 'q', 'referee'})
        self.assertTrue(all(f['refused'] for f in got['fits'].values()))
        self.assertIn('no-comparable-start/dev', got['fits']['q']['reasons'])
        self.assertIn('no-natural-opening/calibration', got['fits']['value']['reasons'])
        self.assertIn('collection/missing-games/train', got['fits']['referee']['reasons'])
        self.assertEqual(self.tree(self.home.parent), before)
        with redirect_stdout(io.StringIO()) as text:
            code = cli.main(['quality', str(self.home), '--collection', str(self.root/'part'), '--output',
                             str(self.root/'quality.json')])
        self.assertEqual((code, json.loads(text.getvalue())), (3, json.loads(encode(got))))
        self.assertEqual(load(self.root/'quality.json'), json.loads(encode(got)))

    def test_natural_games_without_a_comparable_q_start_do_not_open_the_q_fit(self):
        frozen = self.frozen
        for split in ('train', 'dev'):
            root = self.home/'reference'/split
            (root/'results.json.gz').unlink()
            summaries = []
            for p, j in frozen.planned():
                if p['split'] == split:
                    shutil.rmtree(root/'games'/p['key'])
                    summaries.append(record(root, frozen, p, j))
            archive.write(root/'results.json.gz', summaries)
        self.collect()
        got = joint.report(self.home, self.root/'out')
        self.assertEqual((got['fits']['referee']['reasons'], got['fits']['value']['reasons']), ([], []))
        self.assertLessEqual({'no-comparable-start/train', 'no-comparable-start/dev'}, set(got['fits']['q']['reasons']))
        self.assertEqual(got['partitions']['train']['q']['states'], {'no-alternative': 4})
        pilot_plan = deepcopy(frozen.body)
        pilot_plan['plan']['purpose'] = 'reference-pilot'
        home = self.study('pilot', body=pilot_plan)
        self.collect('whole', home=home, cache=self.root/'other')
        fits = joint.report(home, self.root/'whole')['fits']
        self.assertEqual({k: f['reasons'] for k, f in fits.items() if k != 'q'},
                         dict.fromkeys(('clone', 'value', 'referee'), ['pilot-plan-never-fits']))
        # The referee's own fit reads the purpose from the protocol inside the collection.
        for folder, purpose in (('whole', 'reference-pilot'), ('out', None)):
            manifest = contract.manifest(self.root/folder/'package')
            self.assertEqual(readiness.bind(self.root/folder, manifest)['purpose'], purpose)


@SIM
class StillTests(unittest.TestCase):
    """The real runner, archive, forks, seat rows and measurement on a world where only the clock runs."""
    def test_one_open_parent_serves_seats_forks_and_referee(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the joint study names AOE2_sim a4d23fc2')
        spec = spec_from_file_location('loop_reference_pilot', ROOT/'tools/loop_reference_pilot.py')
        tool = module_from_spec(spec)
        spec.loader.exec_module(tool)

        def isolated(engine, job, *, timeout, version):
            job = json.loads(encode(dict(job, version=version)))
            return json.loads(encode(tasks.engine_forms(job['games'], job['book']) if job['task'] == 'configs'
                                     else batches.replay_batch(job)))
        with TemporaryDirectory() as path, still(end=75), patch.object(engines, 'checkout'), \
                patch.object(replay, 'isolated', isolated), patch.object(replay, 'checkout'), \
                patch.object(replay, 'identities', lambda version: digest(pool.build_id())), \
                redirect_stdout(io.StringIO()):
            base = Path(path)
            frozen = tool.reference.build(ROOT/'experiments/learning/reference-pilot-v2.json', siege_profile(base))
            run = Experiment(frozen, base/'data')
            tool.freeze(run)
            tool.collect(run, 1)
            proved = tool.replay(run, 1, branches=True)
            report = collection.collect(run.home, base/'part', engine=base/'engine', cache=base/'cache', partial=True)
            got = joint.report(run.home, base/'part')
            row = next(r for r in collection.confirm(base/'part', run.home)['rows'] if r['state'] == 'verified')
        self.assertEqual((proved['total']['forks_replayed'], report['summary']['matches'], report['complete']), (1, 1, False))
        self.assertEqual((row['ending'], row['seats']['natural'], row['seats']['q']['forks']),
                         (['decided', 'conquest'], True, 4))
        # Every order was refused on this world, so four real forks still give no Q label.
        self.assertEqual((got['partitions']['train']['q']['forks'], got['partitions']['train']['q']['comparable']), (4, 0))
        self.assertIn('no-comparable-start/train', got['fits']['q']['reasons'])
        self.assertTrue(all('pilot-plan-never-fits' in f['reasons'] for f in got['fits'].values()))


if __name__ == '__main__':
    unittest.main()
