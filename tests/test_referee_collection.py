"""The collection of one frozen study, on hand-written recordings. No world is stepped and no model is fitted.

Real recordings are covered by test_referee_collection_engine, which needs the pinned engine.
"""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from functools import lru_cache
import gzip
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests.loop_cases import SIM, executed
from tests.still_engine import still
from tests.test_referee_export import ENDINGS, Folder, game
from tools import referee_export as cli, referee_value as value_cli
from training.loop import archive, comparison, experiment, games, identity, study
from training.loop.branches import attempt_record, execution_group
from training.loop.data import BASE
from training.loop.pool import builtin
from training.loop.protocol import digest, encode, label, load, sealed
from training.loop.rewards import terminal
from training.loop.runner import Runner
from training.loop.splits import partition
from training.referee_data import batches, collection, package, pilot, registry, replay, schema, tasks
from training.referee_value import handoff, readiness, study as referee

BUILD, BOOK = digest('build'), dict(schema='hand-written', stock=[200, 200, 100, 150])
RULES = dict(schema='hand-written rules')
PILOT_CHECKS, JOINT_CHECKS, HANDOFF_CHECKS = 39, 52, 14
TICKS, STEP, PERIOD, HZ = 246, 6, 30, 2      # every hand-written game
FILES = (package.MANIFEST, *package.FILES.values())


def plan():
    p = pilot.plan()
    p.update(name='unit', salt='referee-collection-unit', known=['pressure'])
    p['cases'] += [dict(name='open-team', lineup=['@', 'base', '?', 'economy'],
                        game=dict(teams=[1, 1, 2, 2], terrain='open', interval=3, hz=2, limit_s=240))]
    return p


def protocol(p=None, **changes):
    p = p or plan()
    return dict(dict(plan=p, openings=study.assignments(p), engine=BUILD, pool=digest('pool'), entries=builtin(),
                     rules=None, book=BOOK, incumbent=None, profile=dict(rules=digest(RULES), book=digest(BOOK))),
                **changes)


def decided(body, menu):
    """Both seats' decisions every 15 seconds, each with the given number of legal actions."""
    out, spec = [], json.loads(body['specification'])
    for tick in range(0, TICKS, PERIOD):
        for seat in sorted(map(int, body['players'])):
            counter = tick//PERIOD
            out.append(dict(
                id=digest([body['branch'], seat, tick, counter]), tick=tick, hz=HZ, counter=counter, seat=seat,
                x=[tick/TICKS, seat/2, 1.], state=dict(choices=list(range(menu)), seat=seat, tick=tick),
                mask=[k < menu for k in range(3)], expert=0, suggested=0, action=0, forced=False, match=body['branch'],
                family=body['family'], seed=spec['seed'], source=body['source'],
                split=partition(body['family'], body['salt'])))
    return out


def snapshot(frozen, job, source='sim', forced=(), game=(), course=None, top=(), menu=1, **changes):
    """The stored form of one parent game, without playing it.

    game changes match settings and top the settings beside them. course names the physical course of the
    game, which is otherwise its own.
    """
    actors = [frozen.entries[n] for n in job['actors']]
    config = {**tasks.MATCH, **job['case']['game'], 'strategies': [a['strategy'] for a in actors], **dict(game)}
    spec = dict(mode='match', config=config, seed=job['seed'], reverse=job['reverse'], interval=3, rules=RULES, book=BOOK)
    spec.update(top)
    header = dict(dict(version='v', action_schema='a', observation='o', structured='s', engine=frozen.engine,
                       specification=json.dumps(spec), family=job['family'], salt=frozen.salt, period=15, source=source,
                       players={str(k): a['controller'] for k, a in enumerate(actors, 1)}), **changes)
    rows = decided(dict(header, branch=digest(header)), menu)
    return sealed(dict(header, memory='', tape=[
        dict(ticks=STEP, forced=dict(forced), frame=digest([course or header, at]),
             decisions=digest([r for r in rows if r['tick'] == at])) for at in range(0, TICKS, STEP)],
                       session=digest([header, 's']), execution=digest([[], []]), branch=digest(header)))


def forked(summary, snap, decision, ends=('win', 'loss')):
    """One Q start whose two arms buy something else and end differently, with its probe."""
    tick = decision['tick']
    group, start = [], digest([snap['sha256'], tick])
    for action, target in enumerate(ends):
        match = digest([summary['match'], tick, [[decision['seat'], action]]])
        row = dict(start=start, tick=tick, seat=decision['seat'], family=decision['family'], seed=decision['seed'],
                   parent=summary['match'], match=match, split=decision['split'],
                   source='sim-branch' if summary['source'] == 'sim' else summary['source'], action=action, target=target,
                   score=terminal(target), **{k: decision[k] for k in ('x', 'state', 'mask', 'expert', 'suggested')},
                   stop=tick+PERIOD, decision=digest([match, decision['seat'], tick, decision['counter']]),
                   continuation=identity.match(identity.header(snap['body'])), order_digest=digest(['order', action]),
                   final=digest([match, 'end']))
        group.append(dict(row, execution=executed(row)))
    return group, dict(requested=tick//HZ, tick=tick, choices=[0, 1], status='branched', trigger='clock', start=start,
                       tape_frames=tick//STEP, execution=execution_group(group, tick),
                       comparison=comparison.compare(group), attempts=digest([attempt_record(r) for r in group]))


def seat_data(summary, snap, rows, seat, planned, branches):
    """What games.play hands to the seats of this game."""
    body, mine = snap['body'], [r for r in rows if r['seat'] == seat]
    config, target = digest(body['players'][str(seat)]), summary['subject']['target']
    audit = dict(match=summary['match'], seat=seat, family=body['family'], seed=summary['job']['seed'],
                 split=summary['job']['split'], source=body['source'], target=target, ending=summary['ending'],
                 count=len(mine), continuation=identity.match(identity.header(body)), stop=TICKS,
                 receipt=snap['sha256'], controller=config)
    base = [dict({k: r[k] for k in BASE}, id=r['id'], target=target) for r in mine]
    out = dict(value=[[base, audit]], q=branches, clone=[[
        [dict(b, expert=r['action'], teacher=config) for b, r in zip(base, mine)], dict(audit, teacher=config)]])
    return {k: out[k] for k in planned}


def joined(p=None, profile=schema.V3, **changes):
    """The protocol of a study on the engine of profiles v2 and v3 and the producer that one of them registers."""
    pin = schema.PIN_V2
    p = dict(p or plan(), engine=dict(pin), profile=dict(rules=pin['rules'], book=pin['openings']))
    return protocol(p, **{'engine': profile.build, **changes})


def record(root, frozen, identity, job, snap=None, source='sim', end='win', arms=('win', 'loss')):
    """Publish one game as archive._execute does. Returns its summary. Its one probe is at the planned second."""
    status, winners = ENDINGS[end][:2]
    snap = snap or snapshot(frozen, job, source)
    menu = len(snap['body']['tape']) and next(
        n for n in (1, 2) if digest([r for r in decided(snap['body'], n) if not r['tick']])
        == snap['body']['tape'][0]['decisions'])
    rows, planned = decided(snap['body'], menu), frozen.settings(job['split'], source == 'synthetic')['tasks']
    cause = ENDINGS[end][2]
    summary = dict(job=job, pool=frozen.pool, engine=frozen.engine, source=source, match=snap['body']['branch'],
                   hash=snap['body']['session'], seconds=TICKS/HZ, status=status, winners=winners, ending=cause,
                   **{k: dict(target=label(status, winners, job[s], cause))
                      for k, s in (('subject', 'seat'), ('opponent', 'against'))}, artifact=identity['key'])
    branches, probes = [], []
    if 'q' in planned:
        second, = frozen.settings(job['split'])['probes']
        at = next(r for r in rows if (r['tick'], r['seat']) == (second*HZ, job['seat']))
        if menu > 1:
            group, probe = forked(summary, snap, at, arms)
            branches, probes = [group], [probe]
        else:
            probes = [dict(requested=second, tick=second*HZ, choices=[0], status='no-alternative', trigger='clock')]
    folder = root/'games'/identity['key']
    evidence = dict(snapshot=snap, execution=[], jobs=[], decisions=rows, branches=branches, probes=probes)
    summary.update(probes=probes, evidence=archive.write(folder/'evidence.json.gz', evidence), recording=archive.write(
        folder/'recording.json.gz', seat_data(summary, snap, rows, job['seat'], planned, branches)))
    archive.write(folder/'summary.json.gz', summary)
    return summary


def counted(**changes):
    return dict(dict(families=2, attempted_families=2, episodes=8, samples=40, censored=0, source='sim'), **changes)


def finish(home, frozen, split, summaries, fixture=False):
    root = home/'reference'/split
    archive.write(root/'schedule.json.gz', dict(jobs=frozen.jobs(split), pool=frozen.pool, entries=frozen.entries,
                                                engine=frozen.engine, settings=frozen.settings(split, fixture)))
    archive.write(root/'results.json.gz', summaries)
    archive.write(root/'counts.json.gz', {k: counted() for k in (
        ('value',) if split == 'calibration' else ('value', 'clone'))})


@lru_cache(maxsize=None)
def measured(raw, family, salt, source, end):
    """Rows a replay of this recording would give, from the hand-written World."""
    body = json.loads(raw)['body']
    header = identity.header(body)
    return encode(game(header, family, partition(family, salt), end=end, source=source, engine=body['engine'],
                       recording=json.loads(raw)['sha256']))


class Worker:
    """Runs the real batch code in this process. Only the engine and its replay are replaced."""
    def __init__(self):
        self.replayed, self.jobs, self.refuse, self.die, self.ends = [], 0, {}, None, {}
        self.worlds, self.defaults = {}, {}

    def extract(self, snap, *, family, salt, engine, fixture):
        if len(self.replayed) == self.die:
            raise KeyboardInterrupt
        if snap['sha256'] in self.refuse:
            raise replay.Refused(self.refuse[snap['sha256']], 'MISMATCH')
        self.replayed.append(snap['sha256'])
        found = json.loads(measured(encode(snap).decode(), family, salt, 'synthetic' if fixture else 'sim',
                                    self.ends.get(snap['sha256'], 'win')))
        if snap['sha256'] in self.worlds:
            for row in (found['match'], *(r['evidence'] for r in found['labels'])):
                row['world'] = self.worlds[snap['sha256']]
        return found

    def isolated(self, engine, job, *, timeout, version='v1'):
        job = dict(job, version=version)
        if job['task'] == 'configs':    # as the engine fills in its own defaults
            return json.loads(encode(dict(book=digest(BOOK), stock=BOOK['stock'],
                                          games=[{**tasks.MATCH, **self.defaults, **g} for g in job['games']])))
        self.jobs += 1
        if job['task'] == 'measure':
            return json.loads(encode(batches.replay_batch(job)))
        return json.loads(encode(replay._export(job['request'], Path(job['folder']))))


class Case(Folder):
    fixture = False

    def setUp(self):
        super().setUp()
        self.worker = Worker()
        for name, new in (('isolated', self.worker.isolated), ('extract', self.worker.extract),
                          ('identities', lambda version: schema.PROFILES[version].build or BUILD)):
            self.enterContext(patch.object(replay, name, new))
        self.enterContext(patch.object(readiness, 'build', lambda profile: profile.build or BUILD))
        self.enterContext(patch.object(replay.bridge, '_engine', lambda root, *pin: root))
        self.enterContext(patch.object(collection, 'PUBLIC_RULES', digest(RULES)))
        self.home = self.study()
        self.frozen = collection.Frozen.open(self.home)
        self.cache = self.root/'cache'

    def study(self, base='rl-loop', skip=lambda identity: False, body=None):
        frozen = collection.Frozen(body or protocol())
        home = self.root/base/frozen.name
        archive.write(home/'protocol.json.gz', frozen.body)
        for seed in (s for group in frozen.openings.values() for s in group):
            archive.write(home.parent/'openings'/f'{seed}.json.gz', dict(seed=seed))
        planned = frozen.planned(self.fixture)
        for split in schema.SPLITS:
            root = home/'reference'/split
            finish(home, frozen, split, [
                record(root, frozen, p, j, source='synthetic' if self.fixture else 'sim')
                for p, j in planned if p['split'] == split and not skip(p)], self.fixture)
        return home

    def collect(self, output='out', home=None, **options):
        return collection.collect(home or self.home, self.root/output, engine=self.root/'engine',
                                  **{'cache': self.cache, 'fixture': self.fixture, 'batch': 3, **options})

    def inside(self, split='train'):
        """Folders of the planned duels of one partition."""
        return [self.home/'reference'/split/'games'/p['key'] for p, j in self.frozen.planned(self.fixture)
                if p['split'] == split and collection.outside(j['case']) is None]

    def tree(self, root):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}


class ScheduleTests(Case):
    def test_the_denominator_is_the_reference_stage_itself(self):
        """Same jobs, options and folder names as Experiment._reference would use."""
        body = self.frozen.body
        stand_in = NS(config=body['plan'], id=self.frozen.id, book=body['book'], rules=None, reference_jobs=self.frozen.jobs,
                      pool=lambda: NS(identity=self.frozen.pool))
        run = experiment.Experiment(stand_in, self.home.parent)
        self.assertEqual(run.home, self.home)
        for split in schema.SPLITS:
            with patch.object(experiment.archive, 'collect') as called:
                run._reference(split, preview=True)
            root, _, jobs = called.call_args.args
            settings = {k: v for k, v in called.call_args.kwargs.items() if k not in ('workers', 'progress', 'preview')}
            self.assertEqual(digest(settings), digest(self.frozen.settings(split)))
            keys = [digest(dict(pool=self.frozen.pool, job=j, options=settings)) for j in jobs]
            self.assertEqual([p['key'] for p, _ in self.frozen.planned() if p['split'] == split], keys)
            self.assertEqual({p.name for p in (root/'games').iterdir()}, set(keys))
        with self.assertRaisesRegex(ValueError, 'only open partitions'):
            self.frozen.jobs('test')

    def test_a_changed_or_foreign_protocol_is_refused(self):
        body = protocol()
        body['openings']['train'][0] += 1
        with self.assertRaisesRegex(ValueError, 'openings differ'):
            collection.Frozen(body)
        with self.assertRaisesRegex(replay.Refused, 'public_reference_rules'):
            collection.Frozen(protocol(profile=dict(rules='0'*64, book=digest(BOOK))))
        self.home.rename(self.home.with_name('unit-other'))
        with self.assertRaisesRegex(ValueError, 'another study'):
            collection.Frozen.open(self.home.with_name('unit-other'))

    def test_every_planned_game_has_a_row_and_teams_stay_visible(self):
        ledger = collection.audit(self.home)
        self.assertEqual(ledger['counts']['train']['states'], dict(dict.fromkeys(collection.STATES, 0), outside=8, recorded=4))
        self.assertEqual({r['reason'] for r in ledger['rows'] if r['state'] == 'outside'}, {'two_players_required'})
        # Two openings, each with its mirror. The mirror adds a game and no opening.
        self.assertEqual((ledger['counts']['dev']['inside'], ledger['counts']['dev']['families']), (4, 2))
        self.assertEqual(ledger['holds'], [f'recorded-games/{s}' for s in ('calibration', 'dev', 'train')])


class BatchTests(Case):
    def test_batches_equal_one_piece_and_leave_the_parent_games_alone(self):
        before = self.tree(self.home.parent)
        report = self.collect()
        self.assertTrue(report['complete'], report['holds'])
        self.assertEqual((self.worker.jobs, report['budget']['replayed'], report['budget']['reused']), (4, 12, 0))
        raw = json.loads((self.root/'out'/'request.json').read_bytes())
        self.assertEqual(raw['schema'], replay.REQUEST)
        whole = replay.export(self.root/'engine', raw, self.root/'whole')
        self.assertEqual(whole['status'], 'EXPORTED', whole)
        cached = replay.export(self.root/'engine', raw, self.root/'cached', cache=self.cache)
        self.assertEqual((cached['status'], cached['budget']['replayed']), ('EXPORTED', 0), cached)
        for name in FILES:
            data = (self.root/'whole'/name).read_bytes()
            self.assertEqual(data, (self.root/'out'/'package'/name).read_bytes(), name)
            self.assertEqual(data, (self.root/'cached'/name).read_bytes(), name)
        self.assertEqual({k: whole[k] for k in ('summary', 'events')}, {k: report[k] for k in ('summary', 'events')})
        self.assertEqual(self.tree(self.home.parent), before)
        # The recorded seat process, orders and session are the ones the package names.
        m = package.manifest(self.root/'out'/'package')
        stored = {read['snapshot']['sha256']: read['snapshot']['body'] for read in (
            archive.read(f/'evidence.json.gz') for s in schema.SPLITS for f in self.inside(s))}
        self.assertEqual({r['recording']: (r['match_id'], r['session']) for r in m['matches']},
                         {k: (b['branch'], b['session']) for k, b in stored.items()})

    def test_the_engine_itself_confirms_every_default(self):
        for defaults in (dict(cap=200), dict(stock=[1]*4), dict(unheard=1)):
            self.worker.defaults = defaults
            with self.assertRaisesRegex(replay.Refused, 'engine_defaults_differ'):
                self.collect()
        self.assertEqual((self.worker.jobs, (self.root/'out').exists()), (0, False))

    def test_a_kill_keeps_finished_games_and_the_result_is_the_same(self):
        self.worker.die = 5
        with self.assertRaises(KeyboardInterrupt):
            self.collect('stopped')
        self.assertFalse((self.root/'stopped').exists())
        self.assertEqual(len(list((self.cache/'games').iterdir())), 5)
        self.assertEqual(sum(c['states']['verified'] for c in collection.audit(
            self.home, cache=batches.Cache(self.cache))['counts'].values()), 5)
        self.worker.die = None
        with self.assertRaisesRegex(replay.Refused, 'cache_limit_reached'):
            self.collect('stopped', max_cache_bytes=1)
        report = self.collect()
        self.assertEqual((report['budget']['reused'], report['budget']['replayed']), (5, 7))
        self.assertEqual(max(Counter(self.worker.replayed).values()), 1)
        self.collect('fresh', cache=self.root/'other-cache')
        for name in ('ledger.json', 'request.json', 'protocol.json.gz', *(f'package/{n}' for n in FILES)):
            self.assertEqual((self.root/'out'/name).read_bytes(), (self.root/'fresh'/name).read_bytes(), name)

    def test_the_cache_depends_on_every_source_of_the_rows(self):
        cache = batches.Cache(self.cache)
        item = dict(recording='x', sha256='0'*64, family=self.frozen.jobs('train')[0]['family'])
        base = cache.identity(item, salt=self.frozen.salt, fixture=False)
        keys = {digest(base), digest(cache.identity(item, salt=self.frozen.salt, fixture=True)),
                digest(cache.identity(dict(item, sha256='1'*64), salt=self.frozen.salt, fixture=False))}
        for name in ('engine', 'rule', 'features', 'inputs', 'exporter', 'loop'):
            keys.add(digest(dict(base, sources=dict(base['sources'], **{name: 'changed'}))))
        self.assertEqual(len(keys), 9)
        # The path of a recording is no identity, its content is.
        self.assertEqual(digest(cache.identity(dict(item, recording='y'), salt=self.frozen.salt, fixture=False)), digest(base))

    def test_damaged_or_exchanged_cache_files_are_named_and_never_replaced(self):
        self.collect()
        one, two = sorted((self.cache/'games').iterdir())[:2]
        good = one.read_bytes()
        for bad in (two.read_bytes(), good[:200], gzip.compress(b'{}')):
            one.write_bytes(bad)
            with self.assertRaisesRegex(replay.Refused, 'cache_damaged/'+one.name):
                self.collect('again')
            self.assertEqual(one.read_bytes(), bad)
        # Rows of the same recording, measured by older code and filed under the current name.
        old = json.loads(gzip.decompress(good))['body']
        old['identity']['sources']['exporter']['measure.py'] = '0'*64
        one.unlink()
        archive.write(one, old)
        with self.assertRaisesRegex(replay.Refused, 'cache_damaged/'+one.name):
            self.collect('again')
        one.write_bytes(good)
        self.assertEqual(self.collect('again')['budget']['replayed'], 0)

    def test_frames_of_one_game_at_a_time(self):
        """A merge keeps counts, labels and events, and reads frames game by game."""
        self.collect()
        items = replay.request(json.loads((self.root/'out'/'request.json').read_bytes()), self.root)['items']
        seen = []
        with patch.object(package, 'write', side_effect=lambda folder, results, **k: seen.extend(results) or {}):
            batches.merge(items, batches.Cache(self.cache), self.root, salt=self.frozen.salt, fixture=False)
        self.assertEqual(len(seen), 12)
        self.assertTrue(all(type(r['frames']) is batches.Frames and not hasattr(r['frames'], 'rows') for r in seen))
        self.assertEqual({len(r['frames']) for r in seen}, {len(list(seen[0]['frames']))})

    def test_a_refused_replay_is_remembered_and_can_recover(self):
        folder = self.inside('dev')[1]
        sha = archive.read(folder/'evidence.json.gz')['snapshot']['sha256']
        self.worker.refuse = {sha: 'replay_diverged: x'}
        with self.assertRaisesRegex(replay.Refused, 'replay_diverged'):
            self.collect()
        self.assertFalse((self.root/'out').exists())
        cache = batches.Cache(self.cache)
        ledger = collection.audit(self.home, cache=cache)
        row = next(r for r in ledger['rows'] if r['key'] == folder.name)
        self.assertEqual((row['state'], row['reason'], ledger['holds']),
                         ('refused', 'replay_diverged: x', ['refused-games/dev']))
        self.assertEqual(sum(r['state'] == 'verified' for r in ledger['rows']), 11)
        part = self.collect('part', partial=True)
        self.assertEqual((part['complete'], part['holds'], part['summary']['matches']), (False, ['refused-games/dev'], 11))
        self.worker.refuse = {}
        report = self.collect()
        self.assertEqual((report['complete'], report['budget']['replayed']), (True, 1))


class DamageTests(Case):
    """Whatever happens to one planned game, the whole schedule no longer qualifies."""
    def stopped(self, hold, state, folder=None, home=None):
        home = home or self.home
        ledger = collection.audit(home)
        self.assertIn(hold, ledger['holds'])
        if state:
            rows = [r for r in ledger['rows'] if folder is None or r['key'] == folder.name]
            self.assertIn(state, {r['state'] for r in rows})
        with self.assertRaisesRegex(replay.Refused, 'incomplete_schedule: .*'+hold):
            self.collect('refused', home=home)
        self.assertFalse((self.root/'refused').exists())
        self.assertEqual(self.worker.replayed, [])
        return ledger

    def test_a_deleted_game(self):
        shutil.rmtree(self.inside()[0])
        self.stopped('missing-games/train', 'missing', self.inside()[0])
        part = self.collect('part', partial=True)
        self.assertEqual((part['complete'], part['summary']['matches'], part['holds']), (False, 11, ['missing-games/train']))
        self.assertFalse(package.manifest(self.root/'part'/'package')['purpose'] == 'fixture')

    def test_a_deleted_or_damaged_recording(self):
        a, b, c = self.inside()[:3]
        (a/'evidence.json.gz').unlink()
        (b/'summary.json.gz').unlink()
        (c/'evidence.json.gz').write_bytes((c/'evidence.json.gz').read_bytes()[:100])
        (self.inside()[3]/'recording.json.gz').unlink()     # rows of the seats, which the referee never uses
        ledger = self.stopped('invalid-games/train', 'invalid')
        self.assertEqual(ledger['counts']['train']['states']['invalid'], 4)
        self.assertNotIn(str(self.root), json.dumps(ledger))

    def test_a_failed_game_and_a_later_success(self):
        folder = self.inside('calibration')[0]
        archive.write(folder/'failed-1.json.gz', dict(error='RuntimeError', reason='x'))
        ledger = collection.audit(self.home)
        self.assertEqual((ledger['counts']['calibration']['failed_attempts'], next(
            r['state'] for r in ledger['rows'] if r['key'] == folder.name)), (1, 'recorded'))
        for name in ('summary', 'evidence', 'recording'):
            (folder/f'{name}.json.gz').unlink()
        ledger = self.stopped('failed-games/calibration', 'failed', folder)
        self.assertEqual(next(r['reason'] for r in ledger['rows'] if r['key'] == folder.name), 'RuntimeError')

    def replace(self, folder, snap=None, job=None, **options):
        """Another game in the folder of a planned one, with consistent digests."""
        identity, own = next((p, j) for p, j in self.frozen.planned() if p['key'] == folder.name)
        shutil.rmtree(folder)
        return record(folder.parents[1], self.frozen, identity, job or own, snap, **options)

    def test_a_copied_game_replaces_nothing(self):
        a, b = self.inside()[:2]
        shutil.rmtree(a)
        shutil.copytree(b, a)
        self.stopped('invalid-games/train', 'invalid', a)
        # Relabelled as the missing job, with the other game's real recording inside.
        self.replace(a, archive.read(b/'evidence.json.gz')['snapshot'])
        self.stopped('invalid-games/train', 'invalid', a)

    def test_the_same_game_twice(self):
        rows = collection.audit(self.home)['rows']
        a, b = [r for r in rows if r['state'] == 'recorded'][:2]
        for key in ('match', 'session', 'recording'):
            twice = collection._repeated([dict(r, **({key: a[key]} if r is b else {})) for r in rows])
            self.assertEqual([r['key'] for r in twice if r['state'] == 'repeated'], [a['key'], b['key']])
            self.assertIn('repeated-games/train', collection.judge(dict(rows=twice, partitions=[], fixture=False)))

    def test_other_families_sources_forks_and_settings(self):
        folder = self.inside()[0]
        job = next(j for p, j in self.frozen.planned() if p['key'] == folder.name)
        other = self.frozen.jobs('dev')[0]['family']
        for reason, snap in (
                ('another study, family', snapshot(self.frozen, job, family=other)),
                ('another study, family', snapshot(self.frozen, job, salt='other')),
                ('another study, family', snapshot(self.frozen, job, engine='0'*64)),
                ('another study, family', snapshot(self.frozen, job, source='synthetic')),
                ('other controllers', snapshot(self.frozen, dict(job, actors=['rule', 'economy']))),
                ('another opening', snapshot(self.frozen, dict(job, seed=job['seed']+1))),
                ('another opening', snapshot(self.frozen, dict(job, reverse=not job['reverse']))),
                ('natural parent', snapshot(self.frozen, job, forced={'1': 2})),
                ('another opening: config.stock$', snapshot(self.frozen, job, game=dict(stock=[740, 320, 200, 100]))),
                ('another opening: config.cap$', snapshot(self.frozen, job, game=dict(cap=200))),
                ('another opening: config.ages$', snapshot(self.frozen, job, game=dict(ages=[1, 2]))),
                ('another opening: config.civs$', snapshot(self.frozen, job, game=dict(civs=['x', '']))),
                ('another opening: config.spacing$', snapshot(self.frozen, job, game=dict(spacing=40))),
                ('another opening: config.rotation$', snapshot(self.frozen, job, game=dict(rotation=1))),
                ('another opening: interval$', snapshot(self.frozen, job, top=dict(interval=6))),
                ('another opening: rules$', snapshot(self.frozen, job, top=dict(rules=dict(RULES, x=1)))),
                ('another opening: book$', snapshot(self.frozen, job, top=dict(book=dict(BOOK, x=1)))),
                ('another study, family or source: period$', snapshot(self.frozen, job, period=30))):
            self.replace(folder, snap)
            row = next(r for r in self.stopped('invalid-games/train', 'invalid', folder)['rows'] if r['key'] == folder.name)
            self.assertRegex(row['reason'], reason)
        # Written out or left to the engine, a default is the same game.
        for same in (dict(stock=BOOK['stock']), dict(ages=[1, 1]), dict(civs=['', '']), dict(limit_s=240.0, interval=3.0)):
            self.replace(folder, snapshot(self.frozen, job, game=same))
            row = next(r for r in collection.audit(self.home)['rows'] if r['key'] == folder.name)
            self.assertEqual((row['state'], row['reason']), ('recorded', None))
        self.replace(folder, source='synthetic')
        row = next(r for r in collection.audit(self.home)['rows'] if r['key'] == folder.name)
        self.assertIn('wrong source', row['reason'])

    def test_games_moved_between_partitions_or_never_planned(self):
        moved = self.inside('dev')[0]
        shutil.move(moved, self.home/'reference'/'train'/'games'/moved.name)
        ledger = self.stopped('unplanned-games/train', 'missing', moved)
        self.assertIn('missing-games/dev', ledger['holds'])

    def test_a_partition_of_another_plan_or_without_its_end(self):
        root = self.home/'reference'/'dev'
        for name, hold in (('results', 'unfinished-partition/dev'), ('schedule', 'no-recorded-schedule/dev')):
            path = root/f'{name}.json.gz'
            kept = archive.read(path)
            path.unlink()
            self.stopped(hold, None)
            archive.write(path, kept[1:] if name == 'results' else dict(kept, settings=dict(kept['settings'], period=30)))
            self.stopped('other-results/dev' if name == 'results' else 'other-schedule/dev', None)
            path.unlink()
            archive.write(path, kept)
        self.assertEqual({h.split('/')[0] for h in collection.audit(self.home)['holds']}, {'recorded-games'})

    def test_a_second_study_is_never_mixed_in(self):
        p = plan()
        p.update(first_seed=20000)
        other = self.study('other', body=protocol(p))
        source = next((other/'reference'/'train'/'games').iterdir())
        shutil.copytree(source, self.home/'reference'/'train'/'games'/source.name)
        self.stopped('unplanned-games/train', None)


class RepeatTests(Case):
    """Two planned opponents that played one identical game, as the first real pilot did."""
    def study(self, base='rl-loop', skip=lambda identity: False, body=None, course=None):
        if body is None:
            p = plan()
            p.update(known=['pressure', 'economy'], cases=p['cases'][:1])
            body = protocol(p)
        frozen = collection.Frozen(body)
        home = super().study(base, lambda i: True, body)
        for split in schema.SPLITS:
            root = home/'reference'/split
            (root/'results.json.gz').unlink()
            archive.write(root/'results.json.gz', [record(root, frozen, p, j, snapshot(
                frozen, j, course=[j['family'], j['reverse'], course and j['opponent']]))
                for p, j in frozen.planned() if p['split'] == split])
        return home

    def test_the_whole_denominator_stays_and_nothing_is_published(self):
        ledger = collection.audit(self.home)
        seen = [sum(c[k] for c in ledger['counts'].values()) for k in ('planned', 'recorded', 'histories', 'families')]
        self.assertEqual(seen, [24, 24, 12, 6])
        self.assertEqual(ledger['holds'], sorted(f'repeated-games/{s}' for s in schema.SPLITS))
        rows = {r['key']: r for r in ledger['rows']}
        for key, row in rows.items():
            (twin,) = row['twins']
            other = rows[twin]
            self.assertEqual((row['state'], other['twins']), ('repeated', [key]))
            self.assertEqual([row[k] for k in ('family', 'reverse', 'split')], [other[k] for k in ('family', 'reverse', 'split')])
            self.assertEqual({row['opponent'], other['opponent']}, {'pressure', 'economy'})
            self.assertNotEqual(*(r['match'] for r in (row, other)))     # different records of one history
        for options, reason in ((dict(), 'incomplete_schedule: repeated-games'), (dict(partial=True), 'no_usable_game')):
            with self.assertRaisesRegex(replay.Refused, reason):
                self.collect(**options)
        self.assertEqual((self.worker.replayed, (self.root/'out').exists()), ([], False))
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(cli.main(['audit', str(self.home), '--output', str(self.root/'diagnosis.json')]), 3)
        report = json.loads(text.getvalue())
        self.assertEqual((len(report['problems']), list(report['advice'])), (24, ['repeated']))
        self.assertEqual(load(self.root/'diagnosis.json'), ledger)

    def test_one_repeat_leaves_both_out_of_a_diagnosis(self):
        home = self.study('other', course=True)
        frozen = collection.Frozen.open(home)
        a, b = [(p, j) for p, j in frozen.planned() if p['split'] == 'train'][:2]
        root = home/'reference'/'train'
        for p, j in (a, b):
            shutil.rmtree(root/'games'/p['key'])
            record(root, frozen, p, j, snapshot(frozen, j, course='one game'))
        report = self.collect('part', home, partial=True)
        self.assertEqual(report['summary']['matches'], 22)
        self.assertIn('repeated-games/train', report['holds'])
        self.assertEqual(report['counts']['train']['states']['repeated'], 2)
        # Other games of the openings remain. Neither frames nor weights of the repeats do.
        exported = {m['recording'] for m in package.manifest(self.root/'part'/'package')['matches']}
        rows = collection.confirm(self.root/'part')['rows']
        self.assertTrue(exported.isdisjoint(r['recording'] for r in rows if r['state'] == 'repeated'))

    def test_one_final_world_after_two_histories_is_a_conflict(self):
        home = self.study('other', course=True)
        rows = [r for r in collection.audit(home)['rows'] if r['split'] == 'dev'][:2]
        self.worker.worlds = {r['recording']: digest('same end') for r in rows}
        with self.assertRaisesRegex(replay.Refused, 'incomplete_schedule: conflict-games/dev'):
            self.collect('none', home)
        ledger = collection.audit(home, cache=batches.Cache(self.cache))
        found = [r for r in ledger['rows'] if r['state'] == 'conflict']
        self.assertEqual({r['key'] for r in found}, {r['key'] for r in rows})
        self.assertEqual([found[0]['twins'], found[1]['twins']], [[found[1]['key']], [found[0]['key']]])
        self.assertNotEqual(found[0]['trajectory'], found[1]['trajectory'])
        self.assertIn('another history', found[0]['reason'])
        report = self.collect('part', home, partial=True)
        self.assertEqual((report['summary']['matches'], report['holds']), (22, ['conflict-games/dev']))
        self.assertEqual(collection.confirm(self.root/'part', home)['holds'], ['conflict-games/dev'])


class ProofTests(Case):
    """A stored collection is judged from its protocol and package, not from what it says about itself."""
    def setUp(self):
        super().setUp()
        self.collect(sealed_schedule=collection.plan_sealed(self.home, 3))
        self.out = self.root/'out'

    def end(self, folder, end):
        """Record this game again with another ending, and publish its partition again."""
        identity, job = next((p, j) for p, j in self.frozen.planned() if p['key'] == folder.name)
        root = folder.parents[1]
        shutil.rmtree(folder)
        record(root, self.frozen, identity, job, end=end)
        (root/'results.json.gz').unlink()
        archive.write(root/'results.json.gz', [archive.read(root/'games'/p['key']/'summary.json.gz')
                                               for p, _ in self.frozen.planned() if p['split'] == identity['split']])
        self.worker.ends[archive.read(folder/'evidence.json.gz')['snapshot']['sha256']] = end

    def edit(self, change):
        folder = self.root/'edited'
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(self.out, folder)
        ledger = load(folder/'ledger.json')
        change(ledger)
        (folder/'ledger.json').write_bytes(encode(sealed(ledger)))
        return folder

    def test_the_untouched_collection_is_complete(self):
        ledger = collection.confirm(self.out, self.home)
        self.assertEqual((ledger['holds'], len(ledger['sealed_schedule']['families'])), ([], 3))
        self.assertEqual(ledger['counts']['train']['endings'], dict(decided=4, draw=0, unresolved=0, invalid=0))
        self.assertEqual((ledger['counts']['train']['recorded'], ledger['counts']['train']['histories']), (4, 4))
        # Without the recordings nothing is claimed about them.
        unread = collection.confirm(self.out)
        self.assertEqual((unread['holds'], unread['checked'], unread['proof']),
                         ([collection.UNREAD], dict(package=True, sources=False), ledger['proof']))
        for extra, code, status in (([], 3, 'INCOMPLETE'), (['--study', str(self.home)], 0, 'COMPLETE')):
            with redirect_stdout(io.StringIO()) as text:
                self.assertEqual(cli.main(['confirm', str(self.out), *extra]), code)
            self.assertEqual(json.loads(text.getvalue())['status'], status)

    def test_hidden_repeated_or_relabelled_rows(self):
        def row(ledger, state='verified'):
            return next(r for r in ledger['rows'] if r['state'] == state)

        def drop(ledger):
            ledger['rows'].remove(row(ledger))

        def outside(ledger):
            row(ledger).update(state='outside')
        for message, change in (
                ('frozen schedule', drop), ('frozen schedule', lambda v: v['rows'].append(v['rows'][0])),
                ('frozen schedule', lambda v: row(v).update(split='dev')),
                ('frozen schedule', lambda v: row(v).update(family='opening-1')),
                ('hides a planned game', outside), ('hides a planned game', lambda v: row(v, 'outside').update(state='missing')),
                ('contradicts its own rows', lambda v: row(v).update(state='missing')),
                ('contradicts its own rows', lambda v: v['counts']['train'].update(families=100)),
                ('another collection', lambda v: v.update(package='0'*64)),
                ('another study', lambda v: v.update(study='0'*64)),
                ('request differs from the verified rows', lambda v: row(v).update(recording='0'*64)),
                ('package games differ', lambda v: row(v).update(world='0'*64)),
                ('without its cause', lambda v: row(v).update(result=row(v)['result'][:3])),
                ('without its cause', lambda v: row(v).update(seats=None)),
                ('another version', lambda v: v.update(version='v2')),
                ('older collection', lambda v: v.update(schema='aoe2.referee.collection.v1'))):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                collection.confirm(self.edit(change))

        def honest(ledger):     # a consistent ledger of a partial set does not fit the full package either
            row(ledger).update(state='missing', ending=None)
            ledger.update(collection._seal(ledger))
        with self.assertRaisesRegex(ValueError, 'verified rows'):
            collection.confirm(self.edit(honest))

    def test_a_partial_package_cannot_borrow_the_full_ledger(self):
        shutil.rmtree(self.inside()[0])
        self.collect('part', partial=True)
        folder = self.edit(lambda ledger: None)
        shutil.rmtree(folder/'package')
        shutil.copytree(self.root/'part'/'package', folder/'package')
        with self.assertRaisesRegex(ValueError, 'another collection'):
            collection.confirm(folder)
        self.assertEqual(collection.confirm(self.root/'part', self.home)['holds'], ['missing-games/train'])

    def test_endings_are_counted_by_opening_and_never_as_a_win_rate(self):
        self.end(self.inside()[0], 'draw'), self.end(self.inside()[1], 'timeout')
        report = self.collect('ends', cache=self.root/'other')
        c = report['counts']['train']
        self.assertEqual((c['endings'], c['families']), (dict(decided=2, draw=1, unresolved=1, invalid=0), 2))
        self.assertTrue(report['complete'])     # an unresolved game was still played as planned
        self.assertFalse([w for w in ('"win"', '"loss"', 'win_rate', 'score') if w in json.dumps(report['counts'])])
        # An unresolved game cannot be called decided, with or without its recording at hand.
        folder = self.root/'relabelled'
        shutil.copytree(self.root/'ends', folder)
        ledger = load(folder/'ledger.json')
        found = next(r for r in ledger['rows'] if r['ending'] and r['ending'][0] == 'unresolved')
        found['ending'] = ['decided', 'conquest']
        for result in (found['result'], ['win', [1], 123.0, 'conquest']):
            found['result'] = result
            (folder/'ledger.json').write_bytes(encode(sealed(collection._seal(ledger))))
            for study_folder in (None, self.home):
                with self.assertRaisesRegex(ValueError, 'another ending than the (package|replay)'):
                    collection.confirm(folder, study_folder)

    def test_a_summary_that_contradicts_the_replay_is_invalid(self):
        folder = self.inside()[0]
        self.end(folder, 'timeout')
        self.worker.ends = {}       # the replay still finds a win
        with self.assertRaisesRegex(replay.Refused, 'incomplete_schedule: invalid-games/train'):
            self.collect('contradiction', cache=self.root/'other')
        ledger = collection.audit(self.home, cache=batches.Cache(self.root/'other'))
        row = next(r for r in ledger['rows'] if r['key'] == folder.name)
        self.assertEqual((row['state'], row['ending']), ('invalid', None))
        self.assertIn('another ending than the replay', row['reason'])

    def test_every_file_behind_the_proof_is_read_again(self):
        """Changes to a request, a package file or a recording are found, whatever the ledger says."""
        def cut(path):
            path.chmod(0o644)
            path.write_bytes(path.read_bytes()[:len(path.read_bytes())//2])
        for change, reason in ((pilot.other_request, 'request differs'), (pilot.cut_frames, 'digest mismatch'),
                               (lambda f: cut(f/'package'/'labels.jsonl.gz'), 'digest mismatch'),
                               (lambda f: cut(f/'package'/'events.jsonl.gz'), 'digest mismatch')):
            folder = self.edit(lambda ledger: None)
            change(folder)
            with self.assertRaisesRegex(ValueError, reason):
                collection.confirm(folder)
        copy = self.root/'copy'/self.home.name
        shutil.copytree(self.home, copy)
        self.assertEqual(collection.confirm(self.out, copy)['holds'], [])     # a complete copy is enough
        ledger, planned = load(self.out/'ledger.json'), copy/self.inside('calibration')[0].relative_to(self.home)
        for name in ('recording', 'evidence', 'summary'):
            path = planned/f'{name}.json.gz'
            good = path.read_bytes()
            for damage in (Path.unlink, cut):
                damage(path)
                with self.assertRaisesRegex(ValueError, 'sources do not support the ledger: calibration/.* is invalid'):
                    collection._check_sources(copy, ledger)
                path.write_bytes(good)
        collection._check_sources(copy, ledger)
        shutil.rmtree(planned)
        with self.assertRaisesRegex(ValueError, 'is missing'):
            collection.confirm(self.out, copy)
        with self.assertRaisesRegex(ValueError, 'sources of another study'):
            p = plan()
            p.update(first_seed=20000)
            collection.confirm(self.out, self.study('other', body=protocol(p)))

    def test_a_real_game_of_another_configuration_changes_the_sources(self):
        folder = self.inside('calibration')[0]
        identity, job = next((p, j) for p, j in self.frozen.planned() if p['key'] == folder.name)
        shutil.rmtree(folder)
        record(folder.parents[1], self.frozen, identity, job, snapshot(self.frozen, job, game=dict(stock=[740, 320, 200, 100])))
        with self.assertRaisesRegex(ValueError, r'is invalid \(ValueError: snapshot of another opening: config.stock\)'):
            collection.confirm(self.out, self.home)

    def test_the_referee_study_reads_the_proof_and_holds_a_thin_schedule(self):
        def opened(folder, proof, sources=True):
            return referee.Study(folder/'package', referee.load_plan(), self.root/'fits', collection=proof,
                                 sources=self.home if proof and sources else None)
        run = opened(self.out, self.out)
        report = run.describe()['formal']
        self.assertEqual((report['schedule']['complete'], report['sealed']['families']), (True, 3))
        self.assertFalse([r for r in report['reasons'] if 'collection' in r or 'no-frozen' in r])
        self.assertLessEqual({*(f'too-few-openings/{s}' for s in schema.SPLITS), 'too-few-planned-openings/test'},
                             set(report['reasons']))
        self.assertIn('no-collection-proof', opened(self.out, None).describe()['formal']['reasons'])
        with self.assertRaisesRegex(ValueError, 'fit held: .*too-few-openings/dev'):
            run.fit()
        shutil.rmtree(self.inside()[0])
        self.collect('part', partial=True)
        self.assertIn('collection/missing-games/train',
                      opened(self.root/'part', self.root/'part').describe()['formal']['reasons'])
        with self.assertRaisesRegex(ValueError, 'collection of another package'):
            opened(self.root/'part', self.out, sources=False)
        # What was never read again is held, and the reason is named.
        self.assertIn('collection/'+collection.UNREAD,
                      opened(self.out, self.out, sources=False).describe()['formal']['reasons'])
        self.assertFalse((self.root/'fits').exists())

    def test_other_heads_are_judged_by_their_own_counts(self):
        ledger = collection.confirm(self.out)
        self.assertEqual({k: v['holds'] for k, v in ledger['heads'].items()},
                         dict(value=[], clone=[], q=['not-recorded/train', 'not-recorded/dev']))
        path = self.home/'reference'/'train'/'counts.json.gz'
        path.unlink()
        archive.write(path, dict(value=counted(censored=4), clone=counted(families=1), q=dict(samples=0, reason='none')))
        heads = collection.audit(self.home)['heads']
        self.assertEqual([heads[k]['holds'] for k in ('value', 'clone', 'q')], [
            ['unresolved-over-limit/train'], ['too-few-openings/train'], ['no-labeled-rows/train', 'not-recorded/dev']])


class FixtureTests(Case):
    fixture = True

    def test_a_synthetic_study_is_diagnostic_only(self):
        report = self.collect()
        self.assertEqual((report['holds'], report['summary']['purpose']), (['fixture'], 'fixture'))
        with self.assertRaisesRegex(replay.Refused, 'invalid-games|missing-games'):
            self.collect('formal', fixture=False)


class SealedTests(Case):
    def test_open_work_never_touches_the_sealed_partition(self):
        for part in ('test', 'test/games', 'test/games/x'):
            (self.home/'reference'/part).mkdir()
            (self.home/'reference'/part/'evidence.json.gz').write_bytes(b'sealed')
        folders = [self.home/'reference'/p for p in ('test', 'test/games', 'test/games/x')]
        with handoff.Watch(*folders) as watch, patch.object(package, 'rows', wraps=package.rows):
            collection.plan_sealed(self.home, 3)
            collection.audit(self.home)
            report = self.collect()
        self.assertEqual(watch.opened, [])
        self.assertEqual(report['summary']['splits'], ['calibration', 'dev', 'train'])
        rows = collection.confirm(self.root/'out')['rows']
        self.assertEqual({r['split'] for r in rows}, set(schema.SPLITS))

    def test_the_schedule_has_known_controllers_on_new_openings(self):
        with patch.object(gzip, 'open', wraps=gzip.open) as opened:
            made = collection.plan_sealed(self.home, 3)
        self.assertEqual([Path(c.args[0]).name for c in opened.call_args_list], ['protocol.json.gz'])
        self.assertEqual(made, collection.plan_sealed(self.home, 3))
        self.assertEqual({partition(f, self.frozen.salt) for f in made['families']}, {'test'})
        used = {s for group in self.frozen.openings.values() for s in group}
        self.assertTrue(used.isdisjoint(made['seeds']))
        self.assertEqual(made['controllers'], self.frozen.versions(['rule', 'pressure']))
        self.assertEqual(made['games'], 6)
        # Unseen opponents belong to the other study's test and only check that the referee refuses.
        strange = made['diagnostic']
        self.assertEqual(strange['controllers'], self.frozen.versions(self.frozen.plan['unseen']))
        self.assertTrue(set(strange['controllers']).isdisjoint(made['controllers']))
        self.assertTrue(set(strange['families']).isdisjoint(made['families']))
        archive.write(self.home.parent/'openings'/f'{max(made["seeds"])}.json.gz', dict(seed=1))
        self.assertTrue(set(collection.plan_sealed(self.home, 3)['seeds']).isdisjoint(made['seeds']))

    def test_a_changed_schedule_is_refused(self):
        made = collection.plan_sealed(self.home, 3)
        rows = made['jobs']
        self.assertEqual(len({r['task'] for r in rows}), 6)
        self.assertEqual({(r['job']['reverse'], r['job']['seat'], r['expected']['players']['2']['kind']) for r in rows},
                         {(False, 1, 'base'), (True, 1, 'base')})
        slot = dict(rows[0], job=rows[1]['job'], expected=rows[1]['expected'])
        stock = dict(rows[0], expected=dict(rows[0]['expected'], config=dict(rows[0]['expected']['config'], stock=[1]*4)))
        for change in (dict(seeds=made['seeds'][:2]), dict(controllers=made['diagnostic']['controllers']),
                       dict(seeds=self.frozen.openings['test']), dict(study='0'*64), dict(games=5),
                       dict(jobs=rows[::-1]), dict(jobs=[rows[1], *rows[1:]]), dict(jobs=[slot, *rows[1:]]),
                       dict(jobs=[stock, *rows[1:]]), dict(jobs=rows[1:]), dict(jobs=rows[1:], games=5),
                       dict(schema='aoe2.referee.sealed-schedule.v1', jobs=digest(rows))):
            with self.assertRaises(ValueError):
                self.collect(sealed_schedule=dict(made, **change))
        self.assertFalse((self.root/'out').exists())

    def test_a_sealed_request_names_exactly_the_planned_games(self):
        made, seal = collection.plan_sealed(self.home, 3), registry.create(self.root/'registry').id
        jobs = {digest(j): j for j in collection._sealed_jobs(self.frozen, made['seeds'])}
        hidden = self.root/'hidden'
        hidden.mkdir()
        snaps = {k: snapshot(self.frozen, j) for k, j in jobs.items()}
        for k, snap in snaps.items():
            (hidden/f'{k}.json').write_bytes(encode(snap))
        given = {k: dict(tasks.declaration(s), recording=str(hidden/f'{k}.json')) for k, s in snaps.items()}
        with handoff.Watch(hidden) as watch, patch.object(replay, 'load', side_effect=AssertionError('opened')):
            raw = collection.sealed_request(self.home, made, given, seal)
        self.assertEqual(watch.opened, [])
        self.assertEqual((set(raw), raw['seal'], len(raw['items'])), (
            {'schema', 'salt', 'fixture', 'seal', 'schedule', 'items'}, seal, 6))
        self.assertEqual({frozenset(i) for i in raw['items']}, {frozenset(replay.ITEM | {'task'})})
        a, b = list(given)[:2]      # the mirrored games of one opening
        self.assertEqual(jobs[a]['family'], jobs[b]['family'])
        with self.assertRaisesRegex(replay.Refused, 'sealed_identity_mismatch'):
            collection.sealed_request(self.home, made, dict(given, **{a: given[b], b: given[a]}), seal)
        items = raw['items']
        for bad, reason in (([dict(items[0], task=items[1]['task']), *items[1:]], 'sealed_schedule_incomplete'),
                            ([dict(items[0], task='0'*64), *items[1:]], 'sealed_schedule_incomplete'),
                            ([dict(items[0], recording=items[1]['recording']), *items[1:]], 'sealed_schedule_incomplete'),
                            (items[1:], 'sealed_schedule_incomplete'),
                            ([dict(items[0], task=items[2]['task']), items[1], dict(items[2], task=items[0]['task']),
                              *items[3:]], 'sealed_task_mismatch'),
                            ([{k: v for k, v in items[0].items() if k != 'task'}, *items[1:]], 'invalid_host_item')):
            with self.assertRaisesRegex(replay.Refused, reason):
                replay.request(dict(raw, items=bad), self.root)
        self.assertEqual({i['family'] for i in raw['items']}, set(made['families']))
        short = dict(list(given.items())[1:])
        for bad in (short, dict(short, **{'0'*64: next(iter(given.values()))}), {}):
            with self.assertRaisesRegex(replay.Refused, 'sealed_schedule_incomplete'):
                collection.sealed_request(self.home, made, bad, seal)
        first = next(iter(given))
        with self.assertRaisesRegex(replay.Refused, 'invalid_host_item'):
            collection.sealed_request(self.home, made, dict(given, **{first: dict(given[first], winner=1)}), seal)
        # Such a request stays closed without a receipt, and never reaches a cache.
        report = replay.export(self.root/'engine', raw, self.root/'x', registry=self.root/'registry')
        self.assertEqual((report['status'], report['reason']), ('BLOCKED', 'sealed_test_partition'))
        with patch.object(replay, 'authorized'):
            report = replay.export(self.root/'engine', raw, self.root/'x', cache=self.cache)
        self.assertEqual((report['reason'], self.worker.jobs), ('sealed_games_are_never_cached', 0))
        # Only the authorized worker opens the recordings, and then each must be exactly its own task.
        body = replay.request(raw, self.root)
        exported = replay._export(body, package.staging(self.root/'sealed'))
        self.assertEqual((set(exported), exported['summary']['matches']), ({'summary'}, 6))
        other = snapshot(self.frozen, jobs[a], game=dict(stock=[740, 320, 200, 100]))
        for name, sent, field in (('stock', {a: other}, 'config.stock'), ('swap', {a: snaps[b], b: snaps[a]}, 'reverse')):
            changed = []
            for item in body['items']:
                snap = sent.get(item['task'], snaps[item['task']])
                (hidden/f'{name}-{item["task"]}.json').write_bytes(encode(snap))
                changed.append(dict(item, sha256=snap['sha256'], recording=str(hidden/f'{name}-{item["task"]}.json')))
            stage = package.staging(self.root/name)
            with self.assertRaisesRegex(replay.Refused, 'sealed_identity_mismatch: .*'+field):
                replay._export(dict(body, items=changed), stage)
            self.assertEqual(list(stage.iterdir()), [])
        with self.assertRaisesRegex(ValueError, 'never cached'):
            batches.Cache(self.cache).identity(raw['items'][0], salt=raw['salt'], fixture=False)
        archive.write(self.home.parent/'openings'/f'{made["seeds"][0]}.json.gz', dict(seed=1))
        with self.assertRaisesRegex(replay.Refused, 'claimed_by_another_study'):
            collection.sealed_request(self.home, made, given, seal)


class CommandTests(Case):
    def call(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = cli.main([str(a) for a in args])
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_the_documented_commands(self):
        code, report, _ = self.call('audit', self.home)
        self.assertEqual((code, report['status'], report['problems']), (3, 'INCOMPLETE', []))
        self.assertNotIn('rows', report)
        plan_file = self.root/'sealed.json'
        self.assertEqual(self.call('sealed-schedule', self.home, '--output', plan_file, '--families', 3)[0], 0)
        self.assertEqual(self.call('sealed-schedule', self.home, '--output', plan_file)[1]['reason'],
                         'ValueError: the output already exists')
        common = ('--engine', self.root/'engine', '--cache', self.cache)
        code, report, progress = self.call('collect', self.home, *common, '--output', self.root/'out',
                                           '--sealed-schedule', plan_file, '--batch', 5)
        self.assertEqual((code, report['complete'], len(progress.splitlines())), (0, True, 3))
        self.assertEqual(self.call('audit', self.home, '--cache', self.cache)[0], 0)
        code, report, _ = self.call('export', *common, '--request', self.root/'out'/'request.json',
                                    '--output', self.root/'single')
        self.assertEqual((code, report['budget']['reused']), (0, 12))
        shutil.rmtree(self.inside()[0])
        code, report, _ = self.call('collect', self.home, *common, '--output', self.root/'none')
        self.assertEqual((code, report['status']), (3, 'BLOCKED'))
        self.assertIn('missing-games/train', report['reason'])
        self.assertEqual(len(self.call('audit', self.home)[1]['problems']), 1)
        for inside in (self.home/'x', self.root/'engine'/'x'):
            self.assertEqual(self.call('collect', self.home, *common, '--output', inside)[1]['reason'], 'output_inside_input')

    def test_the_sealed_request_command(self):
        plan_file, target = self.root/'sealed.json', self.root/'request.json'
        self.call('sealed-schedule', self.home, '--output', plan_file, '--families', 2)
        registry.create(self.root/'registry')
        jobs = collection._sealed_jobs(self.frozen, load(plan_file)['seeds'])
        (self.root/'map.json').write_bytes(encode({digest(j): dict(
            tasks.declaration(snapshot(self.frozen, j)), recording=f'/absent/{digest(j)}') for j in jobs}))
        code, report, _ = self.call('sealed-request', self.home, '--sealed-schedule', plan_file, '--recordings',
                                    self.root/'map.json', '--registry', self.root/'registry', '--output', target)
        self.assertEqual((code, report), (0, dict(status='WRITTEN', games=4, families=2)))
        self.assertTrue(target.is_file())


@SIM
class ConstructionTests(unittest.TestCase):
    """The real Study, Pool and Runner constructors. Every world stays at tick 0."""
    def test_a_real_protocol_and_opening_snapshot_are_understood(self):
        study.Study(pilot.plan())
        real = study.Study(plan())
        with patch.object(collection, 'PUBLIC_RULES', real.profile['rules']):
            frozen = collection.Frozen(json.loads(encode(real.frozen)))
        self.assertEqual((frozen.id, frozen.pool), (real.id, real.pool().identity))
        for split in schema.SPLITS:
            self.assertEqual(digest(frozen.jobs(split)), digest(real.reference_jobs(split)))
        identity, job = next((p, j) for p, j in frozen.planned() if j['reverse'] and collection.outside(j['case']) is None)
        with patch.object(Runner, 'step', side_effect=AssertionError('stepped')):
            run, _ = games.setup(real.pool(), job, period=15)
        snap = json.loads(encode(run.snapshot()))
        self.assertEqual(snap['body']['tape'], [])
        # The documents that games.play itself writes, on a world where only the clock runs.
        settings = frozen.settings('train')
        identity, job = next((p, j) for p, j in frozen.planned() if p['split'] == 'train' and j['reverse']
                             and collection.outside(j['case']) is None)
        with still(end=75), TemporaryDirectory() as path:
            result, folder = games.play(real.pool(), job, **settings), Path(path)/identity['key']
            archive.write(folder/'summary.json.gz', dict(
                result['summary'], artifact=folder.name, recording=archive.write(folder/'recording.json.gz', result['inputs'])))
            archive.write(folder/'evidence.json.gz', result['evidence'])
            found = collection._recorded(folder, job, frozen, settings)
        self.assertEqual((found['recording'], found['match']), (result['evidence']['snapshot']['sha256'],
                                                                result['summary']['match']))
        self.assertEqual((found['seats']['q']['probes'], found['result'][3]), (1, 'conquest'))
        identity, job = next((p, j) for p, j in frozen.planned() if j['reverse'] and collection.outside(j['case']) is None)
        # The same seed, controllers and clock with another legal stock, built by the real engine.
        for stock, same in (([740, 320, 200, 100], False), ([200, 200, 100, 150], True)):
            case = dict(job['case'], game=dict(job['case']['game'], stock=stock))
            with patch.object(Runner, 'step', side_effect=AssertionError('stepped')):
                other, _ = games.setup(real.pool(), dict(job, case=case), period=15)
            body = json.loads(encode(other.snapshot()))['body']
            self.assertNotEqual(body['branch'], run.match)
            if same:
                tasks.check(body, frozen.expected(job))
            else:
                with self.assertRaisesRegex(ValueError, 'another opening: config.stock$'):
                    tasks.check(body, frozen.expected(job))

    def test_the_pinned_defaults_are_those_of_the_real_match(self):
        from sim.match import Match
        from dataclasses import asdict
        self.assertEqual(json.loads(encode(asdict(Match()))), tasks.MATCH)
        (book, stock), = tasks.STOCKS.items()
        asked = [dict(teams=[1, 2]), dict(teams=[1, 1, 2, 2], limit_s=240, stock=dict(food=5), strategies=['rush']*4),
                 dict(teams=[1, 2], stock=stock, ages=[1, 1], civs=['', ''], interval=3.0)]
        reply = json.loads(encode(tasks.engine_forms(asked, None)))
        tasks.confirm_engine(reply, asked, book=book, stock=stock)
        # Implicit and written-out defaults are one configuration, and no other value is.
        self.assertEqual(digest(tasks.full(asked[0], stock)), digest(tasks.full(asked[2], stock)))
        self.assertEqual(tasks.full(asked[1], stock)['stock'], [5, 0, 0, 0])
        self.assertNotEqual(digest(tasks.full(asked[0], stock)), digest(tasks.full(dict(asked[0], cap=99), stock)))
        with self.assertRaisesRegex(ValueError, 'unknown match setting'):
            tasks.full(dict(teams=[1, 2], unheard=1), stock)


class PilotTests(Case):
    arms = ('unresolved', 'unresolved')

    def recorded(self, folder, version):
        """What pilot.record leaves behind, with hand-written recordings that all reach the time limit."""
        out = {}
        for which in pilot.STUDIES[version]:
            body = (protocol if version == 'v1' else joined)(pilot.plan(which))
            frozen = collection.Frozen(body)
            home = self.study(folder/which, skip=lambda i: True, body=body)
            for split in schema.SPLITS:
                root, summaries = home/'reference'/split, []
                for p, j in frozen.planned():
                    if p['split'] == split:
                        # On Dot no seat of the four-minute study had a second legal action, the control always has.
                        snap = snapshot(frozen, j, course=[j['family'], j['reverse'], j['seat']], menu=1+(which == 'forks'))
                        self.worker.ends[snap['sha256']] = 'timeout'
                        summaries.append(record(root, frozen, p, j, snap, end='timeout', arms=self.arms))
                (root/'results.json.gz').unlink()
                archive.write(root/'results.json.gz', summaries)
            for path in (home/'reference'/s/'counts.json.gz' for s in ('train', 'dev')):
                counts = dict(archive.read(path), q=dict(samples=0, reason='none'))
                path.unlink()
                archive.write(path, counts)
            out[which] = dict(home=str(home), first=4, played=24, resumed=4)
            if version != 'v1':
                proofs = []
                for split in ('train', 'dev'):
                    for s in archive.read(home/'reference'/split/'results.json.gz'):
                        found = archive.read(home/'reference'/split/'games'/s['artifact']/'evidence.json.gz')
                        n = len(found['branches'])
                        proofs.append(dict(summary=digest(s), match=s['match'], snapshot=found['snapshot']['sha256'],
                                           branches=True, probes=n, forks=2*n))
                out[which].update(dict(proof=proofs[0]) if which == 'joint' else dict(proofs=proofs))
            if which in ('single', 'joint'):
                identity, job = next((p, j) for p, j in frozen.planned() if p['split'] == 'calibration')
                for name, stock in (('other-stock', pilot.OTHER_STOCK), ('same-stock', BOOK['stock'])):
                    record(folder/name, frozen, identity, job, snapshot(frozen, job, game=dict(stock=stock)), end='timeout')
                    for path in (folder/name/'games'/identity['key']).iterdir():
                        path.rename(folder/name/path.name)
                    shutil.rmtree(folder/name/'games')
        return out

    def test_every_check_of_the_dot_pilot_and_its_handoff_is_reached(self):
        """pilot.run with hand-written recordings in place of its games. The real one runs on Dot."""
        self.check_pilot('v1', PILOT_CHECKS)

    def test_every_check_of_the_joint_pilot_and_its_handoff_is_reached(self):
        self.check_pilot('v3', JOINT_CHECKS)

    def test_the_control_fails_when_a_clock_ending_became_a_label(self):
        """Forks that end by a decree of the fixture are comparable, which six real seconds never are."""
        self.arms = ('win', 'loss')
        report = self.pilot('v3')
        self.assertEqual((report['status'], [c['check'] for c in report['checks'] if not c['ok']]),
                         ('FAILED', ['forks: the clock gives no comparison and no label']))

    def pilot(self, wanted):
        replayed = self.worker.isolated

        def isolated(engine, job, *, timeout, version='v1'):
            if version != wanted:       # what the strict check of the real clone answers
                raise replay.Refused('verifier_revision_mismatch', 'BLOCKED')
            if job['task'] == 'pilot':
                return self.recorded(Path(job['folder']), version)
            return replayed(engine, job, timeout=timeout, version=version)
        with patch.object(replay, 'isolated', isolated):
            return pilot.run(self.root/'engine', self.root/'run', version=wanted)

    def check_pilot(self, wanted, count):
        report = self.pilot(wanted)
        self.assertEqual([c for c in report['checks'] if not c['ok']], [])
        names = [c['check'] for c in report['checks']]
        self.assertEqual((report['status'], len(names), len(set(names))), ('PASSED', count, count))
        # The model side binds the same collection. Nothing is fitted and no sealed game exists.
        with redirect_stdout(io.StringIO()) as text:
            code = value_cli.main(['handoff', str(self.root/'run'), '--output', str(self.root/'handoff')])
        found = json.loads(text.getvalue())
        self.assertEqual((code, [c for c in found['checks'] if not c['ok']]), (0, []))
        self.assertEqual(len(found['checks']), HANDOFF_CHECKS)

    def test_all_pilot_plans_are_frozen_small_open_duel_studies(self):
        for which, known, count in (('single', ['pressure'], 12), ('repeated', ['pressure', 'economy'], 24),
                                    ('joint', ['pressure'], 12), ('forks', ['pressure'], 24)):
            p = pilot.plan(which)
            rows = collection.Frozen((joined if which in pilot.STUDIES['v3'] else protocol)(deepcopy(p))).planned()
            self.assertEqual((p['known'], len(rows), {j['split'] for _, j in rows}), (known, count, set(schema.SPLITS)))
            self.assertTrue(all(collection.outside(c) is None for c in p['cases']))
            self.assertGreater(len(rows), pilot.BATCH)


if __name__ == '__main__':
    unittest.main()
