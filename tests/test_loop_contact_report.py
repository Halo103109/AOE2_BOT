"""Contact report on synthetic archives. No simulator, torch or recorded games."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from training.loop import archive, games
from training.loop.protocol import digest

ROOT = Path(__file__).resolve().parents[1]
# AOE2_sim also ships a package named tools. With it on the path, an ordinary
# import would find that package, so load this file directly.
_SPEC = spec_from_file_location('loop_contact_report', ROOT/'tools'/'loop_contact_report.py')
tool = module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)
CASE = dict(name='lines', lineup=['@', '?'], game=dict(teams=[1, 2], hz=2, limit_s=600))
FOES = ['screen-foe', 'bow-foe']


def protocol(**changes):
    plan = dict(name='synthetic', salt='contact-report-test', cases=[CASE], teach='rule', known=FOES,
                settings=dict(period=15, economy_s=60, probes=[], alternatives=5, screen_probe=True))
    plan.update(changes)
    return dict(plan=plan, openings=games.allocate(100, dict(train=2, dev=1, test=1), plan['salt']),
                pool=digest('pool'), engine=digest('engine'), entries=dict(rule={}), rules=None, book=None)


def contact(first=100, *, seconds=300, visible=4, intent=3, switchable=1, sixty=(0, 2, 1), more=(1, 1, 0)):
    """What response.execution stores. None as first means no contact."""
    if first is None:
        return dict(visible=0, switchable=0, intent=0, paid=dict.fromkeys(tool.LINES, 0), first_tick=None,
                    windows={'60': None, '120': None})
    windows, stop = {}, seconds*2
    for name, paid in (('60', sixty), ('120', [a+b for a, b in zip(sixty, more, strict=True)])):
        end = first+int(name)*2
        windows[name] = dict(start=first, end=end, complete=stop >= end, observed_s=(min(stop, end)-first)/2,
                             paid=dict(zip(tool.LINES, paid, strict=True)))
    return dict(visible=visible, switchable=switchable, intent=intent, first_tick=first, windows=windows,
                paid=dict.fromkeys(tool.LINES, 0))


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)/'synthetic-study'
        self.frozen = protocol()
        archive.write(self.home/'protocol.json.gz', self.frozen)
        self.root = self.home/'reference'/'train'
        self.schedule()

    def schedule(self, split='train', **changes):
        _, jobs, settings = tool.plan(self.home, split)
        body = dict(jobs=jobs, pool=self.frozen['pool'], entries=self.frozen['entries'],
                    engine=self.frozen['engine'], settings=settings)
        body.update(changes)
        root = self.home/'reference'/split
        (root/'schedule.json.gz').unlink(missing_ok=True)
        archive.write(root/'schedule.json.gz', body)
        self.keys = {digest(dict(pool=body['pool'], job=j, options=body['settings'])): j for j in body['jobs']}

    def summary(self, key, response=None, *, seconds=300, **changes):
        out = dict(job=self.keys[key], pool=self.frozen['pool'], engine=self.frozen['engine'], source='sim',
                   match=digest(['match', key]), evidence=digest('e'), recording=digest('r'), artifact=key,
                   seconds=seconds, subject=dict(decisions=20, screen_response=response or contact(seconds=seconds)))
        return dict(out, **changes)

    def publish(self, summary, key=None):
        archive.write(self.root/'games'/(key or summary['artifact'])/'summary.json.gz', summary)

    def of(self, opponent):
        return [k for k, j in self.keys.items() if j['opponent'] == opponent]

    def call(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            status = tool.main([str(self.home), *args])
        return status, json.loads(out.getvalue())

    def test_interim_counts_only_published_games(self):
        a = self.of(FOES[0])
        for key in a[:2]:
            self.publish(self.summary(key))
        self.publish(self.summary(a[2], contact(None)))
        (self.root/'games'/a[3]).mkdir()
        (self.root/'games'/a[3]/'.partial-x').write_bytes(b'half')
        b = self.of(FOES[1])
        archive.write(self.root/'games'/b[0]/'failed-0.json.gz', dict(error='x'))
        before = {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}
        status, out = self.call()
        self.assertEqual(before, {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()})
        self.assertEqual((status, out['status'], out['valid']), (0, 'interim', True))
        self.assertEqual(out['study'], digest(self.frozen))
        first, second = (out['opponents'][k] for k in FOES)
        self.assertEqual(first['games'], dict(planned=4, completed=3, rejected=0, failed=0, not_finished=1))
        self.assertEqual(first['openings'], dict(planned=2, with_games=2, both_directions=1))
        self.assertEqual(first['contact'], dict(
            no_contact_games=1, games=dict(visible=2, intent=2, immediate=2),
            decisions=dict(all=60, visible=8, intent=6, immediate=2)))
        self.assertEqual(second['games'], dict(planned=4, completed=0, rejected=0, failed=1, not_finished=3))
        self.assertEqual(second['windows']['60']['paid_per_game'], dict.fromkeys(tool.LINES))
        # An opening is complete overall only when every opponent is.
        self.assertEqual(out['overall']['openings'], dict(planned=2, with_games=2, both_directions=0))

    def test_truncation_and_missing_contact_stay_out_of_means(self):
        a = self.of(FOES[0])
        self.publish(self.summary(a[0]))
        self.publish(self.summary(a[1], contact(sixty=(0, 0, 0), more=(0, 0, 0), switchable=0)))
        self.publish(self.summary(a[2], contact(None)))
        # 100 ticks into a 130 s game: 80 s seen, so only the first window is whole.
        self.publish(self.summary(a[3], contact(seconds=130, sixty=(4, 0, 0), more=(9, 9, 9)), seconds=130))
        windows = self.call()[1]['opponents'][FOES[0]]['windows']
        self.assertEqual(windows['60'], dict(
            complete=3, truncated=0, no_contact=1, complete_without_payment=1,
            paid_total=dict(bows=4, screens=2, scouts=1),
            paid_per_game=dict(bows=1.333333, screens=.666667, scouts=.333333)))
        self.assertEqual(windows['120'], dict(
            complete=2, truncated=1, no_contact=1, complete_without_payment=1,
            paid_total=dict(bows=1, screens=3, scouts=1), paid_per_game=dict(bows=.5, screens=1.5, scouts=.5)))

    def test_final_results_need_full_coverage(self):
        rows = [self.summary(k) for k in self.keys]
        self.publish(rows[0])
        archive.write(self.root/'results.json.gz', rows)
        status, out = self.call()
        self.assertEqual((status, out['status'], out['summaries_absent']), (0, 'final', len(rows)-1))
        self.assertEqual(out['overall']['games']['completed'], 8)
        self.assertEqual(out['overall']['openings']['both_directions'], 2)
        for bad in (rows[:-1], rows+rows[:1], dict(rows=rows)):
            (self.root/'results.json.gz').unlink()
            archive.write(self.root/'results.json.gz', bad)
            status, out = self.call()
            self.assertEqual(status, 2)
            self.assertIn('incomplete split', out['error'])
        # Same length, wrong order: every moved record is named.
        (self.root/'results.json.gz').unlink()
        archive.write(self.root/'results.json.gz', [rows[1], rows[0], *rows[2:]])
        status, out = self.call()
        self.assertEqual((status, len(out['rejected']), out['overall']['games']['completed']), (1, 2, 6))

    def test_damaged_or_foreign_games_are_rejected_by_name(self):
        keys = list(self.keys)
        good = self.summary(keys[0])
        self.publish(good)
        cut = self.root/'games'/keys[1]/'summary.json.gz'
        cut.parent.mkdir()
        cut.write_bytes((self.root/'games'/keys[0]/'summary.json.gz').read_bytes()[:-20])
        edited = self.root/'games'/keys[2]/'summary.json.gz'
        edited.parent.mkdir()
        record = dict(body=self.summary(keys[2]), sha256=digest('other'))
        edited.write_bytes(gzip.compress(json.dumps(record).encode()))
        self.publish(good, keys[3])
        self.publish(self.summary(keys[4], engine=digest('elsewhere')))
        self.publish(self.summary(keys[5], source='synthetic'))
        self.publish(self.summary(keys[6], match=good['match']))
        self.publish(self.summary(keys[7], subject=dict(decisions=20)))
        status, out = self.call()
        self.assertEqual((status, out['valid'], out['overall']['games']['completed']), (1, False, 1))
        self.assertEqual([r['artifact'] for r in out['rejected']], keys[1:])
        self.assertEqual(out['overall']['games']['not_finished'], 0)
        self.assertNotIn(str(self.home), json.dumps(out))

    def test_inconsistent_contact_records_are_rejected(self):
        def change(**values):
            return dict(contact(), **values)

        flipped, shrunk, moved = contact(), contact(), contact()
        flipped['windows']['120']['complete'] = False
        shrunk['windows']['120']['paid']['screens'] = 0
        moved['windows']['60']['start'] = 0
        ghost = dict(contact(None), windows=contact()['windows'])
        bad = [flipped, shrunk, moved, ghost, change(intent=9), change(switchable=4), change(visible=True),
               change(first_tick=900)]
        for key, response in zip(self.keys, bad, strict=True):
            self.publish(self.summary(key, response))
        status, out = self.call()
        self.assertEqual((status, len(out['rejected'])), (1, len(bad)))
        self.assertEqual(out['overall']['windows']['60']['complete'], 0)

    def test_other_studies_and_splits_are_never_mixed(self):
        self.publish(self.summary(next(iter(self.keys))))
        self.schedule('dev')
        self.root = self.home/'reference'/'dev'
        self.assertEqual(self.call('--split', 'dev')[1]['overall']['games']['completed'], 0)
        self.root = self.home/'reference'/'train'
        for split in ('test', 'calibration'):
            with self.assertRaises(ValueError):
                tool.report(self.home, split)
        changed = tool.plan(self.home, 'train')[1]
        for name, value in (('pool', digest('b')), ('engine', digest('b')), ('settings', {}),
                            ('jobs', changed[:-1]), ('entries', {})):
            self.schedule(**{name: value})
            status, out = self.call()
            self.assertEqual((status, out['error']), (2, f'ValueError: schedule: {name} from another study'))
        self.schedule()
        (self.root/'games'/digest('stray')).mkdir()
        self.assertIn('another schedule', self.call()[1]['error'])

    def test_missing_or_replaced_protocol(self):
        other = deepcopy(self.frozen)
        other['plan']['salt'] = 'another-salt'
        other['openings'] = protocol(salt='another-salt')['openings']
        path = self.home/'protocol.json.gz'
        path.unlink()
        self.assertEqual(self.call()[0], 2)
        archive.write(path, other)
        self.assertIn('jobs from another study', self.call()[1]['error'])
        path.write_bytes(b'not gzip')
        self.assertIn('protocol', self.call()[1]['error'])

    def test_command_line_without_simulator_or_torch(self):
        key = next(iter(self.keys))
        self.publish(self.summary(key))
        code = ('import runpy, sys\n'
                'class Block:\n'
                '    def find_spec(self, name, path=None, target=None):\n'
                '        if name.split(".")[0] in ("sim", "torch"):\n'
                '            raise ImportError(name)\n'
                'sys.meta_path.insert(0, Block())\n'
                'runpy.run_module("tools.loop_contact_report", run_name="__main__")\n')
        done = subprocess.run([sys.executable, '-B', '-c', code, str(self.home), '--split', 'train'],
                              cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60,
                              env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING='utf8'))
        self.assertEqual((done.returncode, done.stderr), (0, ''))
        self.assertEqual(json.loads(done.stdout)['overall']['games']['completed'], 1)


if __name__ == '__main__':
    unittest.main()
