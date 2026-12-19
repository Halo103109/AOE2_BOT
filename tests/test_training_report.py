from copy import deepcopy
from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.training_report import INDEX, PAGE, curve, data, page, read, verify_log
from training.studies import studies


class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.remote = []
        self.record = []
        self.in_records = False

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if d.get('id'):
            self.ids.append(d['id'])
        if 'src' in d or tag in ('link', 'iframe', 'embed'):
            self.remote.append(tag)
        if tag == 'script':
            self.in_records = d.get('id') == 'records'

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_records = False

    def handle_data(self, text):
        if self.in_records:
            self.record.append(text)


class TrainingReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = data()

    def test_report_is_reproducible_and_standalone(self):
        current = PAGE.read_text(encoding='utf8')
        self.assertEqual(current, page(self.payload))
        parsed = Markup()
        parsed.feed(current)
        self.assertFalse(parsed.remote)
        self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
        self.assertEqual(json.loads(''.join(parsed.record)), json.loads(json.dumps(self.payload)))

    def test_no_mixing_sample_units(self):
        n = self.payload['summary']
        self.assertEqual(n['jobs'], 7)
        self.assertEqual(n['checkpoints'], 35)
        self.assertEqual(n['games'], 13516800)
        self.assertEqual(n['decisions'], n['games']*24)
        self.assertEqual(n['single'], 245760000)
        self.assertEqual(n['local'], 69120)
        for study in self.payload['studies']:
            for series in study['series'].values():
                self.assertEqual(len(series), 5)
                for one in series:
                    self.assertEqual(len(one), len(study['ticks']))

    def test_defense_groups_preserve_the_reference_arm(self):
        result = self.payload['defense']
        self.assertFalse(result['approved'])
        self.assertEqual(result['chosen'], '0.5.6')
        self.assertEqual([g['n'] for g in result['groups']], [10240]+[2560]*4+[4096]*4)
        for g in result['groups']:
            first, second, third = g['rows']
            if g['kind'] == 'gap':
                expected = [x['gap']-first['gap'] for x in (second, third)]
            else:
                expected = [(third['points']-x['points'])*100 for x in (first, second)]
            for delta, value in zip(g['delta'], expected, strict=True):
                self.assertAlmostEqual(delta['delta'], value, delta=.00016)
                self.assertLessEqual(delta['ci95'][0], delta['delta'])
                self.assertGreaterEqual(delta['ci95'][1], delta['delta'])

    def test_no_invented_call_or_raid(self):
        scenes = self.payload['stories']['orders']
        self.assertEqual(len(scenes), 128)
        for situation, choices in scenes.items():
            if situation[0] in '01':
                self.assertNotIn(3, choices)
            if situation[1] == '0':
                self.assertNotIn(2, choices)
                self.assertNotIn(4, choices)
        self.assertEqual(scenes['31800'][:2], [2, 3])
        self.assertEqual(scenes['03810'][1], 0)
        self.assertEqual(scenes['02810'][1], 2)
        self.assertEqual(scenes['01800'][5], 4)
        self.assertEqual(scenes['01801'][4], 0)

    def test_reject_changed_logs_and_render_text_safely(self):
        spec = studies()[0]
        rec = read(INDEX)[spec['id']]
        with TemporaryDirectory() as folder:
            f = Path(folder)/'bad.csv'
            f.write_text('seed,loss\n1,0\n')
            with self.assertRaises(ValueError):
                curve(f, rec, spec)
        altered = deepcopy(self.payload)
        altered['stories']['names'] = ['</script><script>unsafe()']
        self.assertNotIn('<script>unsafe()', page(altered))

    def test_compare_every_original_metric_including_interior_steps(self):
        with TemporaryDirectory() as folder:
            log = Path(folder)/'learning.csv'
            lines = 'seed,step,loss\n4,1,0.5\n4,2,0.3\n4,3,0.2\n'
            spec = dict(id='ppo-fixture', seeds=[4])
            with ZipFile(Path(folder)/'raw.zip', 'w') as z:
                z.writestr('4/metrics.json', json.dumps(
                    [dict(step=i+1, loss=x) for i, x in enumerate([.5, .3, .2])]))
                log.write_text(lines)
                self.assertEqual(verify_log(z, log, spec), 3)
                for damaged in (lines.replace('0.3', '0.4'), lines.replace('4,2,0.3\n', '')):
                    log.write_text(damaged)
                    with self.assertRaises(ValueError):
                        verify_log(z, log, spec)
