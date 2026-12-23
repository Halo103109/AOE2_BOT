"""Synthetic production opportunities. No fitted weights or training games."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from loop_cases import SIM, ENGINE, micro, scenario
from training.loop import games, response


def contact(*, rich=True, third=True):
    layout = scenario(limit=3)
    layout['units'].append(dict(label='second', kind='skirmisher', owner=2, pos=[22.5, 7.5]))
    if third:
        layout['units'].append(dict(label='third', kind='skirmisher', owner=2, pos=[22.5, 9.5]))
    if not rich:
        layout['slots'][0]['stock'] = [0]*4
    return micro(layout, subject=dict(kind='fixed', scope='period'))


@SIM
class ResponseTests(unittest.TestCase):
    def test_queue_renewal_is_not_an_immediate_paid_switch(self):
        from test_loop_mandate import start
        from training.loop.representation import TABLES
        runner = start()
        first = runner.preview(1)
        self.assertEqual(first['state']['tables']['options'][0][1][4], 'archer')
        self.assertTrue(games._can_produce(first))
        self.assertTrue(response.alternatives(first))
        while runner.session.tick == 0 or runner.session.tick < runner.next_tick[1]:
            runner.step()
        second = runner.preview(1)
        self.assertFalse(games._can_produce(second))
        self.assertFalse(response.alternatives(second))
        self.assertTrue(response.intents(second))
        columns = TABLES['options'].columns
        options = {tags[0]: (dict(zip(columns, values, strict=True)), tags)
                   for values, tags in second['state']['tables']['options']}
        wait, tags = options['skirmisher_full']
        self.assertEqual(tags[3:5], ['mandate', 'skirmisher'])
        self.assertEqual((wait['authorize_screens'], wait['authorize_bows']), (1, 0))
        self.assertEqual((wait['waiting_for_site'], wait['immediate_line']), (1, 0))

    def test_public_contact_and_executable_switch_are_both_required(self):
        self.assertFalse(response.alternatives(contact(third=False).preview(1)))
        poor = contact(rich=False)
        self.assertTrue(games._screen_contact(poor.session.observe(1)))
        self.assertFalse(response.alternatives(poor.preview(1)))
        run = contact()
        peek = run.preview(1)
        options = response.alternatives(peek)
        self.assertEqual([6, 7], list(options[:2]))
        self.assertIn(7, games._alternatives(peek, 5, 7, options))
        run.step()
        observed = games._outcomes(run, 1)['screen_response']
        self.assertEqual({k: observed[k] for k in ('visible', 'switchable', 'paid')},
                         dict(visible=1, switchable=1,
                                        paid=dict(bows=0, screens=2, scouts=0)))
        self.assertFalse(observed['windows']['60']['complete'])
        # Between decisions the bottom controller can submit untagged orders.
        entries = [dict(item='archer', tick=1, paid=1, verb='train', decision=None),
                   dict(item='scout', tick=2, paid=None, verb='train', decision=None)]
        self.assertEqual(response.execution(run.decisions, entries)['paid']['bows'], 1)

    def test_coincident_probe_is_single_and_absence_is_reported(self):
        pool = SimpleNamespace(engine=ENGINE, identity=ENGINE)
        for visible in (True, False):
            run = contact(third=visible)
            with patch.object(games, 'setup', return_value=(run, {})):
                result = games.play(pool, dict(seat=1, against=2), source='synthetic',
                                    probes=[0], tasks=['q'], screen_probe=True, alternatives=5)
            probes = result['summary']['probes']
            self.assertEqual(len(result['inputs']['q']), 1)
            trigger = [p for p in probes if p['trigger'] == 'screen-switch']
            self.assertEqual(len(trigger), 1)
            if visible:
                self.assertTrue(trigger[0]['immediate'])
                self.assertGreaterEqual(trigger[0]['effect']['variants'], 2)
                self.assertTrue({0, 6, 7}.issubset(trigger[0]['choices']))
                self.assertEqual(trigger[0]['status'], 'branched')
                self.assertEqual(len(probes), 1)
            else:
                self.assertEqual(trigger[0]['status'], 'not-reached')
