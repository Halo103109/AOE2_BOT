"""First contact, waiting intent and fixed payment windows. Synthetic scenes only."""
from copy import deepcopy
import unittest

from loop_cases import SIM
from test_loop_mandate import EXTRAS, SCREENS, drive, scene, start
from training.loop import response
from training.loop.actions import ACTIONS, PRODUCTION
from training.loop.observation import FIELDS
from training.loop.representation import TABLES

COLUMNS = TABLES['options'].columns
EMPTY = dict(bows=0, screens=0, scouts=0)
FULL = {name: PRODUCTION.index(name+'_full') for name in ('archer', 'skirmisher', 'scout')}
SINGLE = {name: PRODUCTION.index(name) for name in FULL}
AUTHORITY = dict(archer='authorize_bows', skirmisher='authorize_screens', scout='authorize_scouts')
FAMILY = dict(archer='bows', skirmisher='screens', scout='horses')


def option(name='base', *, stance='base', **values):
    return [[values.get(c, 0.) for c in COLUMNS], [name, stance, '', '', '', '']]


def ready(line, full=True):
    return option(line+'_full'*full, **{FAMILY[line]: .2, 'immediate_line': .2, AUTHORITY[line]: float(full)})


def waiting(line, **values):
    return option(line+'_full', **{AUTHORITY[line]: 1., 'waiting_for_site': 1., **values})


def decision(tick=0, options=None, *, screens=3, hz=2):
    """Only the fields a decision record has in common with this module."""
    x = [0.]*len(FIELDS)
    x[FIELDS.index('visible_screens')] = screens/20
    options = {0: option()} if options is None else {0: option(), **options}
    return dict(tick=tick, hz=hz, x=x, state=dict(choices=list(options), tables=dict(
        options=list(options.values()))))


def job(tick, item='skirmisher', *, paid=True, verb='train', decision=None):
    return dict(tick=tick, item=item, verb=verb, paid=tick if paid else None, decision=decision)


class ContactTest(unittest.TestCase):
    def test_waiting_is_intent_but_not_immediate(self):
        row = decision(options={FULL[k]: waiting(k) for k in FULL})
        self.assertEqual(response.alternatives(row), ())
        self.assertEqual(response.intents(row), (FULL['archer'], FULL['skirmisher'], FULL['scout']))
        # One busy stable next to idle ranges adds an intent, never an order.
        options = {SINGLE['archer']: ready('archer', False), SINGLE['skirmisher']: ready('skirmisher', False),
                   FULL['archer']: ready('archer'), FULL['skirmisher']: ready('skirmisher'),
                   FULL['scout']: waiting('scout')}
        row = decision(options=options)
        self.assertEqual(response.alternatives(row), (6, 7, 3))
        self.assertEqual(response.intents(row), (6, 7, 8, 3))

    def test_no_contact_no_choice_or_old_queue(self):
        both = {FULL[k]: waiting(k) for k in ('archer', 'skirmisher')}
        self.assertEqual(response.intents(decision(options=both, screens=2)), ())
        self.assertEqual(response.intents(decision(options=both)), (6, 7))
        for options in (None, {6: waiting('archer')}, {7: waiting('skirmisher'), 8: waiting('scout')},
                        {1: option('bank'), 6: waiting('archer')},
                        # A posture variant is not a production choice.
                        {6: waiting('archer'), 17: option('skirmisher_full', stance='attack',
                                                          authorize_screens=1., waiting_for_site=1.)},
                        # An authority without a busy producer or an order proves nothing.
                        {6: waiting('archer'), 7: waiting('skirmisher', waiting_for_site=0.)}):
            self.assertEqual(response.intents(decision(options=options)), ())

    def test_order_scope_base_duplicates_are_kept(self):
        bows, screens = option(bows=.2), option(screens=.2)
        for base, other, expected in ((bows, 'skirmisher', (0, 3)), (screens, 'archer', (2, 0))):
            row = decision(options={0: base, SINGLE[other]: ready(other, False)})
            self.assertEqual(response.alternatives(row), expected)
            self.assertEqual(response.intents(row), expected)

    def test_windows_are_half_open_and_independent_of_the_menu(self):
        # Contact at 50 s. No later menu offers any choice at all.
        trace = [decision(t, screens=3 if t >= 100 else 0) for t in range(0, 400, 30)]
        first = next(r['tick'] for r in trace if r['tick'] >= 100)
        self.assertEqual(first, 120)
        jobs = [job(119), job(120), job(130, 'archer'), job(150, 'scout', decision='x'),
                job(160, paid=False), job(170, 'villager'), job(180, 'crossbows', verb='research'),
                job(239, 'elite_skirmisher'), job(240, 'crossbowman'), job(359, 'hussar'), job(360)]
        out = response.execution(trace, jobs, stop=400)
        self.assertEqual((out['visible'], out['switchable'], out['intent']), (10, 0, 0))
        self.assertEqual((out['paid'], out['first_tick']), (EMPTY, 120))
        self.assertEqual(out['windows'], {
            '60': dict(start=120, end=240, complete=True, observed_s=60.,
                       paid=dict(bows=1, screens=2, scouts=1)),
            '120': dict(start=120, end=360, complete=True, observed_s=120.,
                        paid=dict(bows=2, screens=2, scouts=2))})

    def test_losing_sight_does_not_restart_the_clock(self):
        trace = [decision(0), decision(30, screens=0), decision(60), decision(200)]
        out = response.execution(trace, [job(10), job(90), job(210)], stop=300)
        self.assertEqual((out['first_tick'], out['visible']), (0, 3))
        self.assertEqual([w['paid']['screens'] for w in out['windows'].values()], [2, 3])

    def test_truncated_unknown_and_absent(self):
        trace, jobs = [decision(0), decision(30)], [job(0), job(33)]
        cut = response.execution(trace, jobs, stop=150)['windows']
        self.assertEqual([(w['complete'], w['observed_s']) for w in cut.values()], [(True, 60.), (False, 75.)])
        self.assertEqual(cut['120']['paid']['screens'], 2)
        edge = response.execution(trace, jobs, stop=120)['windows']
        self.assertEqual([w['complete'] for w in edge.values()], [True, False])
        unknown = response.execution(trace, jobs)['windows']
        self.assertEqual([(w['complete'], w['observed_s']) for w in unknown.values()], [(None, None)]*2)
        for rows in ([], [decision(0, screens=2)]):
            out = response.execution(rows, jobs, stop=150)
            self.assertIsNone(out['first_tick'])
            self.assertEqual(out['windows'], {'60': None, '120': None})
            self.assertEqual((out['visible'], out['intent'], out['paid']), (0, 0, EMPTY))
        with self.assertRaises(ValueError):
            response.execution(trace, jobs, stop=29)

    def test_legacy_payment_count_is_unchanged(self):
        choice = {6: ready('archer'), 7: ready('skirmisher')}
        trace = [decision(0, choice), decision(30), decision(60, choice)]
        out = response.execution(trace, [job(0), job(6, 'archer'), job(36), job(61, 'scout'), job(400)])
        self.assertEqual((out['visible'], out['switchable'], out['intent']), (3, 2, 2))
        self.assertEqual(out['paid'], dict(bows=1, screens=2, scouts=1))
        self.assertEqual(out['windows']['60']['paid'], dict(bows=1, screens=2, scouts=1))


@SIM
class ContactRunTest(unittest.TestCase):
    def outcome(self, run):
        trace = [r for r in run.decisions if r['seat'] == 1]
        jobs = [j for j in run.ledger.jobs if j['owner'] == 1]
        before = deepcopy((trace, jobs))
        out = response.execution(trace, jobs, stop=run.session.tick)
        self.assertEqual((trace, jobs), before)
        return trace, jobs, out

    def test_payments_inside_waiting_periods_are_counted(self):
        run = start(scene(stable=True, limit=90))
        drive(run, SCREENS)
        trace, jobs, out = self.outcome(run)
        self.assertEqual(out['intent'], out['visible'])
        self.assertLess(out['switchable'], out['intent'])
        paid = [j['tick'] for j in jobs if j['item'] == 'skirmisher' and j['paid'] is not None]
        self.assertEqual(out['windows']['60']['paid'], dict(EMPTY, screens=sum(t < 120 for t in paid)))
        self.assertEqual(out['windows']['120']['paid'], dict(EMPTY, screens=len(paid)))
        self.assertGreater(len(paid), out['paid']['screens'])
        self.assertEqual([w['complete'] for w in out['windows'].values()], [True, False])

    def test_delegated_base_orders_are_counted(self):
        run = start(scene(limit=75))
        drive(run, 'base')
        trace, jobs, out = self.outcome(run)
        lines = [j for j in jobs if j['item'] == 'archer' and j['tick'] < 120]
        self.assertTrue(any(j['decision'] is None for j in lines))
        self.assertEqual(out['windows']['60']['paid'], dict(EMPTY, bows=len(lines)))

    def test_intents_name_legal_slots_of_the_real_menu(self):
        run = start(scene(stable=True, limit=60), extras=EXTRAS)
        drive(run, SCREENS, beats=5)
        while run.session.tick < run.next_tick[1]:
            run.step()
        peek = run.preview(1)
        self.assertEqual(response.alternatives(peek), ())
        found = response.intents(peek)
        self.assertEqual([ACTIONS[i][0] for i in found[:2]], ['archer_full', SCREENS])
        self.assertTrue(all(peek['mask'][i] for i in found))
        # Out of sight or below three, the same menu is no contact.
        few = start(scene(foes=2, limit=30))
        few.step()
        self.assertEqual(response.intents(few.decisions[0]), ())


if __name__ == '__main__':
    unittest.main()
