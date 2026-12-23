"""Hand-written archives for the frozen pilot plan. No simulator, fit or sampled game."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_cases import ENGINE, REFERENCE
from tools import loop_branch_review as review, loop_support
from training.loop import archive, games, shards
from training.loop.pool import builtin
from training.loop.protocol import digest
from training.loop.rewards import bounds
from training.loop.study import assignments

PLAN = json.loads((Path(__file__).resolve().parents[1]/'experiments/learning/screen-pilot-v3.json').read_bytes())
OPTS = PLAN['settings']
ENTRIES = builtin()
ENTRIES['rule']['controller'].update({k: OPTS[k] for k in ('tactics', 'scope', 'reserve', 'extras')})
FROZEN = dict(plan=PLAN, openings=assignments(PLAN), entries=ENTRIES, reference=REFERENCE, engine=ENGINE,
              pool=digest('pool'))
SCREEN, RANGE = 'feudal-lines/screen-pressure', 'feudal-lines/range-pressure'
LEGAL = [0, 1, 4, 6, 7, 8, 40]
TICK, LIMIT = 450, 9000
# The reported first family: 7 loses, 0 wins, the rest runs out of time.
PILOT = {7: 'loss', 0: 'win', 6: 'unresolved', 8: 'unresolved', 4: 'unresolved'}
SETTLED = {7: 'loss', 0: 'win', 6: 'win', 8: 'loss', 4: 'loss'}


def order(j):
    return FROZEN['openings'][j['split']].index(j['seed'])


def script(j):
    """Arms of the first start in play order, or the outcome of a game without contact."""
    return PILOT if j['opponent'] == 'screen-pressure' else 'win'


def final(j, action):
    # Actions 4 and 8 share one recording, as observed in the real first family.
    return digest([digest(j), 4 if action == 8 else action])


def game(j, arms):
    """Return summary and Q audit in the shape the frozen recorder writes."""
    fork = isinstance(arms, dict)
    end = next(iter(arms.values())) if fork else arms
    match = digest(['match', j])
    stop = {a: LIMIT if t == 'unresolved' else 6000 for a, t in arms.items()} if fork else {}
    probe = dict(requested=None, trigger='screen-switch', status='not-reached')
    audit = None
    if fork:
        paid = {0: [], 6: [[24, 24, 'archer', 5]], 7: [[24, 24, 'skirmisher', 5]]}
        effect = [dict(action=a, paid=paid.get(a, [[0, 0, 'scout', 6]]), stop=TICK+30) for a in arms]
        probe.update(status='branched', tick=TICK, choices=list(arms), immediate=False, start=digest(['start', j]),
                     tape_frames=75, effect=dict(variants=len({digest(e['paid']) for e in effect}), choices=effect))
        audit = dict(match=match, family=j['family'], seed=j['seed'], split=j['split'], source='sim-branch',
                     tick=TICK, seat=j['seat'], start=probe['start'], continuation=match, legal=LEGAL,
                     count=len(arms), censored='unresolved' in arms.values(),
                     bounds={str(a): list(bounds(t)) for a, t in arms.items()},
                     attempts=[dict(action=a, target=t, match=digest([match, TICK, [(j['seat'], a)]]),
                                    final=final(j, a), order_digest=digest([a, 'order']), stop=stop[a])
                               for a, t in arms.items()])
    first = next(iter(arms)) if fork else 6
    summary = dict(
        job=j, pool=FROZEN['pool'], engine=ENGINE, source='sim', match=match, evidence=REFERENCE,
        hash=final(j, first), seconds=(stop[first] if fork else 6000)/2,
        status={'draw': 'draw', 'unresolved': 'timeout'}.get(end, 'win'),
        winners={'win': [j['seat']], 'loss': [j['against']]}.get(end, []), probes=[probe],
        subject=dict(target=end, actions={'0': 90, str(first): 3},
                     screen_response=dict(intent=9 if fork else 0, first_tick=TICK if fork else None)),
        opponent=dict(target={'win': 'loss', 'loss': 'win'}.get(end, end)))
    return summary, audit


class BranchReviewTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.top = Path(temp.name)
        self.home = self.freeze(FROZEN)

    def freeze(self, frozen, name=None):
        home = self.top/(name or frozen['plan']['name']+'-'+digest(frozen)[:16])
        archive.write(home/'protocol.json.gz', frozen)
        return home

    def fill(self, split='train', arms=script, edit=None):
        """edit(summary, audit) runs before sealing, so only the content checks can object."""
        jobs = games.schedule(PLAN['cases'], FROZEN['openings'][split], ['rule'], PLAN['known'],
                              salt=PLAN['salt'], split=split, stage='reference')
        results, chunks, empty = [], [], []
        for j in jobs:
            s, a = deepcopy(game(j, arms(j)))
            if edit:
                a = edit(s, a) or a
            results.append(s)
            source = dict(family=j['family'], match=s['match'], seed=j['seed'], split=split, source='sim')
            if s['probes'][0]['status'] != 'branched':
                empty.append(source)
                continue
            n = 0 if a['censored'] else a['count']
            chunks.append(dict(source, key=digest(a), groups=int(n > 0), audits=[a], stats=dict(
                families=1, episodes=1, samples=n, censored=int(a['censored']), source='sim-branch')))
        root = self.home/'reference'/split
        archive.write(root/'results.json.gz', results)
        archive.write(root/'datasets'/'q'/'index.json.gz', dict(
            schema=shards.SCHEMA, task='q', reference=REFERENCE, engine=ENGINE, split=split, salt=PLAN['salt'],
            behavior=None, chunks=chunks, untriggered=empty, results=digest(results)))
        return results

    def one(self, edit):
        """Apply edit to the first contact game only."""
        def apply(s, a):
            if a and order(s['job']) == 0 and not s['job']['reverse']:
                return edit(s, a)
        return apply

    def test_reported_pattern(self):
        self.fill()
        out = review.report(self.home)
        self.assertEqual((out['evidence'], out['issues'], out['games'], out['openings'], out['verified_first_arms']),
                         ('complete', [], 64, 16, 32))
        self.assertEqual(json.loads(json.dumps(out)), out)
        r = out['opponents'][SCREEN]
        self.assertEqual(r['natural'], dict(games=32, openings=16, openings_with_unresolved=0,
                                            labels=dict(win=0, draw=0, loss=32, unresolved=0)))
        # Every sibling group is censored although every parent game ended.
        self.assertEqual(r['siblings'], dict(starts=32, openings=16, censored=32, censored_openings=16,
                                             censored_with_resolved_parent=32, unresolved_arms={'3': 32}))
        self.assertEqual(r['first_choice'], {'7:skirmisher_full': 32})
        self.assertEqual(r['actions']['40:screen_scout_full'], dict(
            legal=32, tried=0, legal_untried=32, tried_as_first=0, win=0, draw=0, loss=0, unresolved=0))
        self.assertEqual(r['actions']['4:scout'], dict(
            legal=32, tried=32, legal_untried=0, tried_as_first=0, win=0, draw=0, loss=0, unresolved=32))
        self.assertEqual(r['scout_pair'], dict(actions=[4, 8], both_tried=32, same_payment=32, same_final=32,
                                               same_payment_and_final=32, same_outcome=32))
        self.assertEqual(r['zero_minus_teacher'], dict(
            pairs=32, teacher_chose_zero=0, identical_final=0, openings=16, pessimistic=1., optimistic=1.,
            incomplete_openings={}))
        calm = out['opponents'][RANGE]
        self.assertEqual(calm['start_status'], {'branched': 0, 'no-payment-difference': 0, 'not-reached': 32})
        self.assertEqual((calm['actions'], calm['zero_minus_teacher']['pessimistic']), ({}, None))

    def test_bounds_weigh_openings_equally_and_name_incomplete_mirrors(self):
        def arms(j):
            if j['opponent'] != 'screen-pressure' or order(j) > 1:
                return 'win'
            if order(j) == 0:
                return SETTLED                                  # both mirrors: 1 - 0
            return 'loss' if j['reverse'] else {7: 'unresolved', 0: 'draw', 6: 'win'}  # one: .5 - [0, 1]
        self.fill(arms=arms)
        r = review.report(self.home)['opponents'][SCREEN]
        z = r['zero_minus_teacher']
        self.assertEqual((z['pairs'], z['openings'], z['pessimistic'], z['optimistic']), (3, 2, .25, .75))
        family = games.family(FROZEN['openings']['train'][1])
        self.assertEqual(z['incomplete_openings'], {family: dict(pairs=1, scheduled=2)})
        self.assertEqual((r['natural']['labels']['unresolved'], r['natural']['openings_with_unresolved'],
                          r['siblings']['censored']), (1, 1, 1))
        self.assertEqual(r['scout_pair']['both_tried'], 2)

    def test_both_sides_unresolved_span_the_whole_range(self):
        self.fill(arms=lambda j: {7: 'unresolved', 0: 'unresolved'} if j['opponent'] == 'screen-pressure' else 'win')
        z = review.report(self.home)['opponents'][SCREEN]['zero_minus_teacher']
        self.assertEqual((z['pessimistic'], z['optimistic']), (-1., 1.))

    def test_teacher_choosing_zero_is_counted_but_not_a_contrast(self):
        self.fill(arms=lambda j: {0: 'win', 6: 'loss'} if j['opponent'] == 'screen-pressure' else 'win')
        z = review.report(self.home)['opponents'][SCREEN]['zero_minus_teacher']
        self.assertEqual((z['teacher_chose_zero'], z['pairs'], z['pessimistic']), (32, 0, None))

    def test_same_payment_does_not_imply_the_same_game(self):
        def edit(s, a):
            a['attempts'][-1].update(final=digest(['later', s['match']]))
        self.fill(edit=self.one(edit))
        pair = review.report(self.home)['opponents'][SCREEN]['scout_pair']
        self.assertEqual((pair['same_payment'], pair['same_final'], pair['same_outcome']), (32, 31, 32))

    def test_starts_without_payment_difference_stay_visible(self):
        def edit(s, a):
            p = s['probes'][0]
            for c in p['effect']['choices']:
                c['paid'] = []
            p['effect']['variants'] = 1
            p['status'] = 'no-payment-difference'
            del p['start'], p['tape_frames']
        self.fill(edit=self.one(edit))
        r = review.report(self.home)['opponents'][SCREEN]
        self.assertEqual(r['start_status'], {'branched': 31, 'no-payment-difference': 1, 'not-reached': 0})
        self.assertEqual(r['first_choice_without_payment_difference'], {'7:skirmisher_full': 1})
        self.assertEqual(len(r['zero_minus_teacher']['incomplete_openings']), 1)

    def test_every_disagreement_is_named_and_withholds_the_numbers(self):
        def arm(k, **change):
            return lambda s, a: a['attempts'][k].update(change)

        def probe(**change):
            return lambda s, a: s['probes'][0].update(change)
        cases = {
            'another recording': arm(0, final=digest('other')),
            'different outcomes': lambda s, a: (a['attempts'][0].update(target='draw'),
                                                a['bounds'].update({'7': [.5, .5]})) and None,
            'different times': arm(0, stop=5000),
            'two endings': arm(4, stop=8000),
            'invalid arm evidence': arm(1, match=digest('other')),
            'repeated intervention': arm(1, order_digest=digest([7, 'order'])),
            'bounds disagree': lambda s, a: a['bounds'].update({'0': [0., 1.]}),
            'other arms': lambda s, a: a['attempts'].reverse(),
            'legal menu': lambda s, a: a.update(legal=[0, 4, 6, 7]),
            'another start': probe(start=digest('other')),
            'status disagrees': lambda s, a: s['probes'][0]['effect'].update(variants=2),
            'counted intents': lambda s, a: s['subject']['screen_response'].update(intent=0),
            'before contact': lambda s, a: s['subject']['screen_response'].update(first_tick=TICK+30),
            'never played': lambda s, a: s['subject'].update(actions={'0': 99}),
            'unexpected start record': probe(trigger='clock'),
        }
        for reason, edit in cases.items():
            with self.subTest(reason):
                self.fill(edit=self.one(lambda s, a: edit(s, a) and None))
                out = review.report(self.home)
                self.assertEqual((out['evidence'], out['opponents'], len(out['issues'])), ('invalid', None, 1))
                issue = out['issues'][0]
                self.assertRegex(issue['reason'], reason)
                self.assertEqual((issue['opponent'], issue['seed'], issue['reverse']),
                                 ('screen-pressure', FROZEN['openings']['train'][0], False))
                for path in (self.home/'reference').rglob('*.gz'):
                    path.unlink()

    def test_all_bad_games_are_listed(self):
        self.fill(edit=lambda s, a: a and a['attempts'][0].update(final=digest('other')))
        self.assertEqual(len(review.report(self.home)['issues']), 32)

    def test_only_three_files_of_the_chosen_partition_are_opened(self):
        self.fill('dev')
        for name in ('reference/train/results', 'reference/calibration/results', 'reference/test/results',
                     'reference/dev/datasets/value/index', 'reference/dev/datasets/q/'+'0'*64,
                     'reference/dev/games/'+'0'*64+'/recording', 'heads/q/model'):
            path = self.home/(name+'.json.gz')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'never open')
        before = {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}
        opened = []

        def spy(path, *args):
            opened.append(path.relative_to(self.home.absolute()).as_posix())
            return archive.read(path, *args)
        with patch.object(review, 'read', spy), patch.object(loop_support, 'read', spy):
            self.assertEqual(review.report(self.home, 'dev')['openings'], 8)
        self.assertEqual(opened, ['protocol.json.gz', 'reference/dev/results.json.gz',
                                  'reference/dev/datasets/q/index.json.gz'])
        self.assertEqual({p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}, before)
        for split in ('test', 'calibration'):
            with self.assertRaisesRegex(ValueError, 'only train and dev'):
                review.report(self.home, split)

    def test_other_designs_are_refused(self):
        def plan(**settings):
            return dict(FROZEN, plan=dict(PLAN, settings=dict(OPTS, **settings)))
        entries = deepcopy(ENTRIES)
        entries['rule']['controller']['priority'] = ['archer']
        for frozen, reason in ((plan(probes=[300]), 'first-counter'), (plan(screen_probe=False), 'first-counter'),
                               (dict(FROZEN, entries=entries), 'plain visible rule'),
                               (dict(FROZEN, openings=dict(FROZEN['openings'], train=[1])), 'follow from the plan')):
            with self.assertRaisesRegex(ValueError, reason):
                review.report(self.freeze(frozen))
        with self.assertRaisesRegex(ValueError, 'belong'):
            review.report(self.freeze(FROZEN, 'copy'))

    def test_command_reports_missing_and_damaged_evidence(self):
        def run(*args):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = review.main([str(self.home), *args])
            return code, json.loads(out.getvalue()) if out.getvalue() else err.getvalue()
        code, out = run()
        self.assertEqual((code, out['evidence'], out['files'], out['split']),
                         (0, 'incomplete', dict(results='missing'), 'train'))
        self.fill()
        self.assertEqual(run()[1]['evidence'], 'complete')
        path = self.home/'reference/train/datasets/q/index.json.gz'
        index = archive.read(path)
        path.unlink()
        self.assertEqual(run()[1]['files'], dict(results='complete', q='missing'))
        archive.write(path, dict(index, chunks=index['chunks'][:-1]))
        code, out = run()
        self.assertEqual((code, out['evidence'], out['opponents']), (1, 'invalid', None))
        self.assertIn('incomplete index', out['issues'][0]['reason'])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run('--split', 'test')
        (self.home/'protocol.json.gz').write_bytes(b'broken')
        code, text = run()
        self.assertEqual(code, 1)
        self.assertIn('cannot review', text)


if __name__ == '__main__':
    unittest.main()
