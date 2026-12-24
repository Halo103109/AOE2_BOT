"""Exact simulator identities. Only configuration and tick 0, no game is played."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from loop_cases import SIM, declared
import siege_cases as cases
from training.loop import engines, memory
from training.loop.study import Study, load_plan

FOLDER = Path(__file__).resolve().parents[1]/'experiments/learning'
NEW = json.loads((FOLDER/'siege-hold-v2.json').read_bytes())['engine']
course = cases.course_tool()


class IdentityTests(unittest.TestCase):
    def test_every_field_is_needed(self):
        for pin in (engines.ORIGINAL, NEW):
            self.assertEqual(engines.settings(pin), pin)
            for k in pin:
                for bad in ({n: v for n, v in pin.items() if n != k}, dict(pin, **{k: pin[k][:-1]}),
                            dict(pin, **{k: 'main'}), dict(pin, **{k: None})):
                    with self.assertRaisesRegex(ValueError, 'engine identity'):
                        engines.settings(bad)
        for bad in (None, {}, dict(NEW, branch='main')):
            with self.assertRaisesRegex(ValueError, 'engine identity'):
                engines.settings(bad)

    def test_no_later_kernel_is_allowed_without_a_name(self):
        self.assertNotIn(NEW['kernel'], engines.UNDECLARED)
        self.assertIn(engines.ORIGINAL['kernel'], engines.UNDECLARED)
        with patch.object(engines, 'kernel', return_value=NEW['kernel']), \
                self.assertRaisesRegex(ValueError, 'without an engine'):
            engines.admit(None)


@SIM
class RunningTests(unittest.TestCase):
    """The simulator on the path is the original, the new one, or an older undeclared one."""
    @classmethod
    def setUpClass(cls):
        cls.root = engines.package().parent
        cls.pin = {p['kernel']: p for p in (engines.ORIGINAL, NEW)}.get(engines.kernel())

    def test_a_pin_matches_only_what_is_loaded(self):
        for pin in (engines.ORIGINAL, NEW):
            if pin is self.pin:
                self.assertEqual(engines.running(pin), pin)
                for k in engines.LOADED:
                    with self.assertRaisesRegex(ValueError, f'differs in {k}$'):
                        engines.running(dict(pin, **{k: '0'*64}))
            else:
                with self.assertRaisesRegex(ValueError, 'differs in kernel'):
                    engines.running(pin)

    def test_the_clone_itself_is_checked(self):
        if self.pin is None or not (self.root/'.git').is_dir():
            self.skipTest('needs a plain clone of one named engine')
        self.assertEqual(engines.checkout(self.root, self.pin), self.root)
        other = NEW if self.pin is engines.ORIGINAL else engines.ORIGINAL
        for wrong in (other, dict(self.pin, tree='0'*40)):
            with self.assertRaisesRegex(ValueError, 'verifier_revision_mismatch'):
                engines.checkout(self.root, wrong)

    def test_studies_stay_on_their_own_engine(self):
        from sim.rules import Rules
        sources = dict(rules=Rules.load().export(), book=course.book(course.load()))
        old, new = (load_plan(FOLDER/f'siege-hold-{v}.json') for v in ('v1', 'v2'))
        if self.pin is NEW:
            for plan in (old, load_plan(FOLDER/'siege-push-v1.json'), load_plan()):
                with self.assertRaisesRegex(ValueError, 'without an engine'):
                    Study(plan, **sources)
            if not (self.root/'.git').is_dir():
                self.skipTest('needs a plain clone')
            study = Study(new, **sources)
            self.assertEqual((study.describe()['simulator'], study.frozen['plan']['engine']), (NEW, NEW))
            self.assertNotEqual(study.id, Study(declared(old, sources['book']), **sources).id)
            # Without its profile the plan would quietly use the ordinary opening.
            for wrong in ({}, dict(sources, book=None)):
                with self.assertRaisesRegex(ValueError, 'opening book'):
                    Study(new, **wrong)
            with self.assertRaisesRegex(ValueError, 'study contract'):
                Study({k: v for k, v in new.items() if k != 'profile'}, **sources)
        else:
            self.assertIsNone(Study(old, **sources).describe()['simulator'])
            with self.assertRaisesRegex(ValueError, 'needs AOE2_sim a4d23fc2'):
                Study(new, **sources)

    def test_controller_memory_covers_the_new_state(self):
        run, _ = cases.start('old')
        governor = run.agents[1][0]
        before = memory.controller(governor)
        self.assertEqual(hasattr(governor, 'carriers'), self.pin is NEW)
        if self.pin is NEW:
            governor.carriers = frozenset({7})
            self.assertNotEqual(memory.controller(governor), before)


if __name__ == '__main__':
    unittest.main()
