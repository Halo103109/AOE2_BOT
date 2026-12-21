"""Exercise the generated AB-NetE PER without the private base script."""
from collections import defaultdict
import json
import re
import unittest

from tests.test_net_link import execute, parse, MODEL
from tests.test_net_shadow import AUX, answer, PRODUCTION
from tools import net_link, net_lure, net_fire_per as f, net_fire_vector as ref
from tools import net_per as p, net_range as r, net_shadow as s, learned_priority as q

GROUP, SCAN, CHECK, TIMER = map(parse, f.sections())


def goals(case):
    unit = ref.UNITS[net_lure.TROOPS.index(case['unit'])]
    fort = ref.FORTS[net_lure.DEFENSES.index(case['fort'])]
    return defaultdict(int, {f.HEALTH: 1, 344: case['n'], 15890: case['n'], 345: unit,
                             346: unit, 15901: 952 if fort == 79 else fort, 15942: fort,
                             15938: ref.REACH[fort], 15940: int(case['occupied']),
                             405: case['army'] + case['workers'], 407: case['army']})


def respond(name, g):
    if name == '"abFire"':
        g[f.xs.ACK] = 2
        g.update(zip(f.xs.SCORES, f.net_emit.score(AUX, [g[i] for i in f.xs.INPUTS])))


class Fire(unittest.TestCase):
    def test_domain(self):
        seen = set()
        for cases in net_lure.design().values():
            for case in cases:
                g = goals(case)
                self.assertEqual(execute(GROUP, g, fire=respond), '1893')
                d = g[15938] + 50 * case['band'] - 250
                self.assertEqual(execute(SCAN, g, fire=respond, distance=d, nearest=True), '2427')
                self.assertEqual([g[i] for i in f.xs.INPUTS], net_lure.vector(case))
                self.assertEqual((g[f.SCORED], g[f.HAVE], g[f.KIND]), (1, 1, 1))
                seen.add(tuple(net_lure.vector(case)))
        self.assertEqual(len(seen), 3648)

    def test_no_command_or_mutation_of_original_goals(self):
        for block, dest in zip(f.sections(), (1893, 2427, 2466, 2477), strict=True):
            for checks, actions in parse(block):
                for expr in actions:
                    text = expr.strip()
                    if text.startswith('(up-modify-goal '):
                        self.assertIn(int(text.split()[1]), range(12200, 12235))
                    else:
                        self.assertIn(text, (f.jump(dest), f.CALL, f.write(1)[-1],
                                             f'(up-get-point-distance vec223 vec2Tmp446 {f.DISTANCE})'))
        self.assertEqual(len(f.TRACE), 38)
        self.assertEqual(len(re.findall(r'xsWriteInt\(', f.logger())), 40)
        for code in (b'12200', b'12216', b'12234', b'12250'):
            with self.assertRaisesRegex(ValueError, 'collision'):
                f.verify(code)

    def test_skips_failure_and_one_timer(self):
        case = net_lure.design()['train', 0][0]
        for key, value in ((344, 0), (344, 9), (346, 7), (374, 2), (15901, 33), (15940, 2),
                           (405, 100), (407, 5), (363, -1), (15890, 0), (15938, 601)):
            g = goals(case)
            g[key] = value
            execute(GROUP, g, fire=respond)
            execute(SCAN, g, fire=respond, distance=600, nearest=True)
            self.assertEqual(g[f.SCORED], 0, key)
        g = goals(case)
        execute(GROUP, g, fire=respond)
        execute(SCAN, g, fire=lambda *_: None, distance=600)
        self.assertEqual((g[f.SCORED], g[f.HEALTH], g[f.HAVE]), (0, -1, 0))
        g = goals(case)
        execute(GROUP, g, fire=respond)
        for d in (350, 374, 375, 1099, 1100):
            execute(SCAN, g, fire=respond, distance=d, nearest=True)
            self.assertEqual(g[f.xs.INPUTS[9]], (d - 325) // 50)
        for parts, dest in ((CHECK, '2466'), (TIMER, '2477'), (TIMER, '2477')):
            self.assertEqual(execute(parts, g, fire=respond), dest)
        self.assertEqual([g[i] for i in f.COUNTERS], [5, 5, 5, 1, 1])

    def test_unchanged_production_and_resource_bins(self):
        common = r.option()
        baseline = parse(p.decide(option=common))
        trial = parse(p.decide(option=common + f.capacity() + s.observe(floor_bins=True)))
        for available in ((), (4,), (7,), (4, 7)):
            flags = []
            for rules in (baseline, trial):
                g = defaultdict(int, {p.FIRST: -1, p.WIN: -1, p.BEST: -10000, p.NOW: 501,
                                      q.TYPE + q.TOP: 4, p.INPUTS[2]: 6, p.INPUTS[7]: 2,
                                      p.SCORES[3]: 10, s.HEALTH: 1})
                facts = dict(zip(s.FACTS, (19, 29, 44, *([0] * 9))))
                execute(rules, g, available=available, extra=answer, nearest=True, facts=facts,
                        food=80, wood=45)
                flags.append([g[i] for i in PRODUCTION])
            self.assertEqual(flags[0], flags[1])
            self.assertEqual([g[i] for i in s.a.INPUTS[6:9]], [1, 2, 2])
            window = {name: g[getattr(r, name.upper())]
                      for name in ('top_arch', 'both', 'funds', 'options', 'contact')}
            out = f.read_capacity([g[i] for i in range(12000, 12251)], window)
            self.assertEqual(out['sites'], int(len(available) == 2))

    def test_layout(self):
        receipt = json.loads(net_link.FIRE_LOCK.read_bytes())
        _, addrs = net_link.extension(MODEL, wide=True, shadow=AUX, fire=AUX)
        self.assertEqual(receipt['addresses'], addrs)
        self.assertEqual(receipt['inventory']['rules'], addrs[-1] + 1)
        self.assertLess(addrs[-1], 10000)
        self.assertEqual(receipt['fire_mode'], 'observe')
        for wide, shadow in ((False, AUX), (True, None)):
            with self.assertRaises(ValueError):
                net_link.extension(MODEL, wide=wide, shadow=shadow, fire=AUX)
