"""Offline, rule-by-rule equivalence of the 162 PER scoring rules and their XS migration.
Assumes stable facts and synchronous Goal I/O. Uses the tracked model exports
and generators, without private packages, the game or the simulator."""
import random
from unittest import TestCase

from tools import learned_priority, learned_scores, learned_vm, xs_collect, xs_eval, xs_scores

MODE, RECEIPT, UNUSED = learned_scores.MODE_GOAL, xs_collect.RECEIPT_GOAL, -2**30
M, R, SLOTS = str(MODE), str(RECEIPT), tuple(learned_scores.SLOTS.values())
READY, SIGN = ['goal', R, '1'], {'c:+': 1, 'c:-': -1}


def need(ok, why):
    if not ok:
        raise AssertionError(why)


def rules(text):
    """Only the two named calls may have quoted arguments."""
    out = []
    for call in (xs_collect.RESET_CALL, xs_collect.SCORE_CALL):
        text = text.replace(f'(xs-script-call "{call}")', f'(xs-script-call {call})')
    for form in learned_vm._parse(learned_vm._tokens(text)):
        need(form[0] == 'defrule' and form.count('=>') == 1, form)
        out.append((form[1:form.index('=>')], form[form.index('=>') + 1:]))
    return out


def old_spec(text):
    """{mode: (biases in slot order, [(predicate trees, ((slot, delta), ...)), ...])}."""
    spec = {}
    for (gate, *conds), acts in rules(text):
        need(len(gate) == 3 and gate[:2] == ['goal', M], gate)
        if acts[0][0] == 'set-goal':
            need(not conds and int(gate[2]) not in spec, gate)
            need(all(len(a) == 3 and a[0] == 'set-goal' for a in acts), acts)
            need(tuple(int(a[1]) for a in acts) == SLOTS, acts)
            spec[int(gate[2])] = (tuple(int(a[2]) for a in acts), [])
        else:
            need(all(a[0] == 'up-modify-goal' and int(a[1]) in SLOTS for a in acts), acts)
            spec[int(gate[2])][1].append((conds, tuple((int(g), SIGN[o] * int(v)) for _, g, o, v in acts)))
    return spec


def mode_spec(body, trees):
    """Replay one XS mode: declarations, sentinel fix-ups, flag blocks in order, then outputs."""
    env, out, rows = {}, {}, []
    for stmt in body:
        kind = stmt[0]
        need(kind in ('decl', 'add', 'if', 'set'), stmt)
        need((not out or kind == 'set') and (kind in ('if', 'set') or not rows), stmt)
        if kind == 'decl':  # the XS parser already rejects redeclaration
            env[stmt[1]] = stmt[2]
        elif kind == 'add':
            env[stmt[1]] += stmt[2]
            need(xs_eval.INT_MIN <= env[stmt[1]] <= xs_eval.INT_MAX, stmt)
        elif kind == 'if':
            need(stmt[1] in trees and stmt[2] == 1 and all(s[0] == 'add' for s in stmt[3]), stmt)
            rows.append((stmt[1], stmt[3]))
        else:
            need(stmt[2] in env and stmt[2] not in out, stmt)
            out[stmt[2]] = stmt[1]
    need(tuple(out.values()) == SLOTS and set(out) == set(env), out)
    return tuple(env[v] for v in out), [(trees[g], tuple((out[v], d) for _, v, d in b)) for g, b in rows]


def new_spec(collect, source):
    reset, *feats, score, guard = rules(collect)
    need(reset == ([['true']], [['set-goal', R, '0'], ['xs-script-call', xs_collect.RESET_CALL]]), reset)
    need(score == ([READY], [['xs-script-call', xs_collect.SCORE_CALL]]), score)
    need(guard == ([['not', ['goal', R, '2']]], [['set-goal', M, '0']]), guard)
    trees = {}
    for (gate, *conds), acts in feats:
        need(gate == READY and conds and len(acts) == 1, gate)
        need(len(acts[0]) == 3 and acts[0][::2] == ['set-goal', '1'], acts)
        goal = int(acts[0][1])
        need(goal not in trees and goal not in (MODE, RECEIPT, *SLOTS), goal)
        trees[goal] = conds
    funcs = xs_eval._Parser(source).program()
    need(funcs[xs_collect.RESET_CALL] == (*(('set', g, None, 0) for g in trees), ('set', RECEIPT, None, 1)),
         'reset must clear every flag, then arm the receipt')
    (top,) = funcs[xs_collect.SCORE_CALL]
    need(top[:3] == ('if', RECEIPT, 1), top)
    spec = {}
    for kind, goal, mode, body in top[3]:
        need((kind, goal) == ('if', MODE) and mode not in spec and len(body) == 2, top)
        need(body[0][0] == 'call' and body[1] == ('set', RECEIPT, None, 2), body)
        spec[mode] = mode_spec(funcs[body[0][1]], trees)
    return spec


class Terms(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = learned_priority.resolve_tech(learned_scores.render())
        cls.collect, cls.source, cls.spec = xs_collect.render(), xs_scores.render(), old_spec(cls.old)

    def test_all_162_rules_match_per_condition(self):
        self.assertEqual(len(rules(self.old)), 162)
        self.assertEqual(set(self.spec), set(learned_scores.MODES.values()))
        self.assertEqual(sum(1 + len(rows) for _, rows in self.spec.values()), 162)
        self.assertEqual(new_spec(self.collect, self.source), self.spec)

    def test_binary_inputs_cannot_overflow_and_sentinel_is_exact(self):
        for bias, rows in self.spec.values():
            for b, slot in zip(bias, SLOTS):
                deltas = [d for _, ups in rows for s, d in ups if s == slot]
                low, high = b + sum(min(d, 0) for d in deltas), b + sum(max(d, 0) for d in deltas)
                self.assertTrue(xs_eval.INT_MIN <= low <= high <= xs_eval.INT_MAX, slot)
                self.assertTrue(b == UNUSED and not deltas or low > UNUSED, slot)
        self.assertEqual([self.spec[mode][0].count(UNUSED) for mode in (1, 2, 3)], [3, 3, 0])

    def test_random_facts_and_stale_flags_give_identical_scores(self):
        feats = '\n'.join(learned_vm._text(['defrule', *f, '=>', *a]) for f, a in rules(self.collect)[1:-2])
        program, keys = xs_eval.Program(self.source), sorted(learned_vm._program(self.old)[1])
        rng, stale = random.Random(13), range(xs_collect.FEATURE_BASE, xs_collect.FEATURE_BASE + 74)
        for trial in range(300):
            facts = {k: rng.random() < 0.5 for k in keys}
            state = {MODE: trial % 3 + 1, RECEIPT: 0, **{g: rng.choice((0, 1, 2)) for g in stale}}
            before = learned_vm.run(self.old, state, facts)
            state = program.run(xs_collect.RESET_CALL, state)
            state = program.run(xs_collect.SCORE_CALL, learned_vm.run(feats, state, facts))
            self.assertEqual(state[RECEIPT], 2)
            self.assertEqual([state[s] for s in SLOTS], [before[s] for s in SLOTS])

    def test_mismatches_are_detected(self):
        with self.assertRaises(AssertionError):
            old_spec(self.old + self.old)
        a, b = '(food-amount >= 60)', '(food-amount >= 100)'
        bad = self.source.replace('s0 = s0 + 221;', 's0 = s0 + 222;')  # one weight
        swap = self.collect.replace(a, '@').replace(b, a).replace('@', b)  # two predicate trees
        for collect, source in [(swap, self.source), (self.collect, bad)]:
            self.assertNotEqual((collect, source), (self.collect, self.source))
            self.assertNotEqual(new_spec(collect, source), self.spec)
        with self.assertRaises(AssertionError):
            new_spec(self.collect, self.source.replace('12010, s0', '12010, s1', 1))

    def test_independent_arithmetic_receipt(self):
        """Recompute the native arithmetic test's entire ordered PPO score stream."""
        from hashlib import sha256
        from itertools import chain
        import json

        from tools import learned_probe as probe, xs_cases, xs_link, xs_study

        evidence = json.loads(xs_link.LOCK.with_name("ab-xs-crosschecks-062.json").read_bytes())
        compiled = evidence["compiled"]
        symbolic = evidence["symbolic"]
        scripts = evidence["static_check"]["passed_sha256"]
        candidate = json.loads(xs_link.LOCK.read_bytes())
        self.assertEqual(symbolic["candidate_sha256"], candidate["zip_sha256"])
        self.assertEqual(symbolic["control_sha256"], candidate["source_zip"])
        self.assertEqual(scripts[xs_link.NAME], candidate["xs_sha256"])
        nets = json.loads(xs_study.CHECKS.read_bytes())["networks"]
        for topic, net in nets.items():
            self.assertEqual(scripts[topic], net["xs_sha256"])
            self.assertEqual(compiled["actions"][topic],
                             sum(panel["rows"] for panel in net["splits"].values()))
        scenes = chain((s for s, _ in probe.scenes()), (s for _, s, _ in xs_cases.cases()))
        digest, count = sha256(), 0
        for scene in scenes:
            model = probe.actor(probe.LAYOUTS[scene.others])
            raw = probe.game_facts(scene)[1]
            observed = {field: raw[field] for field in (f.split(">=")[0] for f in model.features[1:])}
            actual = dict(zip(model.actions, model.scores(observed), strict=True))
            line = " ".join(str(actual.get(name, UNUSED)) for name in learned_scores.SLOTS)
            digest.update((line + "\n").encode("ascii"))
            count += 1
        self.assertEqual(compiled["production"], dict(rows=count, scores=count * len(SLOTS),
                                                     score_stream=digest.hexdigest()))
