"""Opt-in, single-threaded CPU acceptance on invented one-decision archives, no simulation."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from math import isfinite
import os
from types import SimpleNamespace
from unittest.mock import patch

from continuity import __main__ as original
from tests import test_continuity as toy
from tests.test_rolling import settled
from training.loop import archive, evaluation
from training.loop.protocol import digest, save, unseal
from training.open_data import sheet
from training.open_parallel import guard
from value_adapt import __main__ as cli, archive as portable, run


def headroom(root):
    """Point-in-time evidence on the actual fixture filesystem, not the checkout."""
    fs = os.statvfs(root)
    return dict(cpu_slots=guard.cpu_slots(), available_bytes=guard.memory(),
                disk_bytes=fs.f_bavail*fs.f_frsize, block_bytes=fs.f_frsize,
                inodes=fs.f_favail if fs.f_files else None)


def preflight(args):
    """Apply the unmodified production lock and start guard before any fixture fit."""
    try:
        with run.private(args):
            pass
    except guard.Paused as exc:
        raise AssertionError(f'fixture preflight PAUSED {exc.why} {headroom(args.store)}') from exc


class CPU(toy.ToyArchives):
    families = 8

    def setUp(self):
        # Change the two invented sheets only. Three batches (13,13,6) make
        # mistakes in shuffle or step accounting observable even on tiny input.
        load = sheet.load

        def small(path=sheet.DEFAULT):
            s = load(path)
            s['common']['learner'].update(width=8, batch=13)
            return s

        self.enterContext(patch.object(sheet, 'load', small))
        self.enterContext(patch.object(toy, 'toy_game', settled))
        super().setUp()
        self.store = self.root/'checkpoints'
        self.store.mkdir()
        preflight(SimpleNamespace(store=self.store, old=self.old, new=self.new,
                                  checkpoint=[self.root/'fixture-pre.json']))

    def invoke(self, module, args, status=0):
        with io.TextIOWrapper(io.BytesIO()) as out, redirect_stdout(out), redirect_stderr(io.StringIO()) as err:
            code = module.main(args)
            raw, diagnostic = out.buffer.getvalue(), err.getvalue()
        if code == 75 and not raw.strip():
            # The same exit code covers both deliberate epoch yields and resource stops.
            # Neither a PAUSED diagnostic nor total silence is evidence of a saved epoch.
            self.fail(f'no sealed INCOMPLETE progress (exit 75), stderr={diagnostic.strip() or "<empty>"} '
                      f'headroom={headroom(self.store)}')
        self.assertEqual(code, status, diagnostic)
        if status == 3:
            self.assertFalse(raw)
            self.assertIn('BLOCKED', diagnostic)
            return diagnostic
        self.assertTrue(raw.strip(), f'empty result (exit {code}), stderr={diagnostic}')
        result = unseal(json.loads(raw))
        if status == 75:
            self.assertEqual(result['status'], 'INCOMPLETE')
            self.assertGreater(result['new_updates'], 0)
        return result

    def test_restart_verify_compare(self):
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook
        from training.loop import learner
        torch.set_num_threads(1)

        def accepted(role):
            prefix = self.accepted(role)
            return ['--'+role, '8', digest(dict(prefix.origin, parents=prefix.records))]

        history = ['--device', 'cpu', '--old', str(self.old), *accepted('history')]
        pre = self.invoke(original, ['pretrain', 'value', *history])
        path = self.root/'fixture-pre.json'
        spec = [*history, '--checkpoint', str(path), save(path, pre), '--new', str(self.new),
                *accepted('target'), *accepted('evaluate'), *accepted('calibrate')]
        adapt = ['adapt', 'value', *spec, '--store', str(self.store)]
        steps, gradients = [], []

        def observe(opt, args, kwargs):
            steps.append(type(opt).__name__)
            if isinstance(opt, torch.optim.AdamW):
                grads = [p.grad for g in opt.param_groups for p in g['params'] if p.grad is not None]
                self.assertEqual({g.device.type for g in grads}, {'cpu'})
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
                gradients.append(max(float(g.abs().max()) for g in grads))

        with register_optimizer_step_post_hook(observe), \
                patch.object(learner, 'fit', wraps=learner.fit) as train, \
                patch.object(evaluation, 'calibrate', wraps=evaluation.calibrate) as calibrate:
            one = self.invoke(cli, [*adapt, '--max-epochs', '2'], 75)
            self.assertEqual((one['new_updates'], len(steps)), (6, 6))
            self.assertNotIn('paired', one)
            self.assertFalse((self.store/'cold').exists())
            # A different approved input must never reach an additional step.
            bad = list(adapt)
            bad[bad.index('--calibrate')+2] = digest('other-dev-or-calibration')
            self.assertIn('acceptance', self.invoke(cli, bad, 3))
            self.assertEqual(len(steps), 6)
            # The sampler and initializer must not depend on the process RNG.
            torch.rand(19)
            two = self.invoke(cli, [*adapt, '--max-epochs', '8'], 75)
            self.assertEqual((two['arms']['warm']['epoch'], two['arms']['cold']['epoch']), (8, 2))
            self.assertTrue(two['arms']['warm']['resumed'])
            self.assertEqual((two['new_updates'], len(steps)), (24, 30))
            self.assertFalse(calibrate.called)
            done = self.invoke(cli, adapt)
            self.assertEqual(done['status'], 'COMPLETE')
            self.assertTrue(done['arms']['warm']['reused'] and done['arms']['cold']['resumed'])
            self.assertEqual((done['new_updates'], len(gradients)), (18, 48))
            self.assertTrue(all(isfinite(g) and g > 0 for g in gradients))
            self.assertEqual(steps.count('LBFGS'), 1)
            self.assertEqual(calibrate.call_count, 2)
            self.assertTrue(all(c.args[1]['split'] == 'calibration' for c in calibrate.call_args_list))
            again = self.invoke(cli, adapt)
            self.assertEqual((again['new_updates'], again['archive']), (0, done['archive']))
            self.assertEqual(train.call_count, 4)
            self.assertEqual(len(steps), 49)

            bundle = self.store/done['file']
            verify = ['verify', str(bundle), done['archive']]
            with patch('continuity.source.Prefix.__init__', side_effect=AssertionError('offline only')):
                self.assertIn('digest mismatch', self.invoke(cli, ['verify', str(bundle), digest('wrong')], 3))
                checked = self.invoke(cli, verify)
                restored = self.invoke(cli, [*verify, '--emit-report'])
            self.assertEqual(checked['paired'], done['paired'])
            self.assertEqual(checked['report'], digest(restored))
            self.assertFalse(checked['formal_admission'] or checked['source_rechecked'])
            self.assertEqual(len(steps), 49)

        # Compare against the unchanged, uninterrupted entry point, including
        # each complete raw checkpoint (parameters, optimizer and curve).
        control = {}
        fit = learner.fit

        def capture(*args, **kwargs):
            state = fit(*args, **kwargs)
            control['warm' if kwargs.get('initial') is not None else 'cold'] = state
            return state

        with patch.object(learner, 'fit', capture):
            reference = self.invoke(original, ['adapt', 'value', *spec])
        self.assertEqual(digest(reference), digest(restored))
        doc = archive.read(bundle, done['archive'])
        for arm, state in control.items():
            from_disk = archive.read(self.store/arm/'checkpoint.json.gz')['state']
            self.assertTrue(from_disk['optimizer'] == state['optimizer'] and state['optimizer'])
            self.assertTrue(from_disk['model'] == state['model'])
            self.assertEqual(digest(from_disk), digest(state))
            self.assertEqual(digest(doc['states'][arm]), digest(state))
        existing = self.root/'adapt.json'
        with patch.object(learner, 'fit', side_effect=AssertionError('no fitting')), \
                patch.object(evaluation, 'baselines', side_effect=AssertionError('no baseline')):
            report = self.invoke(cli, ['compare', *spec, '--report', str(existing), save(existing, reference)])
            self.assertEqual(report['paired'], done['paired'])
        changed = deepcopy(doc)
        changed['rows'][0]['weight'] *= 2
        with self.assertRaises(ValueError):
            portable.validate(changed)
        changed = deepcopy(doc)
        changed['scores']['warm']['calibration']['set'] = doc['binding']['dev']
        with self.assertRaisesRegex(ValueError, 'wrong calibration'):
            portable.validate(changed)
        changed = deepcopy(doc)
        changed['states']['cold']['optimizer'][0]['step'] += 1
        with self.assertRaisesRegex(ValueError, 'AdamW'):
            portable.validate(changed)
        print(json.dumps(dict(fixture='invented-public-cpu', torch=str(torch.__version__), device='cpu',
                              formal_admission=False, budget=pre['checkpoint']['plan']['settings'],
                              adamw=len(gradients), lbfgs=steps.count('LBFGS'), reused=again['new_updates'],
                              checkpoint={arm: digest(s) for arm, s in control.items()},
                              report=digest(reference), archive=done['archive'], paired=done['paired'])))
