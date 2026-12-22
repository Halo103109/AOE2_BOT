"""Forward, gradients and interchange only. No optimizer step or sampled match."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

from training.loop.predict import Frozen, N, STATE
from training.loop.protocol import digest


@unittest.skipUnless(find_spec('torch'), 'install torch to test the offline learner')
class HeadTests(unittest.TestCase):
    def setUp(self):
        import torch
        from training.loop.networks import Networks
        self.torch = torch
        self.net = Networks(8, seed=35)
        self.mask = [i in (0, 3, 12) for i in range(N)]
        self.x = [i/STATE for i in range(STATE)]
        self.weights = self.net.export('fixture')
        self.frozen = Frozen(self.weights)

    def test_deterministic_roundtrip_and_portable_scorer(self):
        torch = self.torch
        copy = type(self.net).restore(self.weights)
        self.assertEqual(copy.export('fixture'), self.weights)
        out = copy(torch.tensor([self.x]), torch.tensor([self.mask]))
        ref = self.frozen.infer(self.x, self.mask)
        self.assertEqual(self.frozen.sha256, digest(self.weights))
        self.assertAlmostEqual(ref['critic'], out['critic'].item(), places=6)
        for p, name in [('pi', 'logits'), ('v', 'reference')]:
            self.assertAlmostEqual(sum(ref[p]), 1)
            for a, b in zip(ref[p], out[name].softmax(-1)[0].tolist(), strict=True):
                self.assertAlmostEqual(a, b, places=6)
        for i, q in enumerate(out['q'][0].tolist()):
            if self.mask[i]:
                self.assertAlmostEqual(q, ref['q'][i], places=6)
            else:
                self.assertIsNone(ref['q'][i])
                self.assertEqual(ref['pi'][i], 0)

    def test_objectives_leave_unrelated_heads_without_gradients(self):
        row = dict(x=self.x, mask=self.mask, expert=3, action=12, target='unresolved',
                   probability=.2, score=.5, advantage=-1., **{'return': 1.})
        for task, which in [('clone', 'actor'), ('value', 'reference'),
                            ('q', 'intervention'), ('ppo', 'actor')]:
            self.net.zero_grad(set_to_none=True)
            self.net.objective(task, [row]).backward()
            for name, p in self.net.named_parameters():
                if name.startswith(which+'.'):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(self.torch.isfinite(p.grad).all())
                else:
                    self.assertIsNone(p.grad)
        self.assertEqual(self.net.export('fixture'), self.weights)
        with self.assertRaisesRegex(ValueError, 'illegal label'):
            self.net.objective('q', [dict(row, action=2)])
        with self.assertRaisesRegex(ValueError, 'probability'):
            self.net.objective('ppo', [dict(row, probability=0.)])

    def test_reject_invalid_network_and_action_masks(self):
        bad = deepcopy(self.weights)
        bad['tensors']['actor.0.weight'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            Frozen(bad)
        with self.assertRaises(ValueError):
            Frozen(dict(self.weights, actions='stale'))
        with self.assertRaises(ValueError):
            self.frozen.infer(self.x, [False]*N)
        with self.assertRaises(ValueError):
            self.frozen.infer(self.x[:-1], self.mask)


if __name__ == '__main__':
    unittest.main()
