"""Opt-in A100 check on the public Q fixture. A missing accelerator is a failure."""
import json

from tests.qprefix_cpu import DeviceFit


class CUDA(DeviceFit):
    def test_fit(self):
        import torch

        self.assertTrue(torch.cuda.is_available(), 'CUDA requested but unavailable')
        # Same accepted examples, isolated checkpoints. Observe the native learner
        # before later steps can amplify rounding differences between backends.
        cpu_order, cpu = self.exercise('cpu')
        self.dest = self.root/'cuda'
        self.dest.mkdir()
        gpu_order, gpu = self.exercise('cuda')
        self.assertEqual(cpu_order, gpu_order)
        errors = {}
        for name in ('initial', 'q', 'q_logits', 'gradient'):
            with self.subTest(tensor=name):
                torch.testing.assert_close(gpu[name], cpu[name], rtol=1.e-3, atol=2.e-5)
                errors[name] = (gpu[name]-cpu[name]).abs().max().item()
        # AdamW can magnify tiny differences near zero. Compare the whole
        # nonzero update relative to the CPU step, not to the weight magnitude.
        relative = ((gpu['delta']-cpu['delta']).norm()/cpu['delta'].norm()).item()
        self.assertLessEqual(relative, .01)
        print(json.dumps(dict(fixture='public-toy-q', formal_admission=False, torch=str(torch.__version__),
                              cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                              max_abs=errors, update_relative_l2=relative), allow_nan=False))
