"""Step-for-step trajectory checks, usable on CPU and on the assigned Colab GPU."""
import argparse
import numpy as np
import torch

from training.campaign import Campaign, STEPS, SLOT, TEST, TRAIN, WAIT
from training.campaign_tensor import TensorCampaign
from training.production import encode, facts
from training.train_campaign import observe, sample


def verify(device='cpu', batch=24):
    rng = np.random.default_rng(12413)
    layouts = [(1, 2), (1, 2, 2), (1, 2, 1, 2), (1, 2, 3), (1, 2, 3, 2, 4), (None,)*8]
    checks = 0
    for layout in layouts:
        cpu = Campaign(batch, 121, TRAIN+TEST, teams=layout)
        model = TensorCampaign(cpu, device)
        for t in range(STEPS):
            def same(x, y, name):
                np.testing.assert_allclose(x, y.cpu().numpy(), rtol=0, atol=1e-8,
                                           err_msg=f'{layout}, turn {t}: {name}')
            _, prior, legal = observe(cpu, remembered=True)
            np.testing.assert_allclose(prior, model.baseline().cpu().numpy(), rtol=0, atol=1e-6)
            same(encode(facts(cpu)), model.features(), 'production features')
            same(legal, model.legal(), 'legal')
            same(cpu.enemy, model.enemy(), 'targets')
            move, _ = sample(prior if t % 2 else prior*0, legal, rng)
            reward = cpu.step(move)
            same(reward, model.step(torch.tensor(move, device=device, dtype=torch.long)), 'reward')
            for key in ('stock', 'tech', 'hp', 'score', 'contacts', 'losses', 'efficiency',
                        'investment', 'trained', 'researches', 'last_seen'):
                same(getattr(cpu, key), getattr(model, key), key)
            lanes = np.where(np.abs(cpu.job[:, SLOT]) == np.arange(1, WAIT+1),
                             cpu.eta[:, SLOT], 0)
            same(lanes, model.eta, 'queue time')
            checks += cpu.size
    print('TENSOR PARITY', device, checks, 'seat-steps', flush=True)
    return checks


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    torch.set_num_threads(1)
    verify(p.parse_args().device)
