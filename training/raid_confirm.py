"""Colab, one GPU. Refit raid-v1 on separated random streams and export safe NumPy weights."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

SEEDS = (47000, 48000, 49000, 50000, 51000)
STEPS = 3000
BATCH = 8192


def run(root, mixed=False):
    import numpy as np
    import torch
    if __package__:
        from . import raid_gpu as raid
    else:
        import raid_gpu as raid

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for index, seed in enumerate(SEEDS, 1):
        print('REPLICA', index, 'of', len(SEEDS), 'seed', seed, flush=True)
        dst = root / str(seed)
        config = dict(seed=seed, batch=BATCH, interval=200, mixed=mixed)
        if not (dst / 'status.json').exists():
            pilot = raid.train(dst, steps=200, **config)
            if pilot['step'] != 200 or not pilot['checkpoint_verified']:
                raise RuntimeError('pilot failed')
        saved = torch.load(dst / 'last.pt', weights_only=True, map_location='cpu')
        version = raid.MIXED if mixed else raid.VERSION
        if (any(saved['config'][k] != config[k] for k in ('batch', 'seed'))
                or saved['config']['version'] != version):
            raise RuntimeError('mismatched checkpoint')
        if saved['step'] < STEPS:
            raid.train(dst, steps=STEPS, resume=True, **config)
        report = json.loads((dst / 'status.json').read_text())
        if (report.get('phase') != 'completed' or report.get('step') != STEPS
                or not report.get('checkpoint_verified')):
            raise RuntimeError('unverified run')
        best = torch.load(dst / 'best.pt', map_location='cpu', weights_only=True)
        model = raid.RaidQ().eval()
        model.load_state_dict(best['model'])
        if best['step'] != report['best_step'] or best['config'] != report['config']:
            raise RuntimeError('model does not match report')
        with torch.no_grad():
            probe = raid.sample(512, torch.Generator().manual_seed(seed+20))
            weights = {k: v.numpy() for k, v in model.state_dict().items()}
            np.savez_compressed(dst / 'weights.npz', **weights, probe=probe.numpy(),
                                expected=model(probe).numpy())
        print('VERIFIED', seed, report['best_step'], flush=True)

    bundle = root.with_suffix('.zip')
    with ZipFile(bundle, 'w', ZIP_DEFLATED) as archive:
        for seed in SEEDS:
            for name in ('best.pt', 'last.pt', 'metrics.jsonl', 'status.json', 'weights.npz'):
                filename = Path(str(seed)) / name
                archive.write(root / filename, filename.as_posix())
    print('READY', bundle, bundle.stat().st_size, hashlib.sha256(bundle.read_bytes()).hexdigest())


if __name__ == '__main__':
    run('raid-confirm')
