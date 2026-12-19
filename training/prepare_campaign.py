"""Refresh compact offline inputs using pinned local upstream tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'campaign-v2'
START = {'fast-castle-classic': 930, 'fast-castle-deer': 900,
         'maa-into-archer-old': 1320, 'market-castle-rush': 750}
STEP = 15
STEPS = 24
RESERVE = {'archer-rush-build-order': 960, 'mongol-scout-rush': 930, 'scout-build-order': 990}


def extract(bun, workbench, name, start):
    def cumulative(i):
        command = [bun, 'run', '--no-install', 'src/index.ts', '--game', 'data/aoe2-game.json',
                   '--build', f'data/aoe2-{name}.dsl', '--strict', '--at', str(start + STEP * i)]
        out = subprocess.check_output(command, cwd=workbench, encoding='utf8')
        line = next(s for s in out.splitlines() if s.startswith('gathered:'))
        amounts = dict(re.findall(r'(\w+): ([\d.]+)', line))
        return [round(float(amounts.get(key, 0))) for key in ('food', 'wood', 'gold')]

    with ThreadPoolExecutor(4) as pool:
        samples = list(pool.map(cumulative, range(STEPS + 1)))
    income = [[y - x for x, y in zip(a, b)] for a, b in zip(samples, samples[1:])]
    if min(map(min, income)) < 0:
        raise ValueError((name, income))
    print(name, list(map(sum, zip(*income))), flush=True)
    return {'start': start, 'income': income}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workbench', type=Path)
    p.add_argument('kernel', type=Path)
    p.add_argument('--bun', default='bun')
    p.add_argument('--reserve', action='store_true', help='only build the external income stress set')
    args = p.parse_args()
    if args.reserve:
        flows = {name: extract(args.bun, args.workbench, name, start)
                 for name, start in RESERVE.items()}
        dst = ROOT / 'experiments' / 'campaign-v3'
        dst.mkdir(exist_ok=True, parents=True)
        (dst / 'reserve.json').write_text(json.dumps(flows, indent=2)+'\n', encoding='utf8')
        return
    table = json.loads(subprocess.check_output([
        'node', Path(__file__).with_name('campaign_kernel.cjs'), args.kernel]))
    table.update(step=STEP, steps=STEPS, traces={
        name: extract(args.bun, args.workbench, name, start) for name, start in START.items()
    })
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / 'inputs.json').write_text(json.dumps(table, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
