"""Make a reproducible, one-GPU Colab notebook without a holdout payload."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from tools import net_fork_data as source
from tools.net_rank_job import pack
from tools.net_retreat_data import snapshot
from training.net_fork_panel import compact, unpack, checksum

ROOT = Path(__file__).resolve().parents[1]/'training'
STUDY = 'ab-net-075-v1'
SPLITS = ('train', 'valid')


def code():
    common = (ROOT/'net_choice_fit.py').read_text('utf8')
    shared = ('environment', 'quantize', 'predict_torch')
    pieces = {n.name: ast.get_source_segment(common, n) for n in ast.parse(common).body
              if isinstance(n, ast.FunctionDef) and n.name in shared}
    return '\n\n'.join([(ROOT/'net_fork_panel.py').read_text('utf8'),
                          *(pieces[k] for k in shared), (ROOT/'net_fork_fit.py').read_text('utf8')])


def panels(folder):
    return {s: unpack((folder/(s+'.bin')).read_bytes(), s) for s in SPLITS}


def program(folder):
    payloads = {s: (folder/(s+'.bin')).read_bytes() for s in SPLITS}
    digest = checksum({s: unpack(blob, s) for s, blob in payloads.items()})
    frames = {s: pack(blob) for s, blob in payloads.items()}
    init = f"""import base64, zlib
job = '@JOB@'
encoded = {frames!r}
data = {{k: unpack(zlib.decompress(base64.b64decode(v, validate=True)), k)
        for k, v in encoded.items()}}
if checksum(data) != '{digest}':
    raise ValueError('unexpected inputs')
env = environment()
env['free_bytes'], env['total_bytes'] = torch.cuda.mem_get_info()
folder = Path('ab-net-075') / job[:16]
folder.mkdir(exist_ok=True, parents=True)
print(job, env, {{k: (len(v['x']), v['groups']) for k, v in data.items()}})
"""
    cells = [code(), init, "smoke = trial_smoke(data, folder, job)\n",
             "if not smoke['resume_exact'] or smoke['job'] != job: raise ValueError('smoke failed')\n"
             "ck = fit(data, folder, job, resume=(folder/'checkpoint.pt').is_file())\n",
             "report = finish(ck, data, folder, job, env)\n"]
    job = sha256(('ab-net-075-v1\0'+source.PLAN+'\0'+'\0'.join(cells)).encode()).hexdigest()
    cells[1] = init.replace('@JOB@', job)
    return job, cells


def notebook(folder):
    job, cells = program(folder)
    intro = ('# AB-Net 0.7.5 · 一笔换兵的配对收益\n'
             '一张 GPU 并行比较四个目标和三个初始化。两个动作都由模拟器执行，'
             '输入只有行动前的观测。只含训练与验证数据。先验证断点一致性，再跑 800 步。'
             '输出供本机独立测试，训练期间不改变游戏权限。\n')
    items = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for src in cells:
        compile(src, 'net_075.ipynb', 'exec')
        items.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                          source=src.splitlines(keepends=True)))
    return job, dict(nbformat=4, nbformat_minor=0, cells=items,
                     metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                               'kernelspec': dict(name='python3', display_name='Python 3')})


def prepare(plan):
    rows, meta = source.read(plan)
    folder = plan.parent.parent/'training'/STUDY
    folder.mkdir(exist_ok=True, parents=True)
    for split in SPLITS:
        data = compact([r for r in rows if r['split'] == split], split)
        unpack(data, split)
        snapshot(folder/(split+'.bin'), data)
    job, nb = notebook(folder)
    snapshot(folder/'net_075.ipynb', (json.dumps(nb, ensure_ascii=False, indent=1)+'\n').encode())
    manifest = dict(schema='ab.fork.inputs.v1', job=job, sources=meta, digest=checksum(panels(folder)))
    snapshot(folder/'sources.json', (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode())
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan', type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.plan), indent=2))
