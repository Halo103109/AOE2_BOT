"""Pack the two-stage, three-reward, one-GPU job. There is no evaluation payload."""
import argparse
import ast
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

from tools import net_reward_data as source
from tools.net_retreat_data import snapshot
from training import net_reward_panel as panel

ROOT = Path(__file__).resolve().parents[1]/'training'
STUDY = 'ab-net-076-v1'
SPLITS = ('train', 'valid')


def code():
    common = (ROOT/'net_choice_fit.py').read_text('utf8')
    device = next(n for n in ast.parse(common).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'environment')
    return '\n\n'.join([(ROOT/'net_reward_panel.py').read_text('utf8'),
                          ast.get_source_segment(common, device),
                          (ROOT/'net_reward_fit.py').read_text('utf8')])


def program(payloads):
    if set(payloads) != set(SPLITS):
        raise ValueError('wrong partitions')
    frames = {k: b64encode(payloads[k]).decode('ascii') for k in SPLITS}
    digests = {k: sha256(payloads[k]).hexdigest() for k in SPLITS}
    init = f"""import base64
job = '@JOB@'
encoded = {frames!r}
blobs = {{k: base64.b64decode(v, validate=True) for k,v in encoded.items()}}
if {{k: sha256(v).hexdigest() for k,v in blobs.items()}} != {digests!r}:
    raise ValueError('unexpected training data')
data = {{k: unpack_rows(v, k) for k,v in blobs.items()}}
env = environment()
env['free_bytes'], env['total_bytes'] = torch.cuda.mem_get_info()
folder = Path('ab-net-076') / job[:16]
folder.mkdir(exist_ok=True, parents=True)
print(job, env, {{k: (len(v['x']), int(v['first_mask'].sum())) for k,v in data.items()}})
"""
    cells = [code(), init, "smoke = check_resume(data, folder, job)\n",
             "if not (smoke['resume_exact'] and smoke['backup_exact'] and smoke['job'] == job):\n"
             "    raise ValueError('smoke failed')\n"
             "ck = fit(data, folder, job, resume=(folder/'checkpoint.pt').is_file())\n",
             "report = finish(ck, data, folder, job, env)\n"]
    job = sha256(('ab-net-076-v1\0'+source.PLANS[False]+'\0'+'\0'.join(cells)).encode()).hexdigest()
    cells[1] = init.replace('@JOB@', job)
    return job, cells


def notebook(payloads):
    job, cells = program(payloads)
    intro = ('# AB-Net 0.7.6 · 攻守与生产的两步离线强化学习\n'
             '三套奖励各用三个初始化，同一张 GPU 并行。先验证跨阶段的断点一致性。'
             '再对第 36 秒和开局的选择分别拟合 400 步。只含训练和验证分区。'
             '导出后由本机复算并冻结每组的选择。没有游戏下令权限。\n')
    items = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for src in cells:
        compile(src, 'net_076.ipynb', 'exec')
        items.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                          source=src.splitlines(keepends=True)))
    return job, dict(nbformat=4, nbformat_minor=0, cells=items,
                     metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                               'kernelspec': dict(name='python3', display_name='Python 3')})


def inputs(rows, meta):
    if panel.METHODS != source.METHODS or len(source.arena.FEATURES) != panel.N_INPUT:
        raise ValueError('schema mismatch')
    entries, digest = {}, {}
    for split in SPLITS:
        block = [r for r in rows if r[0]['split'] == split]
        raw = panel.pack_rows(block, split)
        panel.unpack_rows(raw, split)
        entries[split+'.bin'] = raw
        digest[split] = dict(openings=len(block), sha256=sha256(raw).hexdigest())
    if len(rows) != sum(d['openings'] for d in digest.values()):
        raise ValueError('unexpected data partition')
    job, nb = notebook({k: entries[k+'.bin'] for k in SPLITS})
    entries['net_076.ipynb'] = (json.dumps(nb, ensure_ascii=False, indent=1)+'\n').encode()
    manifest = dict(schema='ab.reward.inputs.v1', job=job, sources=meta, digest=digest)
    entries['sources.json'] = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode()
    return manifest, entries


def prepare(plan):
    manifest, files = inputs(*source.read(plan, SPLITS))
    folder = plan.parent.parent/'training'/STUDY
    folder.mkdir(exist_ok=True, parents=True)
    for name, raw in files.items():
        snapshot(folder/name, raw)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    print(json.dumps(prepare(parser.parse_args().plan), indent=2))
