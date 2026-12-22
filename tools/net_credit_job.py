"""Re-fit the purchase decision with full simulated follow-up returns. No holdout."""
import argparse
import ast
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools import net_reward_freeze as parent, net_reward_job as original
from tools.net_retreat_data import snapshot
from tools.net_reward_data import require
from training import net_credit_panel as panel, net_reward_panel as previous

STUDY = 'ab-net-077-v1'
SOURCE = 'c6c373fde76feaae646ec6abb1695f5812decc5721100a5a9d6c8ce42562f079'
ROOT = original.ROOT
SPLITS = original.SPLITS


def extract(file, names):
    raw = (ROOT/file).read_text('utf8')
    parts = {n.name:ast.get_source_segment(raw,n) for n in ast.parse(raw).body
             if isinstance(n,ast.FunctionDef)}
    return '\n\n'.join(parts[n] for n in names)


def program(blobs):
    require(set(blobs) == set(SPLITS), 'training and validation only')
    definitions = '\n\n'.join([
        (ROOT/'net_reward_panel.py').read_text('utf8'),
        extract('net_choice_fit.py', ['environment']),
        extract('net_reward_fit.py', ['start_parameters','forward','cpu_state']),
        (ROOT/'net_credit_panel.py').read_text('utf8'),
        (ROOT/'net_credit_fit.py').read_text('utf8')])
    digest = {s:sha256(blobs[s]).hexdigest() for s in SPLITS}
    encoded = {s:b64encode(blobs[s]).decode() for s in SPLITS}
    init = f"""import base64
job = '@JOB@'
encoded = {encoded!r}
raw = {{k:base64.b64decode(v,validate=True) for k,v in encoded.items()}}
if {{k:sha256(v).hexdigest() for k,v in raw.items()}} != {digest!r}:
    raise ValueError('wrong inputs')
data = {{k:arrays(v,k) for k,v in raw.items()}}
env = environment()
env['free_bytes'], env['total_bytes'] = torch.cuda.mem_get_info()
folder = Path('ab-net-077')/job[:16]
folder.mkdir(exist_ok=True,parents=True)
print(job,env,{{k:len(v['x']) for k,v in data.items()}})
"""
    cells = [definitions,init,"smoke = smoke_test(data,folder,job)\n",
             "if not smoke['resume_exact'] or smoke['job'] != job: raise ValueError('smoke failed')\n"
             "ck = fit(data,folder,job,resume=(folder/'checkpoint.pt').is_file())\n",
             "report = finish(ck,data,folder,job,env)\n"]
    job = sha256((STUDY+'\0'+SOURCE+'\0'+'\0'.join(cells)).encode()).hexdigest()
    cells[1] = init.replace('@JOB@', job)
    intro = ('# AB-Net 0.7.7 · 用实际分支结果校正第一步\n'
             '第二步沿用 0.7.6 资产 108 秒组的三个冻结模型。只训练开局。'
             '一张卡比较直接结果、中心化和相对差值，各三个种子。'
             '预定主比较为相对差值种子 17 对上版同种子，不能在看到测试后换人。\n')
    items = [dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
    for src in cells:
        compile(src,'net_077.ipynb','exec')
        items.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],
                          source=src.splitlines(keepends=True)))
    return job, dict(nbformat=4,nbformat_minor=0,cells=items,
                     metadata={'accelerator':'GPU','colab':{'gpuType':'T4'},
                               'kernelspec':dict(name='python3',display_name='Python 3')})


def development(plan):
    folder = plan.parent.parent/'training'/original.STUDY
    require((folder/'frozen.json').is_file(), 'freeze the original models first')
    receipt, original_models = parent.freeze(plan)
    require(receipt['manifest']['job']==SOURCE, 'unexpected base study')
    raw = (folder/'candidates.json').read_bytes()
    require(sha256(raw).hexdigest()==receipt['artifacts']['candidates.json'], 'model mismatch')
    old = {s:v for (m,s),v in zip(previous.TRIALS,json.loads(raw),strict=True)
           if m=='capital108'}
    require(old[17]==original_models['capital108'], 'wrong parent actor')
    arrays = {s:previous.unpack_rows((folder/(s+'.bin')).read_bytes(),s) for s in SPLITS}
    return receipt,old,arrays


def check_targets(train, later):
    from tools import net_credit_targets
    error = 0.
    for actor in later.values():
        result = panel.feedback(train, actor)
        pred = previous.scorer(actor, train['next_x'])
        for i in range(len(train['x'])):
            want = net_credit_targets.build(
                train['r0'][i,:,2].tolist(), train['r1'][i,:,:,2].tolist(),
                pred[i].tolist(), train['first_mask'][i].tolist(), train['second_mask'][i].tolist())
            for key in ('actions','observed','bootstrap','relative'):
                error = max(error,float(np.abs(result[key][i]-want[key]).max()))
    require(error < 1e-10, 'first-step feedback changed')
    return error


def inputs(plan):
    receipt, old, arrays = development(plan)
    later = {s:v['second'] for s,v in old.items()}
    error = check_targets(arrays['train'], later)
    blobs = {s:panel.pack(arrays[s],later,s) for s in SPLITS}
    data = {s:panel.arrays(raw,s) for s,raw in blobs.items()}
    job, nb = program(blobs)
    files = {s+'.bin':raw for s,raw in blobs.items()}
    manifest = dict(schema='ab.credit.inputs.v1',job=job,parent=SOURCE,
                    second_source=receipt['artifacts']['candidates.json'],
                    max_error=error,primary=['relative',17],
                    sources=receipt['manifest']['sources'],
                    sha256={s:sha256(raw).hexdigest() for s,raw in blobs.items()})
    files['net_077.ipynb'] = parent.serialize(nb)
    files['sources.json'] = parent.serialize(manifest)
    return manifest,files,data,old


def prepare(plan):
    manifest, files, _, _ = inputs(plan)
    folder = plan.parent.parent/'training'/STUDY
    folder.mkdir(exist_ok=True,parents=True)
    for name, raw in files.items():
        snapshot(folder/name,raw)
    return manifest


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan',type=Path)
    print(json.dumps(prepare(p.parse_args().plan),indent=2))
