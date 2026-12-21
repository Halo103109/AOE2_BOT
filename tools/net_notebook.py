"""Build a self-contained Colab notebook from the two audited training sources."""
import base64
import hashlib
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[1]


def code():
    kernel = (ROOT / 'experiments/lines-v1/kernel.json').read_bytes().replace(b'\r\n', b'\n')
    data, fit = [(ROOT / 'training' / (name + '.py')).read_text(encoding='utf8')
                 for name in ('net_data', 'net_fit')]
    run_id = hashlib.sha256(data.encode() + fit.encode() + kernel).hexdigest()
    encoded = base64.b64encode(zlib.compress(kernel)).decode('ascii')
    init = f"""import base64, zlib
raw = zlib.decompress(base64.b64decode('{encoded}'))
run_id = '{run_id}'
x, y, env = contract(raw)
root = Path('ab-net-064') / run_id[:16]
print('Output folder', root)
"""
    trial = """import tempfile
with tempfile.TemporaryDirectory() as tmp:
    smoke(x, y, tmp, run_id)
"""
    fit_run = """folder = root / 'run'
resume = (folder / 'checkpoint.pt').is_file()
ckpt = train(x, y, folder, run_id, STEPS, resume=resume)
"""
    result = """model, summary = evaluate(ckpt, x, y, env)
for fname, obj in [('model', model), ('summary', summary)]:
    (folder / (fname + '.json')).write_text(json.dumps(obj, sort_keys=True) + '\\n', encoding='utf8')
print({k: summary[k] for k in ('selected', 'step', 'changes', 'test', 'float_test', 'linear_test')})
"""
    return [data, fit, init, trial, fit_run, result]


def notebook():
    cells = [dict(cell_type='markdown', metadata={}, source=[
        '# AB-Net 0.6.4 · 四线生产优先级\\n',
        '在单台 GPU 上按顺序运行。先核对数据指纹和 48 步恢复，再并行训练三个种子。'
        '在验证集上选择整数网络，最后一次评估留出组。只向运行目录写入模型、摘要和断点。'
        '标签是四秒接触估算，不能当作对战胜率。'])]
    for source in code():
        cells.append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                          source=source.splitlines(keepends=True)))
    return dict(nbformat=4, nbformat_minor=0, cells=cells,
                metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                          'kernelspec': dict(name='python3', display_name='Python 3')})


def status(folder):
    """Summarize local Colab output without opening a PyTorch checkpoint."""
    if folder.name == 'summary.json':
        folder = folder.parent
    result = json.loads((folder / 'summary.json').read_bytes())
    identity = result['id']
    run_id = code()[2].split("run_id = '", 1)[1].split("'", 1)[0]
    if (identity[:2] != ['net-contact-v1', run_id] or
            identity[3:] != [[17, 41, 73], 24, 2048, 2400]):
        return dict(phase='wrong_job')
    steps = [item['step'] for item in result['history']]
    if steps != list(range(200, 2401, 200)):
        return dict(phase='incomplete', steps=steps)
    best = min(result['best'], key=lambda e: (e['valid']['regret_bp'], -e['valid']['exact'],
                                               e['step'], e['seed']))
    if [best['seed'], best['step']] != [result['selected'], result['step']]:
        raise ValueError('selection mismatch')
    artifacts = all((folder / name).is_file() and (folder / name).stat().st_size
                    for name in ('checkpoint.pt', 'model.json'))
    return dict(phase='completed' if artifacts else 'incomplete', step=steps[-1],
                target=2400, selected=best['seed'], selected_step=best['step'],
                test=result['test'], linear=result['linear_test'])


if __name__ == '__main__':
    out = ROOT / 'training/net_064.ipynb'
    out.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + '\n',
                   encoding='utf8', newline='\n')
