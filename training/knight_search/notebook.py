"""Build an offline Colab job with no evaluation data, actor weights or account tokens."""
from __future__ import annotations

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from training.tactical_clone.archive import ROOT, stamp
from . import inputs
from .protocol import PLAN, require

DIGESTS = {
    "smoke": "e2fb543d81381daa1b7ffc242f3ede08e13c7c42a5db4e1a8105699c817e9da7",
    "train": "4580c2894f7e844a045763be0f4c6239f92fa723483b2cd4c472efa8c812e9b8",
}
# Import dependencies of the driver only. No game cache, simulator data files,
# third-party sources, held-out cases, learner artifacts or credentials.
FILES = {
    "sim": ("__init__ rules native/__init__ map model combat dropoff economy battlefield "
            "construction endgame exchange growth harvest objectives relations systems passage "
            "world scenario"),
    "training/tactical_clone": "__init__ archive learner frozen_policy tactics search_policy search_layouts",
    "training/knight_search": "actions protocol arrays evolution shards inputs fit",
}


def bundle(folder):
    data = {}
    for directory, names in FILES.items():
        for stem in names.split():
            rel = f"{directory}/{stem}.py"
            data[rel] = (ROOT / rel).read_text(encoding="utf8").encode()
    data[PLAN.relative_to(ROOT).as_posix()] = PLAN.read_text(encoding="utf8").encode()
    for split, digest in DIGESTS.items():
        inputs.load(folder, split, expected=digest)
        data[f"input/{split}/fitness.json.gz"] = (folder / split / "fitness.json.gz").read_bytes()
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for name in sorted(data):
            entry = ZipInfo(name, date_time=(2026, 12, 20, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data[name], compress_type=ZIP_DEFLATED, compresslevel=6)
    return out.getvalue()


SETUP = """import base64, hashlib, io, json, os, platform, subprocess, sys, time, zipfile
from pathlib import Path
from datetime import datetime, timezone
if backend == 'cuda':
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('当前运行时没有 CUDA。请先检查原会话。')
    print(torch.cuda.get_device_name(0), torch.version.cuda, torch.__version__, torch.cuda.mem_get_info(0))
print(sys.version.split()[0], platform.system(), backend)

if payload:
    raw = base64.b64decode(payload, validate=True)
elif Path('knight-search-input.zip').is_file():
    raw = Path('knight-search-input.zip').read_bytes()
else:
    from google.colab import files
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError('只选择一个 knight-search-input.zip')
    raw, = uploaded.values()
if hashlib.sha256(raw).hexdigest() != expected:
    raise ValueError('训练包指纹不符')
home = Path.cwd() / ('aoes-lab02-' + expected[:16])
if home.is_symlink():
    raise ValueError('不使用链接目录')
home.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    for item in z.namelist():
        p = home / item
        if not p.resolve().is_relative_to(home.resolve()) or p.is_symlink():
            raise ValueError('无效路径')
        p.parent.mkdir(parents=True, exist_ok=True)
        content = z.read(item)
        if not p.exists():
            with p.open('xb') as f:
                f.write(content)
        if p.read_bytes() != content:
            raise ValueError('已有不同版本的输入，停止')
print('已核对训练包', expected)

def execute(phase, *extra, device=backend):
    cmd = [sys.executable, '-E', '-s', '-B', '-u', '-m', 'training.knight_search.fit',
           '--folder', 'input', '--out', 'results', '--backend', device,
           '--split', phase, '--expected', fingerprints[phase], *extra]
    logfile = home / ('run-' + str(time.time_ns()) + '.txt')
    with logfile.open('x', encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(), cmd[6:], file=log, flush=True)
        with subprocess.Popen(cmd, cwd=home, stdout=subprocess.PIPE, text=True, encoding='utf8') as task:
            for line in task.stdout:
                print(line.rstrip(), flush=True)
                print(line.rstrip(), file=log, flush=True)
            if task.wait():
                raise RuntimeError('任务未通过，保留已有断点')
"""

SMOKE = """execute('smoke', '--stop', '2')
execute('smoke')
execute('smoke', '--verify', device='python')
"""
FIT = """if backend != 'cuda':
    raise RuntimeError('本地预检不运行正式训练')
execute('train')
"""
EXPORT = """# 已完成的逐代分数、参数、断点和运行记录。可在中途单独运行本格备份。
out = home.parent / ('lab02-' + expected[:12] + '-' + str(time.time_ns()) + '.zip')
with zipfile.ZipFile(out, 'x', compression=zipfile.ZIP_DEFLATED) as dst:
    for p in sorted([*home.glob('results/*/*.json.gz'), *home.glob('run-*.txt')]):
        if p.is_symlink() or not p.resolve().is_relative_to(home.resolve()):
            raise ValueError('意外的结果路径')
        dst.write(p, p.relative_to(home).as_posix())
print('输出文件', out.name, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())
from google.colab import files
files.download(str(out))
"""


def notebook(raw, embed=False):
    cells = []

    def cell(kind, source):
        fields = dict(execution_count=None, outputs=[]) if kind == "code" else {}
        cells.append(dict(cell_type=kind, id=f"lab02-{len(cells)}", metadata={},
                          source=source.strip().splitlines(keepends=True), **fields))

    cell("markdown", """# 骑士多步决策 · LAB-02
只使用一个 GPU 会话。三个起点策略各用五个种子，每个种子 64 轮、每轮 256 个候选。每 8 轮保存完整断点。这里只做训练，验证和最终评估留在本机。
同一运行时中断后可以按原顺序重跑，程序会复算已有记录。切勿把他人的运行包或断点加入本实验。""")
    cell("markdown", "## 1　检查设备和训练输入\n" +
         ("本机生成的专用副本已含合成训练数据。" if embed else
          "使用本项目生成的 knight-search-input.zip。上传前先核实摘要和来源。"))
    data = b64encode(raw).decode("ascii") if embed else ""
    cell("code", f"backend = 'cuda'\nexpected = '{stamp(raw)}'\nfingerprints = {DIGESTS!r}\n"
         f"payload = {data!r}\n" + SETUP)
    cell("markdown", "## 2　短试跑并恢复\n先停在第 2 轮，再载入断点跑满 4 轮，逐代与独立的整数实现核对。")
    cell("code", SMOKE)
    cell("markdown", "## 3　正式搜索\n每次显示的均值是训练分数。完成前后均不读取留出布局。")
    cell("code", FIT)
    cell("markdown", "## 4　导出可复查的结果\n保留成功、失败和未入选的全部参数与分数。")
    cell("code", EXPORT)
    meta = dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                language_info=dict(name="python"), colab=dict(provenance=[]))
    return dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5)


def write(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as out:
            out.write(blob)
    require(path.read_bytes() == blob, "existing output differs: " + path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--template", type=Path)
    args = ap.parse_args()
    raw = bundle(args.folder)
    write(args.output / "knight-search-input.zip", raw)
    for path, embedded in [(args.output / "knight-search-colab.ipynb", True), (args.template, False)]:
        if path is not None:
            doc = notebook(raw, embedded)
            write(path, (json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode())
    print(stamp(raw), len(raw))


if __name__ == "__main__":
    main()
