"""Make a small reproducible Colab upload from approved development panels only."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import batch_data as bd

SOURCES = ("batch_data", "batch_run", "metrics", "oracle", "parcel", "student")
INPUT = "input/panels.json"
BUNDLE = "apprentice-five-v1.zip"


def sources():
    paths = [f"training/apprentice/{name}.py" for name in SOURCES]
    paths.append(bd.PLAN.relative_to(bd.HERE).as_posix())
    return {name: (bd.HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in paths}


def fingerprint():
    return bd.digest({k: sha256(v).hexdigest() for k, v in sources().items()})


def bundle(panels):
    files = dict(sources())
    files[INPUT] = bd.raw(panels)
    output = BytesIO()
    with ZipFile(output, "w") as z:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, date_time=(2026, 12, 21, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return output.getvalue()


SETUP = """from pathlib import Path
import hashlib, io, json, subprocess, sys, zipfile
from google.colab import files
ap_file = Path('/content/apprentice-five-v1.zip')
if not ap_file.exists():
    uploaded_ap = files.upload()
    ap_raw, = uploaded_ap.values()
else:
    ap_raw = ap_file.read_bytes()
if hashlib.sha256(ap_raw).hexdigest() != ap_expected:
    raise ValueError('训练包校验失败')
ap_root = Path('/content') / ('apprentice-' + ap_expected[:16])
if ap_root.is_symlink():
    raise ValueError('目录不应为链接')
ap_root.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(ap_raw)) as z:
    for name in z.namelist():
        path = ap_root / name
        if not path.resolve().is_relative_to(ap_root.resolve()) or path.is_symlink():
            raise ValueError('不安全的输入路径')
        path.parent.mkdir(parents=True, exist_ok=True)
        data = z.read(name)
        if not path.exists():
            with path.open('xb') as f:
                f.write(data)
        if path.read_bytes() != data:
            raise ValueError('已有不同版本，保留原文件')
def ap_execute(stage):
    if stage not in ('pilot', 'train'):
        raise ValueError('未知阶段')
    cmd = [sys.executable, '-E', '-s', '-u', '-B', '-m', 'training.apprentice.batch_run', stage]
    with (ap_root / (stage + '.log')).open('a', encoding='utf8') as log:
        with subprocess.Popen(cmd, cwd=ap_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf8') as p:
            for line in p.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            rc = p.wait()
        if rc:
            raise RuntimeError('训练中止，先检查输出，保留原断点')
print('输入核对完成', ap_expected)"""

DOWNLOAD = """def ap_download():
    out = ap_root / 'results'
    required = ['pilot.json', 'pilot-state.json.gz', 'checkpoint.json.gz', 'progress.json', 'models.json.gz']
    if not all((out / n).is_file() for n in required):
        raise RuntimeError('文件不齐，未导出正式训练结果')
    dst = ap_root / ('apprentice-trained-' + ap_expected[:16] + '.zip')
    with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for n in required:
            z.write(out / n, n)
        for n in ['pilot.log', 'train.log']:
            z.write(ap_root / n, n)
    print('训练归档', dst.name, dst.stat().st_size, hashlib.sha256(dst.read_bytes()).hexdigest())
    files.download(str(dst))
ap_download()"""


def notebook(expected):
    def cell(text, markdown=False):
        info = dict(cell_type="markdown" if markdown else "code", metadata={}, source=text.splitlines(True))
        if not markdown:
            info.update(execution_count=None, outputs=[])
        return info

    intro = ("# 无人格 AI · 五项并行模仿训练\n\n在一个 Colab GPU 运行时里依次执行。"
             "准备好同批生成的 `apprentice-five-v1.zip`。只上传这一个合成数据包。"
             "不需要挂载云盘，不含实机数据、留出局或账号信息。\n\n"
             "预跑核对标量梯度、串行、并行和恢复。每个专题用三个独立种子，正式阶段每项 1,200 步。"
             "每 200 步在运行时磁盘保存断点。会话仍在时可重跑正式阶段继续，回收后需另有同环境备份。")
    cells = [cell(intro, True), cell(f"ap_expected = {expected!r}\n" + SETUP),
             cell("ap_execute('pilot')"), cell("ap_execute('train')"), cell(DOWNLOAD)]
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"accelerator": "GPU", "kernelspec": {"display_name": "Python 3",
                                                               "language": "python", "name": "python3"}})


def build(camp, battle, data_dir=None):
    from tools.project_data import next_folder
    panels = bd.pack(camp, battle)
    archive = bundle(panels)
    stamp = sha256(archive).hexdigest()
    info = dict(source=fingerprint(), plan=panels["plan"], data=bd.digest(panels), archive=stamp,
                size=len(archive), rows={t: {s: len(p[s]["y"]) for s in bd.PANELS}
                                         for t, p in panels["topics"].items()})
    dest = next_folder("training", "apprentice-input", directory=data_dir)
    dest.mkdir()
    (dest / BUNDLE).write_bytes(archive)
    (dest / "receipt.json").write_bytes(bd.raw(info))
    (dest / "parallel.ipynb").write_text(json.dumps(notebook(stamp), ensure_ascii=False, indent=1)+"\n",
                                         encoding="utf8", newline="\n")
    print(dest, flush=True)
    print(bd.raw(info).decode(), flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camp", type=Path)
    parser.add_argument("battle", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    build(args.camp, args.battle, args.data_dir)
