"""Generate the separate offline lab notebook without touching historical notebooks."""
import argparse
import ast
import json
from pathlib import Path

TARGET = Path(__file__).with_name('sim_training.ipynb')


def notebook():
    cells = []

    def cell(kind, key, text):
        body = text.strip()+'\n'
        item = dict(id=key, cell_type=kind, metadata={}, source=body.splitlines(keepends=True))
        if kind == 'code':
            ast.parse(body)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell('markdown', 'intro', """
# AOE2 Sim · 本地训练与断点恢复烟测

一个骑士需要选择接敌或撤回。先记录手写教师的观察与动作，再分别运行表格 Q-learning 和离散策略进化。最后对照始终接敌、始终撤退和教师策略。

使用已安装的 Python 3.11+ 内核。在项目目录或其子目录打开并按顺序运行。训练只依赖标准库和项目源码，无需联网、游戏、GPU 或账户。模拟器尚未校准。这里检验数据、检查点和复算流程，收益不能作为实战或发布依据。
""")
    cell('code', 'setup', """
import json
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    raise RuntimeError('请选择 Python 3.11 或以上版本的内核')
here = Path.cwd().resolve()
root = next((p for p in (here, *here.parents) if (p/'training/sim_lab/plan.json').is_file()
             and (p/'sim/arena.py').is_file()), None)
if root is None:
    raise RuntimeError('请从项目目录打开此笔记本')
name = 'sim-lab-notebook-01'  # 同名实验只会续跑。独立复做请换一个新编号。
archived = root.name == 'source' and root.parent.parent.name == 'study-inputs'
if archived:
    name = root.parent.name

def lab(command, *options):
    proc = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'training.sim_lab', command, name, *options],
                          cwd=root, capture_output=True, encoding='utf8')
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)

plan = json.loads((root/'training/sim_lab/plan.json').read_bytes())
print('实验', name, '教师', plan['teacher'], '模拟设置', plan['arena'])
print('独立布局族', [(f['id'], f['split'], f['opponent']) for f in plan['families']])
""")
    cell('markdown', 'warm-start', """
## 保存示范和第一轮

骑士每两秒只看自己的观察。手写规则在残血或近身长枪兵出现时撤回。演示只影响初始偏好，学习器可以改变动作。镜像保留同一随机种子，诊断布局不参与训练。
""")
    cell('code', 'checkpoint', """
progress = lab('status')
if progress['phase'] == 'new':
    progress = lab('start', '--until', '1')
elif progress['round'] == 0:
    progress = lab('resume', '--until', '1')
print(progress)
folder = root.parent if archived else root/'build/study-inputs'/name
demo = json.loads((folder/'checkpoint-000.json').read_bytes())
first = json.loads((folder/'checkpoint-001.json').read_bytes())
print('教师第一步', demo['logs']['teacher'][0]['transitions'][0])
print('首次更新', first['logs']['q'][0]['transitions'][0])
print('第一代适应度', [c['fitness'] for c in first['logs']['evolution']['candidates']])
""")
    cell('markdown', 'resume-note', """
## 从已提交的整轮继续

可以在此处重启内核，再从第一格开始运行。程序检查源码和文件摘要，沿用上次完成的 Q 表、候选种群和随机流编号。进程中途退出时只需重做尚未保存的一轮。完成后再次运行同一编号会复用原结果。
""")
    cell('code', 'resume', """
completed = lab('resume')
print(completed)
if completed['phase'] != 'smoke_complete':
    raise RuntimeError('尚未得到完整导出')
""")
    cell('markdown', 'check-note', """
## 复算并检查奖励漏洞

从示范重新计算全部更新和对照，逐字节核对检查点、训练数据与结果。收益按双方损失的生命比例之差计算。另算损失造价差，检查分数为正但资源交换亏损的局面。静止村民不还击，用来检测无威胁时的误撤。每对结果分别来自两个镜像方向。
""")
    cell('code', 'verify', """
checked = lab('verify')
if not checked['replay_equal']:
    raise RuntimeError('独立复算未通过')
receipt = json.loads((folder/'receipt.json').read_bytes())
print('复算通过，训练转移数', checked['transitions'])
for policy, rows in receipt['metrics'].items():
    duel = rows['pikeman']
    print(policy, '对长枪兵分数', duel['scores_bp'], '损失造价差', duel['value_delta'],
          '空场误撤次数', rows['idle_villager']['visible_withdrawals'])
print('诊断', receipt['controls'])
print('本地输出', 'build/study-inputs/'+folder.name)
""")
    metadata = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                    language_info=dict(name='python'))
    return dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells)


def text():
    return json.dumps(notebook(), ensure_ascii=False, indent=2)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create', action='store_true', help='create a missing notebook, never overwrite')
    args = parser.parse_args(argv)
    if args.create:
        with TARGET.open('x', encoding='utf8', newline='\n') as out:
            out.write(text())
    if TARGET.read_text(encoding='utf8') != text():
        parser.error('saved notebook and generated notebook differ')
    print('Verified', TARGET.name)


if __name__ == '__main__':
    main()
