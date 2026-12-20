# 离线训练材料与断点复算

[可执行的 sim_training.ipynb](../training/sim_lab/sim_training.ipynb) · [任务与教师参数](../training/sim_lab/plan.json) · [脱敏结果](../experiments/sim-lab/smoke-v1.json) · [测试](../tests/test_sim_lab.py) · [归档与恢复](study-archive.md)

**本次只做 CPU 流程烟测。** 2026-12-20，在本机临时 Jupyter 内核中执行新笔记本的全部 4 个代码单元，完成三轮小样例并从头复算。另用独立命令行进程分别在第 1、2 轮后退出并续跑。两条路径的 4 个检查点、训练集、诊断轨迹和结果逐字节相同。又从保存的源码目录单独复算通过。没有运行旧笔记本、连接 Colab、启动游戏或进行正式训练。

在接入按席位分配的资源编号后又独立跑了 `sim-lab-notebook-02` 和 `sim-lab-restart-02`。两次各 18 份输入及 9 份输出完全相同。训练集 1,028 条，SHA-256 为 `67a5458ac01dd7c9bf85db6e02e2ec7f9d85eed1ba96a154fb16649ed12c1e20`。可在 `build/study-inputs/sim-lab-notebook-02/executed.ipynb` 查看带执行输出的本机副本。`-01` 仍保留旧输入和结果，版本摘要不混用。

## 两条旧链路继续保留

- [raid.ipynb](../training/raid.ipynb) 固定首轮 CUDA 训练源码及摘要。[colab_jobs.prepare](../training/colab_jobs.py) 读取模板，在生成副本中写入种子、批大小和目标步数。
- [selfplay.ipynb](../training/selfplay.ipynb) 使用 [studies.notebook](../training/studies.py) 和[冻结任务清单](../training/studies.json)。旧文件的执行输出原样留存，不能用空模板覆盖。
- 新样例有独立的[笔记本生成器](../training/sim_lab/notebook.py)。代码单元调用和命令行相同的入口，不下载代码。源笔记本无保存输出。训练与恢复只需要 Python 3.11+、标准库和本项目代码。运行 Notebook 界面另需本地 Python 内核。本次使用 Python 3.11.5、nbclient 0.5.13、nbformat 5.9.2。

## 从零验证一次归档流程

在项目根目录运行，使用新的英文编号。也可从项目目录或其子目录打开新笔记本，依次运行各单元。断开后重新打开同一编号即可继续。

```powershell
py -3.11 -m training.sim_lab.notebook
py -3.11 -m training.sim_lab start smoke-review --until 1
py -3.11 -m training.sim_lab status smoke-review
py -3.11 -m training.sim_lab resume smoke-review --until 2
py -3.11 -m training.sim_lab resume smoke-review
py -3.11 -m training.sim_lab verify smoke-review
py -3.11 -m unittest discover -s tests -p test_sim_lab.py -v
```

`start` 默认保存教师示范和第一轮，拒绝重名。`resume` 使用上次完整的 Q 表、下一代种群、实验种子与轮号继续。随机流按算法和轮次分别建立。每轮以新文件原子发布，中断只需重做未完成的一轮。`status` 校验现有文件链和导出摘要。`verify` 另从初始示范重算，逐字节核对完整记录，成功时 `replay_equal` 才为 `true`。数据或来源不符时停止，不覆盖旧文件。

本机保留 `build/study-inputs/sim-lab-notebook-01/` 和 `build/study-inputs/sim-lab-restart-01/`。每个目录均由[归档工具](../tools/archive_study.py)收集。

| 文件 | 保存内容 |
|---|---|
| `source/`、`environment.json`、`manifest.json` | 当时的训练脚本、Notebook 和生成器、配置、模拟器依赖源码及参考规则，另存 Python、平台、可选内核软件版本及文件摘要 |
| `checkpoint-000.json` | 本地手写教师的可见观察、动作和收益，初始偏好与首代种群 |
| `checkpoint-001.json` 到 `003` | 每轮的转移、Q 值更新、候选得分、精英、交叉位置、变异位、种群和上一轮摘要。全程为 JSON |
| `train.jsonl` | 仅训练布局的逐步数据。含教师 46 条、Q-learning 140 条、进化候选 842 条，共 1,028 条。`round`、`policy`、`family`、`reverse` 是分组元数据 |
| `evaluation.json`、`receipt.json` | 诊断轨迹和汇总、奖励检查与文件指纹，不写回训练集 |

复核较早版本时，先从受信任的[私有备份](study-archive.md)恢复并校验。若当前工作树已变化，可在该次实验自己保存的 `source/` 下用相同命令 `py -3.11 -B -m training.sim_lab verify <实验编号>` 复算。只执行自己已核验的源码。该副本仅能访问所属编号，不会自动运行备份内的 Notebook。

## 烟测实际做了什么

[对局适配器](../training/sim_lab/environment.py) 调用独立 `sim.arena`，使用未校准的 `reference` 配置。1 名骑士面对 1 名对手，每秒 4 步，每 2 秒选一次接敌或撤回，最长 12 秒。4 个训练布局族使用两类对手和两档间距。诊断另取 3 个布局族和新间距。种子独立于诱敌实验，同族两个镜像始终一起处理。每套策略只检查 3 对镜像，总计 30 个诊断短局，不能估计通用强度。

[策略与更新](../training/sim_lab/learning.py) 只根据己方 `View` 提取可见兵种、距离及己方生命。可见部分编码为是否面对长枪兵、是否在 2.5 格内、生命是否不高于 40% 三位。失去视野时固定撤回。手写教师在残血或长枪兵近身时撤回，只用于初值与对照。它没有使用官方或 Immortal 的实机示范。

- **Q-learning** 用教师已示范的选择初始化 50 基点偏好，按 ε = 0.25 探索，学习率 0.5，折扣 0.9，终止时不再估计下一步。
- **进化算法** 每代 6 个八位策略，包含教师先验、固定动作与随机初值。各候选在相同局面评估，保留前两名，再进行单点交叉和每位 20% 概率变异。诊断只选已实际参战的精英。
- **收益检查** 每步用敌方累计失血比例减己方累计失血比例的变化量计分，满血为 10,000 基点。逐局检查这些增量之和等于最终差，避免等待时重复得分。裁判另按各兵种食木金石合计造价乘失血比例，计算敌我损失差。该诊断不参与学习。

| 策略 | 对弩手的分数 | 对长枪兵的分数 | 对长枪兵的损失造价差 | 静止村民面前误撤 |
|---|---:|---:|---:|---:|
| 始终接敌 | 9,100 | −510 | −75.055 | 0/2 |
| 始终撤回 | 0 | 0 | 0 | 2/2 |
| 手写教师 | 9,100 | −2,982 | −53.891 | 0/2 |
| Q-learning | 9,100 | 0 | 0 | 0/2 |
| 进化策略 | 9,100 | +72 | −53.564 | 0/2 |

两个方向本次结果相同。误撤按村民仍然可见时至少主动撤过一次计。始终撤回在六个诊断短局中都没拿到正分，但也没受损，空场错失击杀的机会成本没有直接进入奖励。

**发现收益与实际交换价值冲突。** 面对长枪兵，进化策略让对方损失 72.72% 生命，自身损失 72%，因此仍获 +72 基点。按两者造价折算，骑士一方反而多损失约 53.56 资源。该近似没有考虑治疗、兵力保留、经济与地图控制。本次结果不用于挑选正式模型、生成静态模组，也不能推断对官方极限的胜负。
